import logging
import random
import shutil
import time
import os
from dataclasses import dataclass

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages

from environment import JetCylinder2DEnv
from gymprecice.utils.fileutils import make_result_dir
from utils_mbpo import *
from mbpo_long_supervision import (
    RescaleActionWrapper, Gaussian_NN, Wrap_DynamicModel,
    Actor, SoftQNetwork, SAC, no_terminate_func, load_mbpo,
    rollout_model_and_populate_sac_buffer,
)

import tyro

logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    device: str = 'cuda:0'
    num_envs: int = 1
    num_steps: int = 16000
    seed: int = 2
    torch_deterministic: bool = True
    max_episode_steps: int = 80
    track: bool = False
    wandb_project_name: str = "MBPO_Jet"
    # Replay buffer
    initialize_steps: int = 80
    rb_dtype: str = "double"
    # Dynamic model
    propagation_method: str = 'TS1'
    deterministic: bool = False
    ensemble_size: int = 7
    num_elites: int = 5
    train_horizon: int = 3
    model_delta_obs: bool = False
    learned_reward: bool = True
    reward_weight: float = 400
    validation_ratio: float = 0.2
    patience: int = 5
    no_delta_list: str = None
    hidden_layers: int = 3
    num_neurons: int = 300
    train_epochs: int = 12
    train_batchsize: int = 256
    dm_lr: float = 0.00028
    dm_weight_decay: float = 0.00010
    freq_train_model: int = 80
    sample_from_normal: bool = True
    num_particles: int = 20
    # Rollout for SAC
    effective_model_rollouts_per_step: int = 100
    num_sac_updates_per_step: int = 3
    sac_updates_every_steps: int = 1
    rollout_schedule: int = 1
    # SAC
    hidden_dim = 256
    alpha: float = 0.2
    autotune: bool = True
    q_lr: float = 1e-3
    policy_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    sac_batch_size: int = 128
    noise_clip: float = 0.5
    target_update_interval: int = 1
    policy_frequency: int = 1
    rollout_length: int = 3
    # Eval
    path: str = ''


mean_obs = np.array([-0.50520131, -0.5004176 , -0.50070908, -0.48631957, -0.47691738,
       -0.48497245, -0.50674348, -0.51533424, -0.45495019, -0.4219777 ,
       -0.35745097, -0.18986016,  0.02967328,  0.31752117,  0.64884761,
        1.07633939,  1.36748657,  1.54700993,  1.65481517,  1.57268623,
        1.36151698,  1.09542916,  0.73313891,  0.38538017,  0.04847466,
       -0.18145578, -0.297577  , -0.42853051, -0.47291001, -0.4970217 ,
       -0.50109891, -0.47985915, -0.47237849, -0.47994256, -0.49473178,
       -0.50192906, -0.59844198, -0.58120571, -0.54353445, -0.48423992,
       -0.44348586, -0.36565997, -0.27421321, -0.17674466, -0.10516611,
       -0.01511988,  0.07152703,  0.16088095,  0.32500955,  0.46879174,
        0.69831052,  0.91615578,  1.04916328,  1.21343572,  1.26812361,
        1.23297996,  1.14139232,  0.95439138,  0.72183101,  0.54083619,
        0.39107686,  0.2309283 ,  0.14086575, -0.01011003, -0.11653334,
       -0.17800394, -0.28923487, -0.34180537, -0.43493865, -0.47862716,
       -0.54923732, -0.59169456,  0.33841488,  0.26310431,  0.19425739,
        0.15599094,  0.10749215,  0.10211268,  0.1343443 , -0.01011003,
       -0.13191493, -0.14314276, -0.13847933, -0.13950217, -0.47803081,
       -0.49181188, -0.50520131, -0.59844198, -0.4750313 , -0.49511424,
        0.1302425 , -0.01511988, -0.10244935, -0.15753623, -0.16221373,
       -0.10986188,  0.30975742,  0.24861286,  0.20610536,  0.13896608,
        0.1154407 ,  0.11404521,  0.10096846,  0.1375119 ,  0.1652063 ,
        0.19537894,  0.20877254,  0.22088661,  0.22388861, -0.03727918,
        0.09714455,  0.17579332,  0.19370275,  0.20123696,  0.20071152,
        0.19928913, -0.37527057, -0.05954795,  0.06178011,  0.1124789 ,
        0.09467799,  0.09031634,  0.08720716, -0.66196656, -0.40541254,
       -0.11463725, -0.03938367, -0.03234899, -0.04020583, -0.04293681,
       -0.29868279, -0.05739787,  0.04848483,  0.08773962,  0.07798669,
        0.05906738,  0.05232752, -0.01133331,  0.09998609,  0.16673769,
        0.19074306,  0.19385296,  0.18176973,  0.1797851 ,  0.12214384,
        0.15464548,  0.18599455,  0.20059573,  0.20910226,  0.21426984,
        0.21351814])
std_obs = np.array([0.0551609 , 0.10541691, 0.18133131, 0.22261562, 0.22756237,
       0.22512225, 0.22503351, 0.22194044, 0.19928018, 0.20018746,
       0.21616442, 0.21489233, 0.19406199, 0.16705129, 0.13751923,
       0.0993448 , 0.06789307, 0.03987587, 0.010706  , 0.04207367,
       0.07362898, 0.10675344, 0.14114764, 0.17171598, 0.20331037,
       0.22514356, 0.22357941, 0.21052725, 0.2061953 , 0.2205351 ,
       0.2331245 , 0.22969438, 0.23173177, 0.21979511, 0.18826041,
       0.12071627, 0.09851946, 0.18000433, 0.27967094, 0.29961882,
       0.2769742 , 0.20791622, 0.17782837, 0.16007488, 0.15378116,
       0.15151598, 0.1501577 , 0.14937977, 0.13490713, 0.12308831,
       0.10497008, 0.07902679, 0.06019547, 0.03317985, 0.0109077 ,
       0.03185129, 0.05953196, 0.08579193, 0.11038223, 0.12517787,
       0.13679013, 0.15128377, 0.15240018, 0.15721591, 0.1606238 ,
       0.16427523, 0.18370448, 0.20509874, 0.2716283 , 0.29855033,
       0.27604142, 0.22348372, 0.11911681, 0.12397105, 0.12620408,
       0.12412426, 0.11875644, 0.11511068, 0.15619611, 0.15721591,
       0.16056804, 0.15823536, 0.15580161, 0.16005255, 0.27494001,
       0.33399988, 0.0551609 , 0.09851946, 0.27084548, 0.32835738,
       0.1472128 , 0.15151598, 0.15152768, 0.15705281, 0.16075017,
       0.15154584, 0.11469478, 0.11904186, 0.12071224, 0.12065277,
       0.1174838 , 0.11215205, 0.10151199, 0.10497688, 0.11865392,
       0.13947641, 0.14394818, 0.13203867, 0.1172355 , 0.16187084,
       0.15422442, 0.14820192, 0.13470843, 0.12351353, 0.12241263,
       0.11457976, 0.37599057, 0.33268554, 0.2302851 , 0.15300806,
       0.11533441, 0.09658055, 0.09730845, 0.1674406 , 0.16374339,
       0.14113045, 0.14623776, 0.14575963, 0.13619118, 0.1247754 ,
       0.36971176, 0.3192166 , 0.23076023, 0.1519472 , 0.11027738,
       0.09631737, 0.09889264, 0.15180965, 0.15759854, 0.16170196,
       0.13087811, 0.11712785, 0.11116367, 0.10605858, 0.09832438,
       0.10078849, 0.12028718, 0.13252382, 0.13998234, 0.12895189,
       0.11666918])


if __name__ == '__main__':
    environment_config = make_result_dir(time_stamped=False, suffix="eval_mbpo")
    args = tyro.cli(Args)
    args.num_updates = args.num_steps // args.max_episode_steps
    args.rollout_schedule = [20, 80, 1, 6]

    wandb_recorder = None
    if args.track:
        try:
            import wandb
            run_name = 'eval_MBPO_' + time.strftime('%m-%d-%H-%M', time.localtime())
            wandb_recorder = wandb.init(
                project=args.wandb_project_name,
                sync_tensorboard=False,
                config=vars(args),
                name=run_name,
                monitor_gym=False,
                save_code=True,
            )
        except ImportError as err:
            logger.error("wandb is not installed, run `pip install gymprecice[vis]`")
            raise err

    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(seed=args.seed)
    torch.manual_seed(args.seed)
    torch_generator = torch.Generator(device=args.device)
    torch_generator.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device(args.device)

    envs = JetCylinder2DEnv(environment_config, 0)
    envs = gym.wrappers.ClipAction(envs)
    envs = RescaleActionWrapper(envs)
    envs = gym.wrappers.TransformObservation(envs, lambda obs: (obs - mean_obs) / std_obs)

    obs_dim = np.prod(envs.observation_space.shape)
    act_dim = np.prod(envs.action_space.shape)

    agent = SAC(args, device, obs_dim, act_dim, args.hidden_dim, envs.action_space, args.q_lr, args.policy_lr,
                args.target_update_interval, args.policy_frequency, gamma=args.gamma, tau=args.tau,
                alpha=args.alpha, automatic_entropy_tuning=args.autotune)
    dynamic_model = Gaussian_NN(args.device, args.ensemble_size, args.num_elites, args.num_neurons,
                                args.hidden_layers, envs.observation_space.shape, envs.action_space.shape,
                                args.learned_reward, args.reward_weight)
    wrapped_dynamic_model = Wrap_DynamicModel(dynamic_model, None, no_terminate_func, args.device,
                                              args.ensemble_size, args.num_elites, args.propagation_method,
                                              args.num_particles, args.sample_from_normal,
                                              args.rb_dtype, args.dm_lr, args.dm_weight_decay, args.model_delta_obs,
                                              args.no_delta_list, args.train_horizon, args.learned_reward,
                                              normalize=True, seed=args.seed)
    print(dynamic_model)

    if not args.path:
        raise ValueError('--path must be set to a checkpoint directory')
    print(f'Loading model from {args.path}')
    load_mbpo(agent, args.path)

    global_step = 0
    obs = envs.reset()[0]
    envs.action_space.seed(args.seed)

    action_all = []
    terminations = False
    while not terminations:
        total_reward = 0.0
        for step in range(args.max_episode_steps):
            action = agent.act(obs, evaluate=True)
            obs, reward, terminations, _, _ = envs.step(action)
            action_all.append(action)
            total_reward += reward
            global_step += 1
        print(f"global_step: {global_step}, mean reward: {total_reward / global_step:.4f}")
    envs.close()

    # Plot actions
    actions_np = np.array(action_all).T  # [n_wells, n_timesteps]
    n_wells, n_timesteps = actions_np.shape
    with PdfPages('time_series_plots_50.pdf') as pdf:
        fig, axes = plt.subplots(n_wells, 1, sharex=True, figsize=(10, 2 * n_wells))
        for i in range(n_wells):
            ax = axes[i] if n_wells > 1 else axes
            ax.plot([x * 0.025 for x in range(n_timesteps)], actions_np[i])
            ax.set_xlabel('Time Steps')
            ax.set_ylabel('Value')
            ax.set_ylim(-1.1, 1.1)
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close()

    # Copy and plot CD/CL from OpenFOAM postprocessing
    coeff_file = os.path.join(os.getcwd(), "env_0/fluid-openfoam/postProcessing/forceCoeffs/0.335/coefficient.dat")
    shutil.copyfile(coeff_file, os.path.join(os.getcwd(), "mbpo_coefficient.dat"))
    coeff = np.loadtxt(coeff_file, unpack=True, usecols=[0, 1, 3])

    no_ctrl = np.loadtxt(os.path.join(os.getcwd(), "no_ctrl_coefficient.dat"), unpack=True, usecols=[0, 1, 3])

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
    axes[0].step(no_ctrl[0] - 0.335, no_ctrl[1], where='post', label='Baseline', color='red', linestyle='--')
    axes[0].step(coeff[0] - 0.335, coeff[1], where='post', label='MBPO', color='blue')
    axes[0].set_ylabel('C_D')
    axes[0].grid(True)
    axes[0].legend()
    axes[1].step(no_ctrl[0] - 0.335, no_ctrl[2], where='post', label='Baseline', color='red', linestyle='--')
    axes[1].step(coeff[0] - 0.335, coeff[2], where='post', label='MBPO', color='blue')
    axes[1].set_xlabel('Time Steps')
    axes[1].set_ylabel('C_L')
    axes[1].grid(True)
    axes[1].legend()
    plt.tight_layout()
    fig.savefig("CD_CL_plot.pdf")
    plt.close()
