import logging
import random
import time
import os
from dataclasses import dataclass

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from gymnasium.vector import SyncVectorEnv
from matplotlib.backends.backend_pdf import PdfPages

from environment import Darcy2DEnv
from gymprecice.utils.fileutils import make_result_dir
from utils_mbpo import *
from mbpo_long_supervision import (
    NormalizeObservation, WandBRewardRecoder,
    Gaussian_NN, Wrap_DynamicModel, Actor, SoftQNetwork, SAC,
    no_terminate_func, save_mbpo, load_mbpo,
    Rollout_Trajectories_To_Fill_ReplayBuffer,
    rollout_model_and_populate_sac_buffer,
)

import tyro

try:
    from collections.abc import Iterable
except ImportError:
    Iterable = (tuple, list)

logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    device: str = 'cuda:0'
    num_envs: int = 1
    num_steps: int = 26000
    seed: int = 1
    torch_deterministic: bool = True
    max_episode_steps: int = 32
    track: bool = True
    wandb_project_name: str = "SAC_Darcy3"
    # Replay buffer
    initialize_steps: int = 128
    rb_dtype: str = "double"
    # Dynamic model
    propagation_method: str = 'TS1'
    deterministic: bool = False
    ensemble_size: int = 7
    num_elites: int = 5
    model_delta_obs: bool = True
    learned_reward: bool = True
    reward_weight: float = 400
    validation_ratio: float = 0.0
    patience: int = 5
    no_delta_list: str = None
    hidden_layers: int = 3
    num_neurons: int = 300
    train_epochs: int = 12
    train_batchsize: int = 32
    dm_lr: float = 0.00028
    dm_weight_decay: float = 0.00010
    freq_train_model: int = 32
    sample_from_normal: bool = True
    num_particles: int = 20
    # Rollout for SAC
    effective_model_rollouts_per_step: int = 100
    num_sac_updates_per_step: int = 2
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
    sac_batch_size: int = 64
    noise_clip: float = 0.5
    target_update_interval: int = 1
    # Eval
    path: str = ''  # path to saved checkpoint directory


if __name__ == '__main__':
    environment_config = make_result_dir(time_stamped=False, suffix="eval_trained_mbpo")
    args = tyro.cli(Args)
    args.num_updates = args.num_steps // args.max_episode_steps

    wandb_recorder = None
    if args.track:
        try:
            import wandb
            run_name = 'Eval_SAC_' + time.strftime('%m-%d-%H-%M', time.localtime())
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

    def make_env(options, idx, wrappers=None):
        def _make_env():
            env = Darcy2DEnv(options, idx)
            if wrappers is not None:
                if callable(wrappers):
                    env = wrappers(env)
                elif isinstance(wrappers, Iterable) and all(callable(w) for w in wrappers):
                    for wrapper in wrappers:
                        env = wrapper(env)
                else:
                    raise NotImplementedError
            return env
        return _make_env

    env_fns = [make_env(options=environment_config, idx=idx, wrappers=[gym.wrappers.ClipAction])
               for idx in range(args.num_envs)]
    envs = SyncVectorEnv(env_fns=env_fns)
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    envs = WandBRewardRecoder(envs, wandb_recorder, args.seed)
    envs = NormalizeObservation(envs)

    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    obs_dim = np.prod(obs_shape)
    act_dim = np.prod(act_shape)

    agent = SAC(args, device, obs_dim, act_dim, args.hidden_dim, envs.single_action_space, args.q_lr, args.policy_lr,
                target_update_interval=args.target_update_interval, policy_frequency=1, gamma=args.gamma, tau=args.tau,
                alpha=args.alpha, automatic_entropy_tuning=args.autotune)
    dynamic_model = Gaussian_NN(args.device, args.ensemble_size, args.num_elites, args.num_neurons,
                                args.hidden_layers, obs_shape, act_shape, args.learned_reward, args.reward_weight)
    wrapped_dynamic_model = Wrap_DynamicModel(dynamic_model, None, no_terminate_func, args.device,
                                              args.ensemble_size, args.num_elites, args.propagation_method,
                                              args.num_particles, args.sample_from_normal,
                                              args.rb_dtype, args.dm_lr, args.dm_weight_decay, args.model_delta_obs,
                                              args.no_delta_list, args.learned_reward, normalize=True, seed=args.seed)
    print(dynamic_model)

    if not args.path:
        raise ValueError('--path must be set to a checkpoint directory')
    print(f'Loading model from {args.path}')
    load_mbpo(agent, args.path)

    global_step = 0
    obs = envs.reset()[0]
    envs.action_space.seed(args.seed)

    actions_all = []
    productions_target_all = []
    productions_water_all = []
    pressure_all = []

    for update in range(1, args.num_updates + 1):
        total_reward = 0.0
        for step in range(args.max_episode_steps):
            action_vec = agent.act(obs, evaluate=True)
            obs, reward, terminations, truncations, info = envs.step(action_vec)
            total_reward += reward
            global_step += 1

            num_rows, num_columns = 1, 20
            reshaped_array = obs.reshape((num_rows, num_columns), order='F')
            rate_production_wells = reshaped_array[:, :12]
            actions_all.append(np.tile(action_vec, (num_rows, 1)))
            productions_target_all.append(rate_production_wells[:, 0::2])
            productions_water_all.append(rate_production_wells[:, 1::2])
            pressure_all.append(reshaped_array[:, 12:])

        print(f'Log: Env steps: {global_step + args.initialize_steps}, '
              f'Total reward: {float(total_reward) / args.max_episode_steps:.6f}')
        if update % 30 == 0:
            save_mbpo(agent, update)

    envs.close()

    actions_concat = np.concatenate(actions_all, axis=0)
    productions_target_concat = np.concatenate(productions_target_all, axis=0)
    productions_water_concat = np.concatenate(productions_water_all, axis=0)
    pressure_concat = np.concatenate(pressure_all, axis=0)

    with PdfPages('data_plots.pdf') as pdf:
        plt.figure(figsize=(8, 6))
        for i in range(actions_concat.shape[1]):
            plt.plot(actions_concat[:, i], '-o', label=f'Series {i + 1}')
        plt.title('Actions')
        plt.xlabel('Index')
        plt.ylabel('Value')
        plt.legend()
        pdf.savefig()
        plt.close()

        plt.figure(figsize=(8, 6))
        for i in range(productions_target_concat.shape[1]):
            plt.plot(productions_target_concat[:, i], '-o', label=f'Series {i + 1}')
        plt.title('Productions Target')
        plt.xlabel('Index')
        plt.ylabel('Value')
        plt.legend()
        pdf.savefig()
        plt.close()

        plt.figure(figsize=(8, 6))
        for i in range(productions_water_concat.shape[1]):
            plt.plot(productions_water_concat[:, i], '-o', label=f'Series {i + 1}')
        plt.title('Productions Water')
        plt.xlabel('Index')
        plt.ylabel('Value')
        plt.legend()
        pdf.savefig()
        plt.close()

        plt.figure(figsize=(8, 6))
        for i in range(pressure_concat.shape[1]):
            plt.plot(pressure_concat[:, i], '-o', label=f'Series {i + 1}')
        plt.plot(pressure_concat, '-o')
        plt.title('Pressure')
        plt.xlabel('Index')
        plt.ylabel('Value')
        plt.legend()
        pdf.savefig()
        plt.close()
