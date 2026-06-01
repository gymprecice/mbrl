import os
import random
from dataclasses import dataclass

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages

from environment import JetCylinder2DEnv
from gymprecice.utils.fileutils import make_result_dir
from utils_pets import *
from pets_controller import Gaussian_NN, Wrap_DynamicModel, no_terminate_func

import tyro


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    device: str = 'cuda:0'
    num_envs: int = 1
    num_steps: int = 16000
    seed: int = 0
    torch_deterministic: bool = True
    max_episode_steps: int = 80
    track: bool = True
    wandb_project_name: str = "PETS_CFD"
    # Replay buffer
    initialize_steps: int = 200
    rb_dtype: str = "double"
    # Dynamic model
    propagation_method: str = 'TS1'
    deterministic: bool = False
    ensemble_size: int = 7
    num_elites: int = 5
    model_delta_obs: bool = True
    learned_reward: bool = True
    reward_weight: float = 40.0
    no_delta_list: str = None
    hidden_layers: int = 3
    num_neurons: int = 300
    train_epochs: int = 12
    train_batchsize: int = 32
    dm_lr: float = 0.00028
    dm_weight_decay: float = 0.00010
    freq_train_model: int = 80
    # CEM
    sample_from_normal: bool = True
    num_particles: int = 20
    num_iters: int = 5
    planning_horizon: int = 40
    population_size: int = 400
    elite_ratio: float = 0.16
    alpha: float = 0.12
    truncated_normal: bool = True
    # Eval
    path: str = '' # path to the dynamic model, something like "gymprecice-run/jet_cylinder_<timestamp>/Results/pets_seed_0"


if __name__ == '__main__':
    environment_config = make_result_dir(time_stamped=False, suffix="eval_pets_plan_40")
    env = JetCylinder2DEnv(environment_config, 0)
    env = gym.wrappers.ClipAction(env)
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"

    args = tyro.cli(Args)
    args.num_updates = args.num_steps // args.max_episode_steps

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    rng = np.random.default_rng(seed=args.seed)
    torch_generator = torch.Generator(device=args.device)
    torch_generator.manual_seed(args.seed)

    obs_shape = env.observation_space.shape
    act_shape = env.action_space.shape
    num_action = np.prod(act_shape)

    dynamic_model = Gaussian_NN(args.device, args.ensemble_size, args.num_elites, args.num_neurons,
                                args.hidden_layers, obs_shape, act_shape, args.learned_reward, args.reward_weight)
    wrapped_dynamic_model = Wrap_DynamicModel(
        dynamic_model, None, no_terminate_func, args.device,
        args.ensemble_size, args.num_elites, args.propagation_method,
        args.num_particles, args.sample_from_normal,
        args.rb_dtype, args.dm_lr, args.dm_weight_decay, args.model_delta_obs,
        args.no_delta_list, args.seed, args.learned_reward, normalize=True)
    optimizer = CEM(args.device, num_action, args.planning_horizon, args.population_size, args.elite_ratio,
                    args.alpha, env.action_space.low, env.action_space.high)
    print(dynamic_model)

    if not args.path:
        raise ValueError('--path must be set to a checkpoint directory')
    print(f'Loading dynamic model from {args.path}')
    wrapped_dynamic_model.load(args.path)

    obs, _ = env.reset()
    terminated = False
    episode_reward = 0
    action_all, obs_all, reward_all = [], [], []

    while not terminated:
        with torch.no_grad():
            action = Optimize_Action_With_CEM(args.num_iters, optimizer, obs, wrapped_dynamic_model, torch_generator,
                                              planning_horizon=args.planning_horizon)
        obs, rew, terminated, _, _ = env.step(action)
        episode_reward += rew
        action_all.append(action)
        obs_all.append(obs)
        reward_all.append(rew)

    print(f"Mean reward: {episode_reward / len(reward_all):.4f}")
    env.close()

    # Plot actions
    actions_np = np.array(action_all).T  # [n_wells, n_timesteps]
    n_wells, n_timesteps = actions_np.shape
    with PdfPages('time_series_plots_50.pdf') as pdf:
        fig, axes = plt.subplots(n_wells, 1, sharex=True, figsize=(10, 2 * n_wells))
        for i in range(n_wells):
            ax = axes[i] if n_wells > 1 else axes
            ax.step(range(n_timesteps), actions_np[i], where='post')
            ax.set_title(f'Time Series {i + 1}')
            ax.set_xlabel('Time Steps')
            ax.set_ylabel('Value')
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close()

    # Plot CD/CL from OpenFOAM postprocessing
    coeff_file = os.path.join(os.getcwd(), "env_0/fluid-openfoam/postProcessing/forceCoeffs/0.335/coefficient.dat")
    coeff = np.loadtxt(coeff_file, unpack=True, usecols=[0, 1, 3])
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
    axes[0].step(coeff[0] - 0.335, coeff[1], where='post')
    axes[0].set_xlabel('Time Steps')
    axes[0].set_ylabel('C_D')
    axes[0].grid(True)
    axes[1].step(coeff[0] - 0.335, coeff[2], where='post')
    axes[1].set_xlabel('Time Steps')
    axes[1].set_ylabel('C_L')
    axes[1].grid(True)
    plt.tight_layout()
    fig.savefig("CD_CL_plot.pdf")
    plt.close()
