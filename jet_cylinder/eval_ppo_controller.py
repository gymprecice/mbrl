import os
import shutil
from dataclasses import dataclass

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.backends.backend_pdf import PdfPages

from environment import JetCylinder2DEnv
from gymprecice.utils.fileutils import make_result_dir

import tyro


class Controller(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.n_actions = np.prod(env.action_space.shape)
        self.n_obs = np.prod(env.observation_space.shape)
        self.action_scale = torch.from_numpy((env.action_space.high - env.action_space.low) / 2.0)
        self.action_bias = torch.from_numpy((env.action_space.high + env.action_space.low) / 2.0)

        self.actor = nn.Sequential(
            nn.Linear(self.n_obs, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        self.actor_mean = nn.Linear(64, self.n_actions)

    def act(self, obs):
        latent = self.actor(torch.tensor(obs.reshape(-1, self.n_obs), dtype=torch.float32))
        return torch.flatten(torch.tanh(self.actor_mean(latent)) * self.action_scale + self.action_bias)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    device: str = 'cpu'
    seed: int = 0
    # Eval
    path: str = ''  # path to saved policy .pt file


if __name__ == '__main__':
    environment_config = make_result_dir(time_stamped=False, suffix="eval_trained_ppo")
    env = JetCylinder2DEnv(environment_config, 0)
    env = gym.wrappers.ClipAction(env)
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"

    args = tyro.cli(Args)

    controller = Controller(env)
    if not args.path:
        raise ValueError('--path must be set to a .pt checkpoint file')
    print(f'Loading model from {args.path}')
    controller.load_state_dict(torch.load(args.path), strict=False)
    controller.eval()

    obs, _ = env.reset()
    terminated = False
    episode_reward = 0
    action_all, obs_all, reward_all = [], [], []

    print("The PPO control case is running!")
    while not terminated:
        with torch.no_grad():
            action = controller.act(obs)
        obs, rew, terminated, _, _ = env.step(action)
        episode_reward += rew
        action_all.append(action)
        obs_all.append(obs)
        reward_all.append(rew)

    print(f"Mean reward: {episode_reward / len(reward_all):.4f}")
    env.close()

    # Plot actions
    actions_np = np.array([a.numpy() for a in action_all]).T  # [n_wells, n_timesteps]
    n_wells, n_timesteps = actions_np.shape
    with PdfPages('time_series_plots_50.pdf') as pdf:
        fig, axes = plt.subplots(n_wells, 1, sharex=True, figsize=(10, 2 * n_wells))
        for i in range(n_wells):
            ax = axes[i] if n_wells > 1 else axes
            ax.plot([x * 0.025 for x in range(n_timesteps)], actions_np[i] / 0.00025)
            ax.set_xlabel('Time Steps')
            ax.set_ylabel('Value')
            ax.set_ylim(-1.1, 1.1)
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close()

    # Copy and plot CD/CL from OpenFOAM postprocessing
    coeff_file = os.path.join(os.getcwd(), "env_0/fluid-openfoam/postProcessing/forceCoeffs/0.335/coefficient.dat")
    shutil.copyfile(coeff_file, os.path.join(os.getcwd(), "ppo_coefficient.dat"))
    coeff = np.loadtxt(coeff_file, unpack=True, usecols=[0, 1, 3])

    no_ctrl = np.loadtxt(os.path.join(os.getcwd(), "no_ctrl_coefficient.dat"), unpack=True, usecols=[0, 1, 3])

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
    axes[0].step(no_ctrl[0] - 0.335, no_ctrl[1], where='post', label='Baseline', color='red', linestyle='--')
    axes[0].step(coeff[0] - 0.335, coeff[1], where='post', label='PPO', color='blue')
    axes[0].set_ylabel('C_D')
    axes[0].grid(True)
    axes[0].legend()
    axes[1].step(no_ctrl[0] - 0.335, no_ctrl[2], where='post', label='Baseline', color='red', linestyle='--')
    axes[1].step(coeff[0] - 0.335, coeff[2], where='post', label='PPO', color='blue')
    axes[1].set_xlabel('Time Steps')
    axes[1].set_ylabel('C_L')
    axes[1].grid(True)
    axes[1].legend()
    plt.tight_layout()
    fig.savefig("CD_CL_plot.pdf")
    plt.close()
