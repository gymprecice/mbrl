import os
from dataclasses import dataclass

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.backends.backend_pdf import PdfPages

from environment import Darcy2DEnv
from gymprecice.utils.fileutils import make_result_dir

import tyro


class NormalizeObservation(gym.core.Wrapper):
    def __init__(self, env: gym.Env, epsilon: float = 1e-8):
        super().__init__(env)
        self.num_envs = getattr(env, "num_envs", 1)
        self.is_vector_env = getattr(env, "is_vector_env", False)
        self.epsilon = epsilon
        self.n_flow_obs = 12

    def step(self, action):
        obs, rews, terminateds, truncateds, infos = self.env.step(action)
        obs = self.normalize(obs) if self.is_vector_env else self.normalize(np.array([obs]))[0]
        return obs, rews, terminateds, truncateds, infos

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs = self.normalize(obs) if self.is_vector_env else self.normalize(np.array([obs]))[0]
        return obs, info

    def normalize(self, obs):
        """Normalizes observations: first n_flow_obs elements ×100, rest ÷1e8."""
        scaled_obs = np.empty_like(obs)
        if obs.ndim == 1:
            scaled_obs[:self.n_flow_obs] = obs[:self.n_flow_obs] * 100
            scaled_obs[self.n_flow_obs:] = obs[self.n_flow_obs:] / 1e8
        else:
            scaled_obs[:, :self.n_flow_obs] = obs[:, :self.n_flow_obs] * 100
            scaled_obs[:, self.n_flow_obs:] = obs[:, self.n_flow_obs:] / 1e8
        return scaled_obs


class Controller(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.n_actions = np.prod(env.action_space.shape)
        self.n_obs = np.prod(env.observation_space.shape)
        self.action_scale = torch.from_numpy((env.action_space.high - env.action_space.low) / 2.0)
        self.action_bias = torch.from_numpy((env.action_space.high + env.action_space.low) / 2.0)

        self.actor = nn.Sequential(
            nn.Linear(self.n_obs, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 64), nn.Tanh(),
        )
        self.actor_mean = nn.Linear(64, self.n_actions)

    def act(self, obs):
        latent = self.actor(torch.tensor(obs.reshape(-1, self.n_obs), dtype=torch.float32))
        return torch.flatten(torch.sigmoid(self.actor_mean(latent)))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    device: str = 'cpu'
    seed: int = 0
    # Eval
    path: str = ''  # path to saved policy .pt file


if __name__ == "__main__":
    environment_config = make_result_dir(time_stamped=False, suffix="eval_trained_ppo")
    env = Darcy2DEnv(environment_config, 0)
    env = NormalizeObservation(env)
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
    all_reward = 0
    n_control_steps = 0

    actions_all = []
    productions_target_all = []
    productions_water_all = []
    pressure_all = []

    print("The PPO control case is running!")
    while not terminated:
        with torch.no_grad():
            action_vec = controller.act(obs)
            print(f"action = {action_vec}")
            obs, reward, terminated, truncated, info = env.step(action_vec)

            num_rows, num_columns = 1, 20
            reshaped_array = obs.reshape((num_rows, num_columns), order='F')
            rate_production_wells = reshaped_array[:, :12]
            actions_all.append(np.tile(action_vec, (num_rows, 1)))
            productions_target_all.append(rate_production_wells[:, 0::2])
            productions_water_all.append(rate_production_wells[:, 1::2])
            pressure_all.append(reshaped_array[:, 12:])

            print(action_vec, obs)
            print(f"reward: {reward}, terminated: {terminated}, truncated: {truncated}")
            all_reward += reward
            n_control_steps += 1
        print(f"The control case is done: {n_control_steps} steps, mean reward {all_reward / n_control_steps}")

    env.close()

    actions_concat = np.concatenate(actions_all, axis=0)
    productions_target_concat = np.concatenate(productions_target_all, axis=0)
    productions_water_concat = np.concatenate(productions_water_all, axis=0)
    pressure_concat = np.concatenate(pressure_all, axis=0)

    with PdfPages('data_plots.pdf') as pdf:
        plt.figure(figsize=(8, 6))
        for i in range(actions_concat.shape[1]):
            plt.plot(actions_concat[:, i], '-o', drawstyle='steps-post', label=f'Action {i + 1}')
        plt.xlabel('Time steps')
        plt.ylabel('Value')
        plt.ylim(-0.05, 1.05)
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
