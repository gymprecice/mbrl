import logging
import random
import time
import os
from dataclasses import dataclass

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from gymnasium.vector.sync_vector_env import SyncVectorEnv
from matplotlib.backends.backend_pdf import PdfPages

from environment import Darcy2DEnv
from gymprecice.utils.fileutils import make_result_dir
from pets_controller import Gaussian_NN, Wrap_DynamicModel, no_terminate_func, NormalizeObservation
from utils_pets import *

import tyro

try:
    from collections.abc import Iterable
except ImportError:
    Iterable = (tuple, list)

logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


class WandBRewardRecoder(gym.Wrapper):
    """Track cumulative rewards and episode lengths."""

    def __init__(self, env: gym.Env, wandb_context=None, seed=0):
        super().__init__(env)
        self.episode_count = 0
        self.episode_returns = None
        self.episode_lengths = None
        self.wandb_context = wandb_context
        self.seed = seed
        self.total_reward_list = []

    def reset(self, **kwargs):
        observations, infos = super().reset(**kwargs)
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
        return observations, infos

    def step(self, action):
        observations, rewards, dones, _, infos = self.env.step(action)
        self.episode_returns += rewards.flatten()
        self.episode_lengths += 1

        dones = [dones] if self.num_envs == 1 else list(dones)
        for i in range(len(dones)):
            if dones[i]:
                episode_return = self.episode_returns[i]
                episode_length = self.episode_lengths[i]
                if self.wandb_context:
                    self.wandb_context.log(
                        {"rewards": episode_return / episode_length, "episode": self.episode_count},
                        commit=True)
                self.total_reward_list.append([self.episode_count, episode_return / episode_length])
                np.savetxt(f'total_reward_list_Pets_seed_{self.seed}.txt', np.array(self.total_reward_list))
                self.episode_count += 1
                self.episode_returns[i] = 0
                self.episode_lengths[i] = 0
        terminated = (dones if self.num_envs > 1 else dones[0],)
        truncated = False
        return observations, rewards, terminated, truncated, infos

    def close(self):
        self.env.close()


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    device: str = 'cuda:1'
    expname: str = ''
    num_envs: int = 1
    num_steps: int = 26000
    seed: int = 1
    torch_deterministic: bool = True
    max_episode_steps: int = 32
    track: bool = True
    wandb_project_name: str = "PETS_Darcy_V3"
    # Replay buffer
    initialize_steps: int = 288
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
    validation_ratio: float = 0.0
    patience: int = 12
    train_batchsize: int = 32
    dm_lr: float = 0.00028
    dm_weight_decay: float = 0.00010
    freq_train_model: int = 96
    # CEM
    sample_from_normal: bool = True
    num_particles: int = 20
    num_iters: int = 5
    planning_horizon: int = 10
    population_size: int = 800
    elite_ratio: float = 0.16
    alpha: float = 0.12
    truncated_normal: bool = True
    # Eval
    path: str = ''  # path to saved checkpoint directory


if __name__ == "__main__":
    environment_config = make_result_dir(time_stamped=False, suffix="eval_trained_pets")
    args = tyro.cli(Args)
    args.num_updates = args.num_steps // args.max_episode_steps
    run_name = (f'Eval_plan_{args.planning_horizon}_elite_{args.elite_ratio}_'
                + time.strftime('%m-%d-%H-%M', time.localtime()))

    wandb_recorder = None
    if args.track:
        try:
            import wandb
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
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    rng = np.random.default_rng(seed=args.seed)
    torch_generator = torch.Generator(device=args.device)
    torch_generator.manual_seed(args.seed)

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

    envs = WandBRewardRecoder(envs, wandb_recorder)
    envs = NormalizeObservation(envs)

    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    num_action = np.prod(act_shape)

    dynamic_model = Gaussian_NN(args.device, args.ensemble_size, args.num_elites, args.num_neurons,
                                args.hidden_layers, obs_shape, act_shape, args.learned_reward, args.reward_weight)
    wrapped_dynamic_model = Wrap_DynamicModel(dynamic_model, None, no_terminate_func, args.device,
                                              args.ensemble_size, args.num_elites, args.propagation_method,
                                              args.num_particles, args.sample_from_normal,
                                              args.rb_dtype, args.dm_lr, args.dm_weight_decay, args.model_delta_obs,
                                              args.no_delta_list, args.seed, args.learned_reward, normalize=True)
    optimizer = CEM(args.device, num_action, args.planning_horizon, args.population_size, args.elite_ratio,
                    args.alpha, envs.single_action_space.low, envs.single_action_space.high)
    print(dynamic_model)

    if not args.path:
        raise ValueError('--path must be set to a checkpoint directory')
    print(f'Loading dynamic model from {args.path}')
    wrapped_dynamic_model.load(args.path)

    global_step = 0
    total_reward_list = []
    val_score_list, val_score_rew_list = [], []

    obs = envs.reset()[0]
    envs.action_space.seed(args.seed)

    actions_all = []
    productions_target_all = []
    productions_water_all = []
    pressure_all = []

    for update in range(1, 2):
        total_reward = 0.0
        optimizer.reset_mean_and_std()
        for step in range(args.max_episode_steps):
            action_vec = Optimize_Action_With_CEM(args.num_iters, optimizer, obs, wrapped_dynamic_model,
                                                  torch_generator, planning_horizon=args.planning_horizon)
            obs, reward, terminated, truncated, info = envs.step(action_vec)
            num_rows, num_columns = 1, 20
            reshaped_array = obs.reshape((num_rows, num_columns), order='F')
            rate_production_wells = reshaped_array[:, :12]
            actions_all.append(np.tile(action_vec, (num_rows, 1)))
            productions_target_all.append(rate_production_wells[:, 0::2])
            productions_water_all.append(rate_production_wells[:, 1::2])
            pressure_all.append(reshaped_array[:, 12:])
            total_reward += reward
            global_step += 1

        episode_reward = (total_reward / args.max_episode_steps)[0]
        print(f'Log: Step {global_step + args.initialize_steps}, Reward {episode_reward}')
        total_reward_list.append([update, episode_reward])
        np.savez(f'total_reward_list_Pets_seed_{args.seed}',
                 total_reward_list=np.array(total_reward_list),
                 val_score_list=np.array(val_score_list),
                 val_score_rew_list=np.array(val_score_rew_list))

    envs.close()

    actions_concat = np.concatenate(actions_all, axis=0)
    productions_target_concat = np.concatenate(productions_target_all, axis=0)
    productions_water_concat = np.concatenate(productions_water_all, axis=0)
    pressure_concat = np.concatenate(pressure_all, axis=0)

    with PdfPages('data_plots.pdf') as pdf:
        plt.figure(figsize=(8, 6))
        for i in range(actions_concat.shape[1]):
            plt.plot(actions_concat[:, i], '-o', drawstyle='steps-post', label=f'Series {i + 1}')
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
