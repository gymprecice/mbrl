import argparse
import logging
import random
import time
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim as optim
from environment import JetCylinder2DEnv
from gymnasium.vector.async_vector_env import AsyncVectorEnv
from gymnasium.vector import SyncVectorEnv
from gymprecice.utils.fileutils import make_result_dir
from gymprecice.utils.multienvutils import worker_with_lock

import tyro
import os
import pathlib
from dataclasses import dataclass
from utils_mbpo import *

try:
    from collections.abc import Iterable
except ImportError:
    Iterable = (tuple, list)

logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


class RescaleActionWrapper(gym.ActionWrapper):
    def __init__(self, env):
        super(RescaleActionWrapper, self).__init__(env)

        # Original action space (for reference): Box(-0.00025, 0.00025, (1,), float32)
        # New action space: Box(-1, 1, (1,), float32)
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)

        # Define the original action space bounds
        self.original_low = self.env.action_space.low
        self.original_high = self.env.action_space.high

    def action(self, action):
        # Rescale action from [-1, 1] to the original action space [-0.00025, 0.00025]
        scaled_action = self.original_low + (action + 1.0) * 0.5 * (self.original_high - self.original_low)
        return scaled_action


class WandBRewardRecoder(gym.Wrapper):
    """This wrapper will keep track of cumulative rewards and episode lengths"""

    def __init__(self, env: gym.Env, wandb_context=None, seed=0):
        """This wrapper will keep track of cumulative rewards and episode lengths.
        Args:
            env (Env): The environment to apply the wrapper
            deque_size: The size of the buffers :attr:`return_queue` and :attr:`length_queue`
        """
        super().__init__(env)
        self.episode_count = 0
        self.episode_returns: Optional[np.ndarray] = None
        self.episode_lengths: Optional[np.ndarray] = None
        self.wandb_context = wandb_context
        self.seed = seed

        self.total_reward_list = []

    def reset(self, **kwargs):
        """Resets the environment using kwargs and resets the episode returns and lengths."""
        observations, infos = super().reset(**kwargs)
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
        return observations, infos

    def step(self, action):
        """Steps through the environment, recording the episode statistics."""
        observations, rewards, dones, _, infos = self.env.step(action)
        self.episode_returns += rewards.flatten()
        self.episode_lengths += 1

        if self.num_envs == 1:
            dones = [dones]
        dones = list(dones)

        for i in range(len(dones)):
            if dones[i]:
                episode_return = self.episode_returns[i]
                episode_length = self.episode_lengths[i]
                if self.wandb_context:
                    metrics_dict = {
                        "rewards": episode_return / episode_length,
                        "episode": self.episode_count,
                    }
                    self.wandb_context.log(metrics_dict, commit=True)

                # print("Episode length:", episode_length)
                # raise NotImplementedError

                self.total_reward_list.append([self.episode_count, episode_return / episode_length])
                results_dir = pathlib.Path(os.getcwd()) / 'Results'
                results_dir.mkdir(parents=True, exist_ok=True)
                out_file = results_dir / f'total_reward_list_mbpo_seed_{self.seed}.txt'
                np.savetxt(out_file, np.array(self.total_reward_list))

                self.episode_count += 1
                self.episode_returns[i] = 0
                self.episode_lengths[i] = 0
        terminated = (dones if self.num_envs > 1 else dones[0],)
        truncated = False
        return (
            observations,
            rewards,
            terminated,
            truncated,
            infos,
        )

    def close(self):
        self.env.close()


def rollout_model_and_populate_sac_buffer(wrapped_dynamic_model, replay_buffer, sac_buffer, agent,
                                          rollout_length, rollout_batch_size, torch_generator,device):
    batch_obs, batch_act, *_ = replay_buffer.sample(rollout_batch_size)
    obs = batch_obs
    obs = torch.from_numpy(obs).to(device)
    # action = torch.from_numpy(batch_act).to(device)
    for i in range(rollout_length): # 1
        action = agent.act(obs)
        action = torch.from_numpy(action).to(device)
        next_obs, reward, terminated, truncated = wrapped_dynamic_model.step(obs, action, torch_generator)
        sac_buffer.add_batch(obs, action, next_obs, reward, terminated)
        obs = next_obs


class Gaussian_NN(nn.Module):
    def __init__(self, device, ensemble_size, num_elites,num_neurons, hidden_layers, obs_shape, act_shape,
                 learned_reward, reward_weight):
        super(Gaussian_NN,self).__init__()
        self.device = device
        self.ensemble_size = ensemble_size
        self.num_elites = min(num_elites,ensemble_size)
        self.elite_models = None
        self.learned_reward = learned_reward
        self.reward_weight = reward_weight

        self.obs_dim = obs_shape[0]
        self.act_dim = act_shape[0]
        self.input_dim = self.obs_dim + self.act_dim
        self.hidden_dim = num_neurons

        if self.learned_reward:
            self.output_dim = int(2*(self.obs_dim + 1))
            self.loss_weight_mask = torch.ones(self.obs_dim + 1, device=self.device)
            self.loss_weight_mask[-1] *=reward_weight

            # self.min_logvar_rew = nn.Parameter(-10 * torch.ones(1), requires_grad=False)
            # self.max_logvar_rew = nn.Parameter(-1 * torch.ones(1), requires_grad=False)

            # copied from mbrl
            self.min_logvar = nn.Parameter(torch.ones(1, self.obs_dim+1), requires_grad=False)
            self.max_logvar = nn.Parameter(torch.ones(1, self.obs_dim+1), requires_grad=False)
            # Limiting predicted state var
            self.min_logvar[:,:-1]*=-10
            self.max_logvar[:,:-1]*=0.5
            # Limiting predicted rew var
            self.min_logvar[:,-1]*=-10
            self.max_logvar[:,-1]*=-1

        else:
            self.output_dim = 2*self.obs_dim
            self.loss_weight_mask = torch.ones(self.obs_dim,device=self.device)
            # copied from mbrl
            self.min_logvar = nn.Parameter(-10 * torch.ones(1, self.obs_dim), requires_grad=False)
            self.max_logvar = nn.Parameter(0.5 * torch.ones(1, self.obs_dim), requires_grad=False)


        def create_ensemble_layer(input_size, output_size):
            return EnsembleLinearLayer(self.ensemble_size, input_size,output_size)

        # Build the NN
        self.NN = [create_ensemble_layer(self.input_dim, self.hidden_dim),torch.nn.SiLU()]
        for i in range(hidden_layers):
            self.NN.append(create_ensemble_layer(self.hidden_dim, self.hidden_dim))
            self.NN.append(torch.nn.SiLU())
        self.NN.append(create_ensemble_layer(self.hidden_dim, self.output_dim))
        self.NN = nn.Sequential(*self.NN)

        self.apply(truncated_normal_init)

    def forward(self, net_input, only_elite=False):
        # Switch mode when used for inference. It should be false in training
        if only_elite:
            self._toggle_layers_use_only_elite()

        out = self.NN(net_input)
        mean = out[...,:int(self.output_dim/2)]
        log_var = out[...,int(self.output_dim/2):]
        # Copied from pets paper, page 13
        log_var = self.max_logvar - F.softplus(self.max_logvar-log_var)
        log_var = self.min_logvar + F.softplus(log_var- self.min_logvar)

        # Switch the mode back
        if only_elite:
            self._toggle_layers_use_only_elite()
        return mean, log_var

    def gaussion_nll(self, mean, log_var, out_target):
        mean_state = mean[...,:-1]
        log_var_state = log_var[...,:-1]
        mean_reward = mean[...,-1]
        log_var_reward = log_var[...,-1]

        inv_var_state = (-log_var_state).exp()
        loss = (mean_state-out_target[...,:-1])**2 * inv_var_state + log_var_state
        loss = loss.mean((1,2)).sum() # sum loss in the dim of ensemble size
        loss += 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())

        # inv_var_rew = (-log_var_reward).exp()
        # loss_rew = (mean_reward - out_target[..., -1]) ** 2 * inv_var_rew + log_var_reward
        # loss_rew = loss_rew.mean(1).sum() # sum loss in the dim of ensemble size

        loss_rew = F.mse_loss(mean_reward, out_target[..., -1])

        loss = loss + self.reward_weight * loss_rew

        # inv_var = (-log_var).exp()
        # loss = (mean-out_target)**2 * inv_var + log_var
        # loss = loss * self.loss_weight_mask
        # loss = loss.mean((1,2)).sum() # sum loss in the dim of ensemble size
        # loss += 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())
        return loss

    def loss(self, input, out_target):
        mean, log_var = self.forward(input)
        return self.gaussion_nll(mean, log_var, out_target)

    def update(self,model_in, optimizer, target):
        optimizer.zero_grad()
        loss = self.loss(model_in, target)
        loss.backward()
        optimizer.step()
        return loss.item()

    def set_elite(self, elite_indices):
        if len(elite_indices) != self.ensemble_size:
            self.elite_models = list(elite_indices)

    def _toggle_layers_use_only_elite(self):
        if self.elite_models is None:
            return
        if self.ensemble_size > 1:
            for layer in self.NN:
                if isinstance(layer,EnsembleLinearLayer):
                    layer.set_elite(self.elite_models)
                    layer.toggle_use_only_elite()

    def save(self, save_dir):
        """Saves the model to the given directory."""
        model_dict = {
            "state_dict": self.state_dict(),
            "elite_models": self.elite_models,
        }
        torch.save(model_dict, pathlib.Path(save_dir) / "model_pets.pth")

    def load(self, load_dir):
        """Loads the model from the given path."""
        model_dict = torch.load(pathlib.Path(load_dir) / "model_pets.pth")
        self.load_state_dict(model_dict["state_dict"])
        self.elite_models = model_dict["elite_models"]


class Wrap_DynamicModel(object):
    '''
    The dynamic model output the delta between next observation and current obs. We wrap the dynamic model with this class
    so that the trajectory optimizer can directly evaluate the action sequence with this class.
    '''
    def __init__(self, dynamic_model, reward_func, terminate_func, device, ensemble_size,num_elites,
                 propagation_method, num_particles, sample_from_normal, rb_dtype, dm_lr, dm_weight_decay,
                 model_delta_obs, no_delta_list, train_horizon, learned_reward=False, normalize=True, seed=0,):
        self.device = torch.device(device)
        self.normalize = normalize
        self.ensemble_size = ensemble_size
        self.seed = seed
        self.train_horizon =train_horizon

        # Model definition
        self.dynamic_model = dynamic_model.to(self.device)
        self.terminate_func = terminate_func
        self.reward_func = reward_func
        self.model_delta = model_delta_obs
        self.no_delta_list = no_delta_list
        self.num_elites = min(num_elites, ensemble_size)
        self.learned_reward = learned_reward

        # Propagation
        self.propagation_method = propagation_method
        self.num_particles = num_particles
        self.sample_from_normal = sample_from_normal

        # classes for using and training the model
        state_preprocess_func = None
        self.input_normalizer = Normalizer(self.device, rb_dtype, state_preprocess_func)
        self.optimizor = optim.Adam(
            self.dynamic_model.parameters(),
            lr=dm_lr,
            weight_decay=dm_weight_decay,
            eps=1e-8,
        )

    def update_input_normalizer(self,*args):
        self.input_normalizer.update(*args)

    def _preprocess_batch_reward(self,batch_reward):
        return self.input_normalizer.normalize_reward(batch_reward)

    def _preprocess_batch_dataset(self,obs,act,next_obs,reward):
        target_out = next_obs
        obs = torch.from_numpy(obs).to(self.device)
        act = torch.from_numpy(act).to(self.device)
        reward = torch.from_numpy(reward).to(self.device)
        if self.normalize:
            model_input = self.input_normalizer.normalize_and_cat_input_tensor(obs,act)
        else:
            model_input = torch.concatenate((obs, act), axis=obs.ndim-1)
        target_out = torch.from_numpy(target_out).float().to(self.device)
        target_out = torch.concatenate((target_out, self._preprocess_batch_reward(reward)), axis=target_out.ndim - 1)
        return model_input, target_out

    def loss_traj(self, obs, act, next_obs, reward):
        def repeat_along_new_axis(arr, repetitions):
            expanded_arr = np.expand_dims(arr, axis=0)
            result = np.repeat(expanded_arr, repetitions, axis=0)
            return result

        obs = repeat_along_new_axis(obs, self.ensemble_size)
        act = repeat_along_new_axis(act, self.ensemble_size)
        next_obs = repeat_along_new_axis(next_obs, self.ensemble_size)
        reward = repeat_along_new_axis(reward, self.ensemble_size)

        pred_next_obs = obs
        mse = 0
        for timestep in range(self.train_horizon):
            model_input, target_out = self._preprocess_batch_dataset(pred_next_obs, act[:,:,timestep], next_obs[:,:,timestep], reward[:,:,timestep])
            out, _ = self.dynamic_model(model_input)
            if self.learned_reward:
                pred_next_obs = tensor_to_numpy(out[...,:-1])
            mse += F.mse_loss(out, target_out, reduction="none")
        return mse

    def train_dynamic_model(self, obs, act, next_obs, reward):
        def repeat_along_new_axis(arr, repetitions):
            expanded_arr = np.expand_dims(arr, axis=0)
            result = np.repeat(expanded_arr, repetitions, axis=0)
            return result

        obs = repeat_along_new_axis(obs, self.ensemble_size)
        act = repeat_along_new_axis(act, self.ensemble_size)
        next_obs = repeat_along_new_axis(next_obs, self.ensemble_size)
        reward = repeat_along_new_axis(reward, self.ensemble_size)

        pred_next_obs = obs
        loss = 0
        self.optimizor.zero_grad()
        for timestep in range(self.train_horizon):
            model_input, target_out = self._preprocess_batch_dataset(pred_next_obs, act[:,:,timestep], next_obs[:,:,timestep], reward[:,:,timestep])
            out, _ = self.dynamic_model(model_input)
            if self.learned_reward:
                pred_next_obs = tensor_to_numpy(out[...,:-1])
            loss += self.dynamic_model.loss(model_input, target_out)
        loss.backward()
        self.optimizor.step()
        return loss.item()

    def eval_score(self, obs, act, next_obs, reward):
        # Shape: obs [batchsize, obs_dim]  next_obs [batchsize, 3, obs_dim]
        def repeat_along_new_axis(arr, repetitions):
            expanded_arr = np.expand_dims(arr, axis=0)
            result = np.repeat(expanded_arr, repetitions, axis=0)
            return result

        obs = repeat_along_new_axis(obs, 7)
        act = repeat_along_new_axis(act, 7)
        next_obs = repeat_along_new_axis(next_obs, 7)
        reward = repeat_along_new_axis(reward, 7)

        pred_next_obs = obs
        mse = 0
        with torch.no_grad():
            for timestep in range(self.train_horizon):
                model_input, target_out = self._preprocess_batch_dataset(pred_next_obs, act[:,:,timestep], next_obs[:,:,timestep], reward[:,:,timestep])
                out, _ = self.dynamic_model(model_input)
                if self.learned_reward:
                    pred_next_obs = tensor_to_numpy(out[...,:-1])
                mse += F.mse_loss(out, target_out, reduction="none")
        return mse

    def predict(self, obs, act, shuf_order, unshuf_order, sample=False, rng=None):
        with torch.no_grad():
            model_input = self.input_normalizer.normalize_and_cat_input_tensor(obs, act)
            batch_size = model_input.shape[0]
            # shuffle the input
            num_elite = min(self.ensemble_size,self.num_elites)
            shuffled_input = model_input[shuf_order].reshape(num_elite, batch_size // num_elite, -1)
            out_mean_next_state, log_var_next_state = self.dynamic_model(shuffled_input,only_elite=True)
            # Unshuffle the output
            out_mean_next_state = out_mean_next_state.clone().reshape(batch_size, -1)[unshuf_order]
            log_var_next_state = log_var_next_state.clone().reshape(batch_size, -1)[unshuf_order]
            if self.learned_reward:
                reward = out_mean_next_state[...,-1]
                log_var_reward = log_var_next_state[...,-1]
                out_mean_next_state = out_mean_next_state[...,:-1]
                log_var_next_state = log_var_next_state[...,:-1]
            else:
                reward = None
            if sample:
                variances_next_state = log_var_next_state.exp()
                std_next_state = torch.sqrt(variances_next_state)
                out_mean_next_state = torch.normal(out_mean_next_state, std_next_state, generator=rng)
                # if self.learned_reward:
                #     variances_reward = log_var_reward.exp()
                #     std_reward = torch.sqrt(variances_reward)
                #     reward = torch.normal(reward,std_reward)

            if self.model_delta:
                mean_next_state = out_mean_next_state + obs
                if self.no_delta_list is not None:
                    for i in self.no_delta_list:
                        mean_next_state[...,i] = out_mean_next_state[...,i]
            else:
                mean_next_state = out_mean_next_state
            if reward is None:
                reward = self.reward_func(act, mean_next_state).squeeze(1)
        return mean_next_state, reward

    def step(self, obs, act, torch_generator):
        sample = self.sample_from_normal and not self.propagation_method == 'E'
        shuf_order, unshuf_order = None, None
        if self.propagation_method == 'E' or self.num_particles==1:
            shuf_order = torch.arange(obs.shape[0], device=self.device)
            unshuf_order = shuf_order
        elif self.propagation_method == 'TS-inf':
            shuf_order, unshuf_order = get_shuffle_and_unshuffle_indices(obs.shape[0], device=self.device)
        elif self.propagation_method == 'TS1':
            pass
        else:
            raise ValueError('Propagation_method must be E or TS1 or TS-inf')

        if self.propagation_method == 'TS1':
            shuf_order, unshuf_order = get_shuffle_and_unshuffle_indices(obs.shape[0], device=self.device)
        next_obs, reward = self.predict(obs, act, shuf_order, unshuf_order,
                                                           sample=sample,rng=torch_generator)
        terminate = self.terminate_func(act, next_obs)
        truncated = terminate.detach().clone()
        return next_obs, reward, terminate, truncated

    def Evaluate_population(self, population, state, torch_generator):
        # population.shape: [population_size, plan_horizon, act_dim]
        population_size, _, _ = population.shape
        state = torch.tensor(state, device=self.device,dtype=torch.float32)
        sample = self.sample_from_normal and not self.propagation_method == 'E'

        # Creat many particles to evaluate each action sequence in the population
        population = torch.repeat_interleave(population, self.num_particles, dim=0)
        state_batch = torch.tile(state, [self.num_particles*population_size,1]) # shape: [population_size*num_particles,state]
        total_reward = torch.zeros([self.num_particles*population_size],
                                   dtype=torch.float32, device=population.device)
        # Decide the order of input according to the propagation_method
        # 'E' does not require changing the order
        # 'TS1' requires changing the bootstrap model in the prediction at each timestep
        if self.propagation_method == 'E' or self.num_particles==1:
            shuf_order = torch.arange(state_batch.shape[0], device=self.device)
            unshuf_order = shuf_order
        elif self.propagation_method == 'TS-inf':
            shuf_order, unshuf_order = get_shuffle_and_unshuffle_indices(state_batch.shape[0], device=self.device)
        elif self.propagation_method == 'TS1':
            pass
        else:
            raise ValueError('Propagation_method must be E or TS1 or TS-inf')

        for timestep in range(population.shape[1]):
            if self.propagation_method == 'TS1':
                shuf_order, unshuf_order = get_shuffle_and_unshuffle_indices(state_batch.shape[0], device=self.device)
            action_batch = population[:, timestep]
            state_batch, reward = self.predict(state_batch, action_batch, shuf_order, unshuf_order,
                                                               sample=sample,rng=torch_generator)
            total_reward += reward

        total_reward = total_reward.reshape(-1, self.num_particles)
        total_reward = total_reward.mean(dim=1)
        return total_reward

    def save(self):
        work_dir = os.getcwd()
        work_dir = pathlib.Path(work_dir) / 'Results'/f'pets_seed_{self.seed}'
        # Check if the directory exists
        if not work_dir.exists():
            # If it doesn't exist, create it
            work_dir.mkdir(parents=True, exist_ok=True)
        self.dynamic_model.save(work_dir)
        self.input_normalizer.save(work_dir)

    def load(self, dir):
        self.dynamic_model.load(dir)
        self.input_normalizer.load(dir)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim, action_lb, action_ub):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, act_dim)
        self.fc_logstd = nn.Linear(hidden_dim, act_dim)

        self.min_logstd = nn.Parameter(-5 * torch.ones(1, act_dim), requires_grad=False)
        self.max_logstd = nn.Parameter(2 * torch.ones(1, act_dim), requires_grad=False)

        self.action_scale = nn.Parameter(torch.tensor((action_ub-action_lb) / 2.0, dtype=torch.float32), requires_grad=False)
        self.action_bias = nn.Parameter(torch.tensor((action_ub+action_lb) / 2.0, dtype=torch.float32), requires_grad=False)

    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = self.min_logstd + 0.5 * (self.max_logstd - self.min_logstd) * (log_std + 1)
        return mean, log_std

    def get_action(self, x):
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # U # for reparameterization trick (mean + std * N(0,1))
        y_t = torch.tanh(x_t) # a
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t) # miu(U)
        # Enforcing Action Bound
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


class SoftQNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim+act_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

        self.fc4 = nn.Linear(obs_dim+act_dim, hidden_dim)
        self.fc5 = nn.Linear(hidden_dim, hidden_dim)
        self.fc6 = nn.Linear(hidden_dim, 1)

    def forward(self, s, a):
        input = torch.cat([s, a], 1)
        x1 = F.relu(self.fc1(input))
        x1 = F.relu(self.fc2(x1))
        x1 = self.fc3(x1)

        x2 = F.relu(self.fc4(input))
        x2 = F.relu(self.fc5(x2))
        x2 = self.fc6(x2)
        return x1, x2


class SAC(object):
    def __init__(self,args, device, obs_dim, act_dim, hidden_dim, action_space, q_lr, policy_lr,target_update_interval,
                 policy_frequency, gamma=0.99, tau=0.005, alpha=0.2, automatic_entropy_tuning=True):
        self.args = args
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.q_lr = q_lr
        self.policy_lr = policy_lr
        self.automatic_entropy_tuning = automatic_entropy_tuning
        self.target_update_interval = target_update_interval
        self.policy_frequency = policy_frequency

        # Policy type is Gaussian
        self.actor = Actor(obs_dim, act_dim, hidden_dim, action_space.low, action_space.high).to(self.device)
        self.critic = SoftQNetwork(obs_dim, act_dim, hidden_dim).to(self.device)
        self.critic_target = SoftQNetwork(obs_dim, act_dim, hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(list(self.actor.parameters()), lr=policy_lr)
        self.critic_optimizer = optim.Adam(list(self.critic.parameters()), lr=q_lr)

        if automatic_entropy_tuning:
            self.target_entropy = -torch.prod(torch.Tensor(action_space.shape)).to(device).item()
            self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
            self.alpha = torch.exp(self.log_alpha).item()
            self.a_optimizer = optim.Adam([self.log_alpha], lr=args.q_lr)
        else:
            self.alpha = args.alpha
            print("Automatic entropy tuning is disabled")

    def select_action(self, state, evaluate=False):
        # Ensure the state is a torch tensor
        if isinstance(state, np.ndarray):
            # Convert numpy array to tensor with float32 type
            state = torch.from_numpy(state).float()
        elif isinstance(state, torch.Tensor):
            # Convert tensor to float32 if it's not already
            state = state.float()

        # Move the state to the correct device
        state = state.to(self.device)

        # Get the action based on evaluation mode
        if not evaluate:
            action, _, _ = self.actor.get_action(state)
        else:
            _, _, action = self.actor.get_action(state)
        return action.detach().cpu().numpy()

    def act(self,state, evaluate=False):
        return self.select_action(state, evaluate)

    def update_parameters(self, replay_buffer, batch_size, updates,global_step=0):
        batch_obs, batch_act, batch_next_obs, batch_reward, batch_done = replay_buffer.sample_sequential(batch_size,
                                                                                                    replace=False)
        batch_obs = torch.from_numpy(batch_obs).float().to(self.device)
        batch_act = torch.from_numpy(batch_act).float().to(self.device)
        batch_next_obs = torch.from_numpy(batch_next_obs).float().to(self.device)
        batch_reward = torch.from_numpy(batch_reward).float().to(self.device)
        batch_done = torch.from_numpy(batch_done).float().to(self.device)

        # Train the Critc
        with torch.no_grad():
            next_state_actions, next_state_log_pi, _ = self.actor.get_action(batch_next_obs)
            qf1_next_target,qf2_next_target = self.critic_target(batch_next_obs, next_state_actions)
            min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - self.alpha * next_state_log_pi
            next_q_value = batch_reward + (1 - batch_done) * self.gamma * (min_qf_next_target)

        qf1_a_values,qf2_a_values = self.critic(batch_obs, batch_act)
        qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
        qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
        qf_loss = qf1_loss + qf2_loss

        self.critic_optimizer.zero_grad()
        qf_loss.backward()
        self.critic_optimizer.step()

        if global_step % self.policy_frequency == 0:
            for _ in range(self.policy_frequency):
                # Train the Actor
                pi, log_pi, _ = self.actor.get_action(batch_obs)
                qf1_pi, qf2_pi = self.critic(batch_obs, pi)
                min_qf_pi = torch.min(qf1_pi, qf2_pi)
                actor_loss = ((self.alpha * log_pi) - min_qf_pi).mean()

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                if self.automatic_entropy_tuning:
                    with torch.no_grad():
                        _, log_pi, _ = self.actor.get_action(batch_obs)
                    alpha_loss = (-self.log_alpha.exp() * (log_pi + self.target_entropy)).mean()

                    self.a_optimizer.zero_grad()
                    alpha_loss.backward()
                    self.a_optimizer.step()
                    self.alpha = self.log_alpha.exp().item()

        if updates % self.target_update_interval == 0:
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save(self, filepath):
        """Save the model parameters."""
        checkpoint = {
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'log_alpha': self.log_alpha if self.automatic_entropy_tuning else None,
            'a_optimizer_state_dict': self.a_optimizer.state_dict() if self.automatic_entropy_tuning else None,
            'alpha': self.alpha
        }
        torch.save(checkpoint, filepath)
        print(f"Model saved to {filepath}")

    def load(self, filepath):
        """Load the model parameters."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        if self.automatic_entropy_tuning and 'log_alpha' in checkpoint and checkpoint['log_alpha'] is not None:
            self.log_alpha = checkpoint['log_alpha']
            self.a_optimizer.load_state_dict(checkpoint['a_optimizer_state_dict'])
            self.alpha = self.log_alpha.exp().item()
        elif 'alpha' in checkpoint:
            self.alpha = checkpoint['alpha']
        print(f"Model loaded from {filepath}")

def no_terminate_func(act: torch.Tensor, next_obs: torch.Tensor) -> torch.Tensor:
    assert len(next_obs.shape) == 2
    done = torch.Tensor([False]).repeat(len(next_obs)).bool().to(next_obs.device)
    done = done[:, None]
    return done

def save_mbpo(agent, step):
    work_dir = os.getcwd()
    work_dir = pathlib.Path(work_dir) / 'Results'
    # Check if the directory exists
    if not work_dir.exists():
        # If it doesn't exist, create it
        work_dir.mkdir(parents=True, exist_ok=True)
    filename = f'sac_model_step_{step}.pt'
    agent.save(work_dir / filename)


def load_mbpo(agent, load_path):
    load_path = pathlib.Path(load_path)

    # Check if the file exists
    if not load_path.exists():
        raise FileNotFoundError(f"No such file: {load_path}")

    # Load the model
    agent.load(load_path)
    print(f"Model loaded from {load_path}")


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    device: str = 'cuda:0' # 0 1 2
    num_envs: int = 1
    num_steps: int = 16000  # 150000
    seed: int = 2 # 0 or 1
    torch_deterministic: bool = True
    max_episode_steps: int = 80 # 80
    track: bool = True  # True or False
    wandb_project_name: str = "MBPO_Jet"

    # Replay buffer
    initialize_steps: int = 80 # 128
    rb_dtype: str = "double"

    # Dynamic Model
    propagation_method: str = 'TS1'  # E or TS1 or TS-inf  Only perform TS1 or TS-inf with ensemble models
    deterministic: bool = False  # true or false
    ensemble_size: int = 7  # 1 or 7
    num_elites: int = 5  # 1 or 5
    train_horizon: int = 3 # 1 to 3
    model_delta_obs: bool = False
    learned_reward: bool = True
    reward_weight: float = 400 # 1 - 200
    validation_ratio: float = 0.2 # 0.2
    patience: int = 5
    no_delta_list: str = None # Will be rewrote later bcz we cannot store list here
    hidden_layers: int = 3
    num_neurons: int = 300
    train_epochs: int = 12
    train_batchsize: int = 256
    dm_lr: float = 0.00028
    dm_weight_decay: float = 0.00010
    freq_train_model: int = 80 # 60
    sample_from_normal: bool = True  # True or False
    num_particles: int = 20  # 1 20

    # Rollout for Training SAC
    effective_model_rollouts_per_step: int= 100 # 400
    num_sac_updates_per_step: int= 3 # 8
    sac_updates_every_steps: int= 1 # 2
    rollout_schedule: int=1
    '''Will rewrite later, schedule the rollout length according to the number of episode'''

    # SAC Config
    hidden_dim = 256
    alpha: float = 0.2
    autotune: bool = True
    q_lr: float = 1e-3
    policy_lr: float = 3e-4
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient (default: 0.005)"""
    sac_batch_size: int = 128 # 128 256
    noise_clip: float = 0.5
    target_update_interval: int=1
    policy_frequency: int = 1
    rollout_length: int = 3 # 1 to 3


# These are the mean and std of randomly sampled observation. They are pre-computed for initialization.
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
    environment_config = make_result_dir()
    args = tyro.cli(Args)
    args.num_updates = args.num_steps//args.max_episode_steps
    args.rollout_schedule = [20, 80, 1, 6] # [50, 100, 3, 6] [20, 60, 1, 3]  [20, 100, 1, 6]
    for arg in vars(args):
        print(arg, getattr(args, arg))

    wandb_recorder = None
    if args.track:
        try:
            import wandb

            run_name = ('MBPO_rollout_6_update_3_batchsize_128_'+time.strftime('%m-%d-%H-%M', time.localtime()))
            wandb_recorder = wandb.init(
                project=args.wandb_project_name,
                # entity=args.wandb_entity,
                sync_tensorboard=False,
                config=vars(args),
                name=run_name,
                monitor_gym=False,
                save_code=True,
            )
        except ImportError as err:
            logger.error("wandb is not installed, run `pip install gymprecice[vis]`")
            raise err

    # deterministic training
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
            env = JetCylinder2DEnv(options, idx)
            if wrappers is not None:
                if callable(wrappers):
                    env = wrappers(env)
                elif isinstance(wrappers, Iterable) and all(
                        [callable(w) for w in wrappers]
                ):
                    for wrapper in wrappers:
                        env = wrapper(env)
                else:
                    raise NotImplementedError
            return env

        return _make_env

    env_fns = []
    for idx in range(args.num_envs):
        env_fns.append(
            make_env(
                options=environment_config, idx=idx, wrappers=[gym.wrappers.ClipAction,RescaleActionWrapper]
            )
        )

    # env setup
    # envs = AsyncVectorEnv(
    #     env_fns=env_fns, context="fork", shared_memory=False, worker=worker_with_lock
    # )
    envs = SyncVectorEnv(env_fns=env_fns)

    assert isinstance(
        envs.single_action_space, gym.spaces.Box
    ), "only continuous action space is supported"

    envs = gym.wrappers.TransformObservation(envs, lambda obs: (obs-mean_obs)/std_obs)
    envs = WandBRewardRecoder(envs, wandb_recorder,args.seed)

    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    obs_dim = np.prod(envs.single_observation_space.shape)
    act_dim = np.prod(envs.single_action_space.shape)
    action_lb = envs.single_action_space.low
    action_ub = envs.single_action_space.high

    # Instance all component
    agent =  SAC(args, device, obs_dim, act_dim, args.hidden_dim, envs.single_action_space, args.q_lr, args.policy_lr,
                     args.target_update_interval, args.policy_frequency, gamma=args.gamma, tau=args.tau,
                     alpha=args.alpha, automatic_entropy_tuning=args.autotune)
    replay_buffer = Replay_Buffer(args.num_steps, envs.single_observation_space.shape, envs.single_action_space.shape,
                                  args.ensemble_size, args.rb_dtype, args.train_horizon, rng)
    dynamic_model = Gaussian_NN(args.device, args.ensemble_size, args.num_elites,args.num_neurons,
                                args.hidden_layers, envs.single_observation_space.shape, envs.single_action_space.shape,
                                args.learned_reward, args.reward_weight)
    reward_fn=None
    wrapped_dynamic_model = Wrap_DynamicModel(dynamic_model, reward_fn, no_terminate_func, args.device,
                 args.ensemble_size, args.num_elites, args.propagation_method, args.num_particles, args.sample_from_normal,
                args.rb_dtype, args.dm_lr, args.dm_weight_decay, args.model_delta_obs, args.no_delta_list,
                args.train_horizon, args.learned_reward, normalize=True, seed=args.seed )
    model_trainer = Model_Trainer(wrapped_dynamic_model,args.train_batchsize,args.learned_reward)
    print(dynamic_model)

    # save_mbpo(agent, 0)
    # load_mbpo(agent, path)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()

    obs = envs.reset()[0]
    envs.action_space.seed(args.seed)
    # Pre-fill the ReplayBuffer
    # obs = Rollout_Trajectories_To_Fill_ReplayBuffer(envs, obs, agent, args.initialize_steps, replay_buffer, args.max_episode_steps)

    rollout_length = 1
    sac_buffer_capacity = args.num_sac_updates_per_step * args.sac_batch_size * args.freq_train_model # 2*64*32
    rollout_batch_size = int(sac_buffer_capacity/rollout_length)
    # ensure that rollout_batch_size is divisible by num_elites so we can use the emsemble model to rollout
    rollout_batch_size = args.num_elites * round(rollout_batch_size / args.num_elites)
    sac_buffer = Replay_Buffer(sac_buffer_capacity, envs.single_observation_space.shape, envs.single_action_space.shape,
                                  1, 'float32', 1, rng)

    obss = np.zeros(
        (args.max_episode_steps+1, args.num_envs) + envs.single_observation_space.shape
    )
    actions = np.zeros(
        (args.max_episode_steps+1, args.num_envs) + envs.single_action_space.shape
    )
    rewards = np.zeros((args.max_episode_steps+1, args.num_envs))
    dones = np.zeros((args.max_episode_steps+1, args.num_envs))

    # ---------------------------------------------------------
    # --------------------- Training Loop ---------------------
    updates_made = 0

    for update in range(1, args.num_updates + 1):
        total_reward = 0.0
        for step in range(0, args.max_episode_steps):
            action = agent.act(obs)
            next_obs, reward, terminations, truncations, info = envs.step(action)
            terminations = np.array(terminations)[0]
            obss[step] = obs
            actions[step] = action
            rewards[step] = reward
            if np.any(terminations) or truncations:
                real_next_obs = np.stack(info["final_observation"])
                obss[-1] = real_next_obs
                dones[-1] = terminations
                replay_buffer.add_episode(obss, actions, rewards, dones)
            dones[step] = terminations
            obs = next_obs
            total_reward = total_reward + reward

            if len(replay_buffer) >= args.train_batchsize and global_step % args.freq_train_model == 0:
                model_trainer.Train_dynamic_model(replay_buffer, epoch=None,
                                                  val_ratio=args.validation_ratio,
                                                  patience=args.patience)
                wrapped_dynamic_model.save()

                rollout_length = int(
                    truncated_linear(*(args.rollout_schedule + [update*args.num_envs]))
                )
                rollout_batch_size = int(sac_buffer_capacity / rollout_length)
                rollout_batch_size = args.num_elites * round(rollout_batch_size / args.num_elites)

                sac_buffer.reset_buffer()
                rollout_model_and_populate_sac_buffer(wrapped_dynamic_model, replay_buffer, sac_buffer, agent,
                                                      rollout_length, rollout_batch_size, torch_generator, device)

            # Agent update
            for _ in range(args.num_sac_updates_per_step):
                if (global_step + 1) % args.sac_updates_every_steps != 0 or \
                    sac_buffer.count_transition < args.sac_batch_size: # or len(replay_buffer) < args.sac_batch_size:
                    break
                agent.update_parameters(sac_buffer, args.sac_batch_size, updates_made,global_step)
                updates_made += 1

            global_step += 1

        if update*args.num_envs%10==0:
            save_mbpo(agent, update*args.num_envs)
    envs.close()
