import logging
import random
import time
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from environment import Darcy2DEnv
from gymnasium.vector import SyncVectorEnv

from gymprecice.utils.fileutils import make_result_dir

import tyro
import os
import pathlib
from dataclasses import dataclass
from torch import optim as optim
from utils_pets import (
    EnsembleLinearLayer,
    truncated_normal_init,
    Normalizer,
    Replay_Buffer,
    Model_Trainer,
    CEM,
    RandomAgent,
    Optimize_Action_With_CEM,
    get_shuffle_and_unshuffle_indices,
)

try:
    from collections.abc import Iterable
except ImportError:
    Iterable = (tuple, list)

logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

def Rollout_Trajectories_To_Fill_ReplayBuffer(env, obs, agent, steps, replay_buffer, max_episode_steps=96):
    step = 0
    while step < steps:
        # obs, _ = env.reset(seed=None)

        terminated = False
        truncated = False
        while not terminated and not truncated:
            action = agent.act()
            next_obs, reward, terminated, truncated, info = env.step(action)
            # if step % max_episode_steps !=0 and step % max_episode_steps != max_episode_steps-1:
            replay_buffer.add(obs, action, next_obs, reward, terminated[0], truncated)
            obs = next_obs
            step += 1
    return next_obs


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

        loss_rew = F.mse_loss(mean_reward, out_target[..., -1])

        loss = loss + self.reward_weight * loss_rew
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
                 model_delta_obs, no_delta_list, seed=0, learned_reward=False, normalize=True):
        self.device = torch.device(device)
        self.normalize = normalize
        self.ensemble_size = ensemble_size
        self.seed=seed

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
        if self.model_delta:
            target_out = next_obs-obs
            if self.no_delta_list is not None:
                for i in self.no_delta_list:
                    target_out[...,i] = next_obs[...,i]
        obs = torch.from_numpy(obs).to(self.device)
        act = torch.from_numpy(act).to(self.device)
        reward = torch.from_numpy(reward).to(self.device)
        if self.normalize:
            model_input = self.input_normalizer.normalize_and_cat_input_tensor(obs,act)
        else:
            model_input = torch.concatenate((obs, act), axis=obs.ndim-1).float()
        target_out = torch.from_numpy(target_out).float().to(self.device)
        target_out = torch.concatenate((target_out, self._preprocess_batch_reward(reward)), axis=target_out.ndim - 1)
        return model_input, target_out

    def train_dynamic_model(self, obs, act, next_obs, reward):
        model_input, target_out = self._preprocess_batch_dataset(obs,act,next_obs, reward)
        self.optimizor.zero_grad()
        loss = self.dynamic_model.loss(model_input, target_out)
        loss.backward()
        self.optimizor.step()
        return loss.item()

    def predict(self, obs, act, shuf_order, unshuf_order, sample=False, rng=None):
        with torch.no_grad():
            if self.normalize:
                model_input = self.input_normalizer.normalize_and_cat_input_tensor(obs, act)
            else:
                model_input = torch.concatenate((obs, act), axis=obs.ndim - 1).float()
            # model_input = self.input_normalizer.normalize_and_cat_input_tensor(obs, act)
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
                # print(torch.sum(std_next_state >= 0),np.prod(variances_next_state.shape))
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
            if reward is None:
                reward = self.reward_func(act, mean_next_state).squeeze(1)
        return mean_next_state, reward

    def eval_score(self, obs, act, next_obs, reward):
        with torch.no_grad():
            model_input, target_out = self._preprocess_batch_dataset(obs, act, next_obs,reward)
            out, _ = self.dynamic_model(model_input)
            mse = F.mse_loss(out, target_out, reduction="none")
        return mse

    def Evaluate_population(self, population, state, torch_generator, planning_horizon=30):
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

        for timestep in range(min(population.shape[1],planning_horizon)):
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


def no_terminate_func(act: torch.Tensor, next_obs: torch.Tensor) -> torch.Tensor:
    assert len(next_obs.shape) == 2
    done = torch.Tensor([False]).repeat(len(next_obs)).bool().to(next_obs.device)
    done = done[:, None]
    return done

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    device: str = 'cuda:0' # 0 1 2
    expname: str = ''
    num_envs: int = 1
    num_steps: int = 26000  # 150000
    seed: int = 1 # 0 or 1
    torch_deterministic: bool = True
    max_episode_steps: int = 32
    track: bool = True  # True or False
    wandb_project_name: str = "PETS_Darcy"

    # Replay buffer
    initialize_steps: int = 288 # 32*9=288 
    rb_dtype: str = "double"

    # Dynamic Model
    propagation_method: str = 'TS1'  # E or TS1 or TS-inf  Only perform TS1 or TS-inf with ensemble models
    deterministic: bool = False  # true or false
    ensemble_size: int = 7  # 1 or 7
    num_elites: int = 5  # 1 or 5
    model_delta_obs: bool = True
    learned_reward: bool = True
    reward_weight: float = 40.0 # 1 - 200
    no_delta_list: str = None # Will be rewrote later bcz we cannot store list here
    hidden_layers: int = 3
    num_neurons: int = 300 # 300
    train_epochs: int = 12 # 25
    validation_ratio: float = 0.0 # 0.2
    patience: int = 12 # 5
    train_batchsize: int = 32
    dm_lr: float = 0.00028
    dm_weight_decay: float = 0.00010
    freq_train_model: int = 96

    # CEM
    sample_from_normal: bool = True  # True or False
    num_particles: int = 20  # 1 20
    num_iters: int = 5
    planning_horizon: int = 5
    population_size: int = 800 # 400
    elite_ratio: float = 0.16 # 0.16
    alpha: float = 0.12
    truncated_normal: bool = True  # true or false

 


class NormalizeObservation(gym.core.Wrapper):
    def __init__(self, env: gym.Env, epsilon: float = 1e-8):
        super().__init__(env)
        self.num_envs = getattr(env, "num_envs", 1)
        self.is_vector_env = getattr(env, "is_vector_env", False)
        self.epsilon = epsilon
        self.n_flow_obs = 12

    def step(self, action):
        obs, rews, terminateds, truncateds, infos = self.env.step(action)
        if self.is_vector_env:
            obs = self.normalize(obs)
        else:
            obs = self.normalize(np.array([obs]))[0]
        return obs, rews, terminateds, truncateds, infos

    def reset(self, **kwargs):

        obs, info = self.env.reset(**kwargs)

        if self.is_vector_env:
            return self.normalize(obs), info
        else:
            return self.normalize(np.array([obs]))[0], info

    def normalize(self, obs):
        """Normalizes observations by multiply the first n elements by 100 and the dividing the rest by 1e8."""
        scaled_obs = np.empty_like(obs)
        # Handle both single and batched observations based on dimension
        if obs.ndim == 1:  # Single observation
            # scaled_obs[:self.n_flow_obs] = obs[:self.n_flow_obs] * 100
            scaled_obs[:self.n_flow_obs] = obs[:self.n_flow_obs]* 100
            scaled_obs[self.n_flow_obs:] = obs[self.n_flow_obs:] / 1e8
        else:  # Batch of observations
            # scaled_obs[:, :self.n_flow_obs] = obs[:, :self.n_flow_obs] * 100
            scaled_obs[:, :self.n_flow_obs] = obs[:, :self.n_flow_obs]* 100
            scaled_obs[:, self.n_flow_obs:] = obs[:, self.n_flow_obs:] / 1e8
        return scaled_obs


class WandBRewardRecoder(gym.Wrapper):
    """This wrapper will keep track of cumulative rewards and episode lengths"""

    def __init__(self, env: gym.Env, wandb_context=None, seed=0,planning_horizon=10):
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
        self.planning_horizon = planning_horizon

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

                self.total_reward_list.append([self.episode_count, episode_return / episode_length])
                path = os.path.join(os.getcwd(), 'Results', 'closed_loop_AFC', 'subsurface')
                os.makedirs(path, exist_ok=True)
                np.savetxt(
                    os.path.join(
                        path,
                        f"total_reward_list_Pets_plan_{self.planning_horizon}_seed_{self.seed}.txt",
                    ),
                    np.array(self.total_reward_list),
                )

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


if __name__ == "__main__":
    environment_config = make_result_dir()
    args = tyro.cli(Args)
    args.num_updates = args.num_steps//args.max_episode_steps
    for arg in vars(args):
        logger.info(f"{arg}: {getattr(args, arg)}")
    run_name = f"plan_{args.planning_horizon}_" + time.strftime('%m-%d-%H-%M', time.localtime())

    # weigh and biases
    wandb_recorder = None
    if args.track:
        try:
            import wandb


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
                options=environment_config, idx=idx, wrappers=[gym.wrappers.ClipAction]
            )
        )

    # env setup
    envs = SyncVectorEnv(env_fns=env_fns)

    assert isinstance(
        envs.single_action_space, gym.spaces.Box
    ), "only continuous action space is supported"

    envs = WandBRewardRecoder(envs, wandb_recorder,args.seed,args.planning_horizon)
    envs = NormalizeObservation(envs)


    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    obs_dim = np.prod(envs.single_observation_space.shape)
    num_action = np.prod(envs.single_action_space.shape)
    action_lb = envs.single_action_space.low
    action_ub = envs.single_action_space.high

    # Instance all component
    replay_buffer = Replay_Buffer(args.num_steps, obs_shape, act_shape, args.ensemble_size, args.rb_dtype, rng)
    dynamic_model = Gaussian_NN(args.device, args.ensemble_size, args.num_elites, args.num_neurons,
                                args.hidden_layers, obs_shape, act_shape, args.learned_reward, args.reward_weight)
    reward_fn=None
    term_fn = no_terminate_func
    wrapped_dynamic_model = Wrap_DynamicModel(dynamic_model, reward_fn, term_fn, args.device,
                                              args.ensemble_size, args.num_elites, args.propagation_method,
                                              args.num_particles, args.sample_from_normal,
                                              args.rb_dtype, args.dm_lr, args.dm_weight_decay, args.model_delta_obs,
                                              args.no_delta_list, args.seed,
                                              args.learned_reward, normalize=True)
    model_trainer = Model_Trainer(wrapped_dynamic_model, args.train_batchsize, args.learned_reward)
    optimizer = CEM(args.device, num_action, args.planning_horizon, args.population_size, args.elite_ratio,
                    args.alpha, action_lb, action_ub)
    logger.info(str(dynamic_model))

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()

    total_reward_list = []
    val_score_list, val_score_rew_list = [],[]

    obs = envs.reset()[0]
    envs.action_space.seed(args.seed)
    # Pre-fill the ReplayBuffer
    obs = Rollout_Trajectories_To_Fill_ReplayBuffer(envs, obs, RandomAgent(envs), args.initialize_steps, replay_buffer,args.max_episode_steps)

    for update in range(1, args.num_updates + 1):
        if global_step % args.freq_train_model == 0:
            # model_trainer.Train_dynamic_model(replay_buffer, args.train_epochs)
            val_score, val_score_rew = model_trainer.Train_dynamic_model(replay_buffer,
                                              epoch=args.train_epochs,
                                                val_ratio=args.validation_ratio,
                                                patience=args.patience)
            wrapped_dynamic_model.save()
            val_score_list.append([update, np.mean(val_score)])
            val_score_rew_list.append([update, np.mean(val_score_rew)])
        total_reward = 0.0

        optimizer.reset_mean_and_std()
        for step in range(0, args.max_episode_steps):
            action = Optimize_Action_With_CEM(args.num_iters, optimizer, obs, wrapped_dynamic_model, torch_generator,
                                              planning_horizon= args.planning_horizon)
                                              # planning_horizon= min(args.max_episode_steps-step, args.planning_horizon))

            next_obs, reward, terminated, truncated, info = envs.step(action)
            if global_step % args.max_episode_steps !=0 and global_step % args.max_episode_steps != args.max_episode_steps-1:
                replay_buffer.add(obs, action, next_obs, reward, None, None)
            obs = next_obs
            total_reward = total_reward + reward
            global_step += 1
        episode_reward = total_reward/args.max_episode_steps
        episode_reward = episode_reward[0]
        logger.info(f"Step {global_step+args.initialize_steps}, Reward {episode_reward}")

    envs.close()
