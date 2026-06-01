import torch
import torch.nn.functional as F
from torch import nn as nn
import numpy as np
import copy
import random
import pathlib
import pickle
import itertools
import os
# import imageio


def truncated_normal_(tensor: torch.Tensor, mean: float = 0, std: float = 1) -> torch.Tensor:
    """
    Note: This function is fully copied from mbrl-lib

    Samples from a truncated normal distribution in-place.

    Args:
        tensor (tensor): the tensor in which sampled values will be stored.
        mean (float): the desired mean (default = 0).
        std (float): the desired standard deviation (default = 1).

    Returns:
        (tensor): the tensor with the stored values. Note that this modifies the input tensor
            in place, so this is just a pointer to the same object.
    """
    torch.nn.init.normal_(tensor, mean=mean, std=std)
    while True:
        cond = torch.logical_or(tensor < mean - 2 * std, tensor > mean + 2 * std)
        bound_violations = torch.sum(cond).item()
        if bound_violations == 0:
            break
        tensor[cond] = torch.normal(
            mean, std, size=(bound_violations,), device=tensor.device
        )
    return tensor

def truncated_normal_init(m: nn.Module):
    """
    Note: This function is fully copied from mbrl-lib
    Initializes the weights of the given module using a truncated normal distribution.
    """
    if isinstance(m, nn.Linear):
        input_dim = m.weight.data.shape[0]
        stddev = 1 / (2 * np.sqrt(input_dim))
        truncated_normal_(m.weight.data, std=stddev)
        m.bias.data.fill_(0.0)
    if isinstance(m, EnsembleLinearLayer):
        num_members, input_dim, _ = m.weight.data.shape
        stddev = 1 / (2 * np.sqrt(input_dim))
        for i in range(num_members):
            truncated_normal_(m.weight.data[i], std=stddev)
        m.bias.data.fill_(0.0)

def truncated_linear(
    min_x: float, max_x: float, min_y: float, max_y: float, x: float
) -> float:
    """Truncated linear function.

    Implements the following function:
        f1(x) = min_y + (x - min_x) / (max_x - min_x) * (max_y - min_y)
        f(x) = min(max_y, max(min_y, f1(x)))

    If max_x - min_x < 1e-10, then it behaves as the constant f(x) = max_y
    """
    if max_x - min_x < 1e-10:
        return max_y
    if x <= min_x:
        y: float = min_y
    else:
        dx = (x - min_x) / (max_x - min_x)
        dx = min(dx, 1.0)
        y = dx * (max_y - min_y) + min_y
    return y

def get_shuffle_and_unshuffle_indices(num,device):
    shuf_order  = torch.randperm(num, device=device)
    unshuf_order = torch.zeros_like(shuf_order, device=device )
    unshuf_order[shuf_order] = torch.arange(num, device=device)
    return shuf_order,unshuf_order

def make_dir(*path_parts):
    dir_path = os.path.join(*path_parts)
    try:
        os.mkdir(dir_path)
    except OSError:
        pass
    return dir_path

class VideoRecorder(object):
    # Fully copied from mbrl-lib
    def __init__(self, root_dir, height=256, width=256, camera_id=0, fps=30):
        self.save_dir = make_dir(root_dir, "video") if root_dir else None
        self.height = height
        self.width = width
        self.camera_id = camera_id
        self.fps = fps
        self.frames = []

    def init(self, enabled=True):
        self.frames = []
        self.enabled = self.save_dir is not None and enabled

    def record(self, env):
        if self.enabled:
            frame = env.render(
                mode="rgb_array",
                height=self.height,
                width=self.width,
                camera_id=self.camera_id,
            )
            self.frames.append(frame)

    def save(self, file_name):
        pass
        # if self.enabled:
        #     path = os.path.join(self.save_dir, file_name)
        #     imageio.mimsave(path, self.frames, fps=self.fps)

class EnsembleLinearLayer(nn.Module):
    """
    Note: This function is fully copied from mbrl-lib

    Efficient linear layer for ensemble models.
    """

    def __init__(
        self, num_members: int, in_size: int, out_size: int, bias: bool = True
    ):
        super().__init__()
        self.num_members = num_members
        self.in_size = in_size
        self.out_size = out_size
        self.weight = nn.Parameter(
            torch.rand(self.num_members, self.in_size, self.out_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.rand(self.num_members, 1, self.out_size))
            self.use_bias = True
        else:
            self.use_bias = False

        self.elite_models = None
        self.use_only_elite = False

    def forward(self, x):
        if self.use_only_elite:
            xw = x.matmul(self.weight[self.elite_models, ...])
            if self.use_bias:
                return xw + self.bias[self.elite_models, ...]
            else:
                return xw
        else:
            xw = x.matmul(self.weight)
            # x.shape=[num_members,batchsize,input_dim]
            if self.use_bias:
                return xw + self.bias
            else:
                return xw

    def extra_repr(self) -> str:
        return (
            f"num_members={self.num_members}, in_size={self.in_size}, "
            f"out_size={self.out_size}, bias={self.use_bias}"
        )

    def set_elite(self, elite_models):
        self.elite_models = list(elite_models)

    def toggle_use_only_elite(self):
        self.use_only_elite = not self.use_only_elite

class RandomAgent(object):
    def __init__(self,env):
        self.env = env

    def act(self,*_args, **_kwargs):
        return self.env.action_space.sample()

class Normalizer:
    def __init__(self, device, dtype, state_preprocess_func=None):
        self.mean = None
        self.std = None
        self.device = device
        self.state_preprocess_func = state_preprocess_func
        self.eps = 1e-12 if dtype == "double" else 1e-5

    def update(self, obs, act, next_obs, rews):
        obs = torch.from_numpy(obs).to(self.device)
        act = torch.from_numpy(act).to(self.device)
        rews = torch.from_numpy(rews).to(self.device)
        if self.state_preprocess_func is not None:
            obs = self.state_preprocess_func(obs)
        all_net_input = torch.concatenate((obs, act), axis=obs.ndim  - 1) # cat in the last axis

        self.mean_tensor = torch.mean(all_net_input, dim=0)
        self.std_tensor = torch.std(all_net_input, dim=0)
        self.std_tensor[self.std_tensor < self.eps] = 1.0

        self.mean_rews = torch.mean(rews, dim=0)
        self.std_rews = torch.std(rews, dim=0)

        return self.mean_tensor, self.std_tensor

    def normalize_and_cat_input_tensor(self, obs, act):
        if self.state_preprocess_func is not None:
            obs = self.state_preprocess_func(obs)
        all_net_input = torch.concatenate((obs, act), axis=obs.ndim-1)
        normalized_input = (all_net_input-self.mean_tensor)/self.std_tensor
        return normalized_input.float()

    def normalize_reward(self, reward):
        reward = (reward-self.mean_rews)/self.std_rews
        return reward.float()

    def load(self, results_dir):
        """Loads saved statistics from the given path."""
        with open(pathlib.Path(results_dir) / 'normalizer_state.pkl', "rb") as f:
            stats = pickle.load(f)
            self.mean_tensor = torch.from_numpy(stats["mean"]).to(self.device)
            self.std_tensor = torch.from_numpy(stats["std"]).to(self.device)

    def save(self, save_dir):
        """Saves stored statistics to the given path."""
        save_dir = pathlib.Path(save_dir)
        with open(save_dir / 'normalizer_state.pkl', "wb") as f:
            pickle.dump(
                {"mean": self.mean_tensor.cpu().numpy(), "std": self.std_tensor.cpu().numpy()}, f
            )


# def Rollout_Trajectories_To_Fill_ReplayBuffer(env, obs, agent, steps, replay_buffer):
#     step = 0
#     while step < steps:
#         obs, _ = env.reset()
#         terminated = False
#         truncated = False
#         while not terminated and not truncated:
#             action = agent.act()
#             next_obs, reward, terminated, truncated, info = env.step(action)
#             replay_buffer.add(obs, action, next_obs, reward, terminated, truncated)
#             obs = next_obs
#             step += 1
#     return next_obs


class Model_Trainer:
    def __init__(self,wrapped_dynamic_model,train_batchsize,learned_reward):
        self.wrapped_dynamic_model = wrapped_dynamic_model
        self.train_batchsize = train_batchsize
        self.learned_reward = learned_reward

    def Train_dynamic_model(self, replay_buffer, epoch=None, val_ratio=0, patience=None, debugging=False):
        # Update the normalizer before training
        self.wrapped_dynamic_model.update_input_normalizer(*replay_buffer.get_all_transition())

        if val_ratio==0:
            train_iter = replay_buffer.get_trainset_iterator(self.train_batchsize)
            test_iter = train_iter
        else:
            # train_iter,test_iter = replay_buffer.get_train_and_test_iterator(self.train_batchsize, val_ratio)
            train_iter,test_iter = replay_buffer.get_train_and_test_iterator(self.train_batchsize, val_ratio)

        epoch_iter = range(epoch) if epoch else itertools.count()
        epochs_since_update = 0
        best_val_score,_ = self.Evaluate_dynamic_model(test_iter)
        best_weights = None

        val_score_list = []
        val_score_rew_list = []

        for i in epoch_iter:
            loss_ls=[]
            num_iter=0
            for batch_obs, batch_act, batch_next_obs, batch_reward in train_iter:
                loss = self.wrapped_dynamic_model.train_dynamic_model(batch_obs, batch_act, batch_next_obs,batch_reward)
                loss_ls.append(loss)
                num_iter += 1
            avg_train_loss = np.mean(loss_ls).mean()
            # Test the model with the test_iter dataset
            val_score,val_score_rew = self.Evaluate_dynamic_model(test_iter)
            new_best_weights = self.Maybe_get_best_weights(best_val_score, val_score)
            # If val_score is better than best_val_score, new_best_weights is not none, so the new weights will be stored
            if new_best_weights:
                best_weights = new_best_weights
                best_val_score = torch.minimum(best_val_score, val_score)
                epochs_since_update = 0
            else:
                epochs_since_update+=1
            print('Log: E:{} | Dynamic Model MSELoss:{:.6f} | MSEScore:{:.6f} | MSEScore_REW:{:.6f} | Best MSEScore:{:.6f}'.format(
                i,avg_train_loss,val_score.mean().item(),val_score_rew.item(),best_val_score.mean().item()))
            val_score_list.append(val_score.mean().item())
            val_score_rew_list.append(val_score_rew.item())

            if patience and epochs_since_update >= patience:
                break

            if debugging:
                print('Loss_list:',loss_ls)
                print('val_score:',val_score)
        self.Set_best_weights_and_elite(best_weights, best_val_score)
        return val_score_list, val_score_rew_list

    def Evaluate_dynamic_model(self,test_iter):
        # test_iter.toggle_bootstrap()
        # test_loss_ls = []
        # for batch_obs, batch_act, batch_next_obs, batch_reward in test_iter:
        #     test_mse = self.wrapped_dynamic_model.eval_score(batch_obs, batch_act, batch_next_obs,batch_reward)
        #     # Shape of test_mse: [ensemble_size, batch_size,next_obs_dim]
        #     test_loss_ls.append(test_mse)
        # eval_score = torch.cat(test_loss_ls, dim=1)
        # if self.learned_reward:
        #     eval_score_rew = eval_score[..., -1].mean()
        #     eval_score = eval_score[..., :-1]
        # else:
        #     eval_score_rew = torch.zeros(1)
        # mean_axis = 1 if eval_score.ndim == 2 else (1, 2)
        # eval_score = eval_score.mean(dim=mean_axis)
        # test_iter.toggle_bootstrap()
        # return eval_score,eval_score_rew

        test_iter.toggle_bootstrap()
        test_loss_ls = []
        for batch_obs, batch_act, batch_next_obs, batch_reward in test_iter:
            test_mse = self.wrapped_dynamic_model.eval_score(batch_obs, batch_act, batch_next_obs, batch_reward)
            # Shape of test_mse: [ensemble_size, batch_size,next_obs_dim]
            test_loss_ls.append(test_mse)
        eval_score = torch.cat(test_loss_ls, dim=1)

        if self.learned_reward:
            eval_score_rew = eval_score[..., -1].mean()
        else:
            eval_score_rew = torch.zeros(1)

        mean_axis = 1 if eval_score.ndim == 2 else (1, 2)
        eval_score = eval_score.mean(dim=mean_axis)
        test_iter.toggle_bootstrap()
        return eval_score, eval_score_rew

    def Maybe_get_best_weights(self,best_val_score,val_score,threshold=0.01):
        """
        Copied from mbrl-lib
        """
        improvement = (best_val_score - val_score) / abs(best_val_score)
        improved = (improvement > threshold).any().item() # if anyone of the bootstrap model improved, then get it
        return copy.deepcopy(self.wrapped_dynamic_model.dynamic_model.state_dict()) if improved else None

    def Set_best_weights_and_elite(self, best_weights, best_val_score):
        """
        Copied from mbrl-lib
        """
        if best_weights is not None:
            self.wrapped_dynamic_model.dynamic_model.load_state_dict(best_weights)
        # Todo: set elite model in the wrapped_dynamic_model
        if len(best_val_score) > 1 and hasattr(self.wrapped_dynamic_model.dynamic_model, "num_elites"):
            sorted_indices = np.argsort(best_val_score.tolist())
            elite_models = sorted_indices[: self.wrapped_dynamic_model.dynamic_model.num_elites]
            self.wrapped_dynamic_model.dynamic_model.set_elite(elite_models)


class TransitionIterator:
    """
    Copied from MBRL-Lib and modified
    """
    """
    An iterator for batches of transitions.

    The iterator can be used doing:

    .. code-block:: python

       for batch in batch_iterator:
           do_something_with_batch()

    Rather than be constructed directly, the preferred way to use objects of this class
    is for the user to obtain them from :class:`ReplayBuffer`.

    Args:
        transitions (:class:`TransitionBatch`): the transition data used to built
            the iterator.
        batch_size (int): the batch size to use when iterating over the stored data.
        shuffle_each_epoch (bool): if ``True`` the iteration order is shuffled everytime a
            loop over the data is completed. Defaults to ``False``.
        rng (np.random.Generator, optional): a random number generator when sampling
            batches. If None (default value), a new default generator will be used.
    """

    def __init__(self, obs, act, next_obs, reward, batch_size, shuffle_each_epoch, rng=None, ):
        self.obs = obs
        self.act = act
        self.next_obs = next_obs
        self.reward = reward
        self.num_stored = obs.shape[0]
        self._order: np.ndarray = np.arange(self.num_stored)
        self.batch_size = batch_size
        self._current_batch = 0
        self._shuffle_each_epoch = shuffle_each_epoch
        self._rng = rng if rng is not None else np.random.default_rng()

    def _get_indices_next_batch(self):
        start_idx = self._current_batch * self.batch_size
        if start_idx >= self.num_stored:
            raise StopIteration
        end_idx = min((self._current_batch + 1) * self.batch_size, self.num_stored)
        order_indices = range(start_idx, end_idx)
        indices = self._order[order_indices]
        self._current_batch += 1
        return indices

    def __iter__(self):
        self._current_batch = 0
        if self._shuffle_each_epoch:
            self._order = self._rng.permutation(self.num_stored)
        return self

    def __next__(self):
        return self[self._get_indices_next_batch()]

    def ensemble_size(self):
        return 0

    def __len__(self):
        return (self.num_stored - 1) // self.batch_size + 1

    def __getitem__(self, item):
        # item = [item]
        batch_size = item.shape[0]

        obs = np.expand_dims(self.obs[item], axis=0)
        next_obs = np.expand_dims(self.next_obs[item], axis=0)
        act = np.expand_dims(self.act[item], axis=0)
        reward = np.expand_dims(self.reward[item], axis=0)

        return (np.concatenate(obs, axis=0), np.concatenate(act, axis=0),
                np.concatenate(next_obs, axis=0), np.concatenate(reward, axis=0))


class BootstrapIterator(TransitionIterator):
    """
    Copied from MBRL-Lib and modified
    """
    """A transition iterator that can be used to train ensemble of bootstrapped models.

    When iterating, this iterator samples from a different set of indices for each model in the
    ensemble, essentially assigning a different dataset to each model. Each batch is of
    shape (ensemble_size x batch_size x obs_size) -- likewise for
    actions, rewards, terminateds, truncateds.

    Args:
        transitions (:class:`TransitionBatch`): the transition data used to built
            the iterator.
        batch_size (int): the batch size to use when iterating over the stored data.
        ensemble_size (int): the number of models in the ensemble.
        shuffle_each_epoch (bool): if ``True`` the iteration order is shuffled everytime a
            loop over the data is completed. Defaults to ``False``.
        permute_indices (boot): if ``True`` the bootstrap datasets are just
            permutations of the original data. If ``False`` they are sampled with
            replacement. Defaults to ``True``.
        rng (np.random.Generator, optional): a random number generator when sampling
            batches. If None (default value), a new default generator will be used.

    Note:
        If you want to make other custom types of iterators compatible with ensembles
        of bootstrapped models, the easiest way is to subclass :class:`BootstrapIterator`
        and overwrite ``__getitem()__`` method. The sampling methods of this class
        will then batch the result of of ``self[item]`` along a model dimension, where each
        batch is sampled independently.
    """

    def __init__(self, obs, act, next_obs, reward, batch_size, ensemble_size, shuffle_each_epoch=True,
                 permute_indices=False, rng=None):
        super().__init__(
            obs, act, next_obs, reward, batch_size, shuffle_each_epoch=shuffle_each_epoch, rng=rng
        )
        self._ensemble_size = ensemble_size
        self._permute_indices = permute_indices
        self._bootstrap_iter = ensemble_size > 1
        if self._bootstrap_iter:
            self.member_indices = self._sample_member_indices()

    def _sample_member_indices(self):
        member_indices = np.empty((self.ensemble_size, self.num_stored), dtype=int)
        if self._permute_indices:
            for i in range(self.ensemble_size):
                member_indices[i] = self._rng.permutation(self.num_stored)
        else:
            member_indices = self._rng.choice(
                self.num_stored,
                size=(self.ensemble_size, self.num_stored),
                replace=True,
            )
        return member_indices

    def __iter__(self):
        super().__iter__()
        return self

    def __next__(self):
        if not self._bootstrap_iter:
            return super().__next__()
        indices = self._get_indices_next_batch()
        obs_batches = []
        act_batches = []
        next_obs_batches = []
        reward_batches = []
        for member_idx in self.member_indices:
            content_indices = member_idx[indices]
            obs, act, next_obs, reward = self[content_indices]
            obs_batches.append(obs)
            act_batches.append(act)
            next_obs_batches.append(next_obs)
            reward_batches.append(reward)
        return (np.concatenate(obs_batches, axis=0), np.concatenate(act_batches, axis=0),
                np.concatenate(next_obs_batches, axis=0), np.concatenate(reward_batches, axis=0))

    def toggle_bootstrap(self):
        """Toggles whether the iterator returns a batch per model or a single batch."""
        if self.ensemble_size > 1:
            self._bootstrap_iter = not self._bootstrap_iter

    @property
    def ensemble_size(self):
        return self._ensemble_size

def tensor_to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()  # Convert to numpy array
    return x  # Already a numpy array

class Replay_Buffer:
    """
    Store all transitions
    Sample transitions randomly and return it in the shape [bootstrap_index, state, action, next_state ]

    """
    def __init__(self, capacity, state_dim, action_dim, ensemble_size, dtype, train_horizon=3, rng=None):
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.ensemble_size = ensemble_size
        self.train_horizon = train_horizon

        self.dtype = np.double if dtype == "double" else np.float32
        self.reset_buffer()

        if rng is None:
            self._rng = np.random.default_rng()
        else:
            self._rng = rng

    def __len__(self):
        return self.count_transition

    def reset_buffer(self):
        self.obs = np.empty((self.capacity, *self.state_dim), dtype=self.dtype)
        self.next_obs = np.empty((self.capacity, *self.state_dim), dtype=self.dtype)
        self.action = np.empty((self.capacity, *self.action_dim), dtype=self.dtype)
        self.reward = np.empty((self.capacity, 1),dtype=self.dtype)
        self.terminated = np.empty((self.capacity, 1), dtype=bool)

        # current_index
        self.cur_idx = 0
        self.return_idx = 0
        self.count_transition = 0

    def get_all_transition(self, shuffle=False):
        permutation = list(range(self.count_transition))
        if shuffle:
            permutation = self._rng.permutation(self.count_transition)
        return (self.obs[permutation], self.action[permutation],
                self.next_obs[permutation], self.reward[permutation])

    def get_batch_traj(self, shuffle=False):
        # Todo: put everything here to add_episode
        indices_list = np.arange(min(self.count_transition, self.capacity))
        indices = np.where(self.terminated[:self.count_transition] == 1)[0]
        indices = (indices[:, np.newaxis] - np.arange(self.train_horizon)).flatten()
        filtered_indices = np.array([val for val in indices_list if val not in indices])
        row_indices = filtered_indices[:, np.newaxis] + np.arange(self.train_horizon)

        obs = self.obs[filtered_indices]
        next_obs = np.take(self.obs, row_indices+1, axis=0)
        action = np.take(self.action, row_indices, axis=0)
        reward = np.take(self.reward, row_indices, axis=0)

        permutation = list(range(obs.shape[0]))
        if shuffle:
            permutation = self._rng.permutation(obs.shape[0])
        return (obs[permutation], action[permutation],
                next_obs[permutation], reward[permutation])

    def get_trainset_iterator(self, batch_size):
        return BootstrapIterator(*self.get_batch_traj(shuffle=True), batch_size, self.ensemble_size, rng=self._rng)

    def get_train_and_test_iterator(self, batch_size, val_ratio):
        obs, act, next_obs, rew = self.get_batch_traj(shuffle=True)

        total_samples = min(self.count_transition, self.capacity)
        train_size = int(total_samples * (1-val_ratio))

        # Create training and test sets using slices
        train_slice = slice(0, train_size)
        test_slice = slice(train_size, total_samples)

        # Initialize train and test iterators
        train_iterator = BootstrapIterator(
            obs[train_slice], act[train_slice], next_obs[train_slice], rew[train_slice],
            batch_size, self.ensemble_size, rng=self._rng
        )

        test_iterator = BootstrapIterator(
            obs[test_slice], act[test_slice], next_obs[test_slice], rew[test_slice],
            batch_size, 1, shuffle_each_epoch=False, rng=self._rng
        )
        # test_iterator = TransitionIterator(
        #     obs[test_slice], act[test_slice], next_obs[test_slice], rew[test_slice],
        #     batch_size,  shuffle_each_epoch=False, rng=self._rng
        # )


        return train_iterator, test_iterator

    def add(self, obs, action, next_obs, reward, terminated):
        # Convert inputs if needed
        obs = tensor_to_numpy(obs)
        action = tensor_to_numpy(action)
        next_obs = tensor_to_numpy(next_obs)
        reward = tensor_to_numpy(reward)
        terminated = tensor_to_numpy(terminated)

        self.obs[self.cur_idx] = obs
        self.next_obs[self.cur_idx] = next_obs
        self.action[self.cur_idx] = action
        self.reward[self.cur_idx] = reward
        self.terminated[self.cur_idx] = terminated

        self.count_transition += 1
        self.cur_idx += 1
        if self.cur_idx >= self.capacity:
            self.cur_idx = 0
        return True

    def ensure_shape(self, arr, target_shape):
        # Ensure the array has the correct shape
        if len(arr.shape) == 1 and len(target_shape) == 2:
            return arr.reshape(-1, target_shape[1])
        return arr

    def add_episode(self, obs, action, reward, terminated):
        obs = obs.swapaxes(0,1).reshape(-1,*self.state_dim)
        action = action.swapaxes(0,1).reshape(-1,*self.action_dim)
        reward = reward.swapaxes(0,1).flatten(order='C')
        terminated = terminated.swapaxes(0,1).flatten(order='C')

        assert obs.ndim == 2
        batch_size = len(obs)

        reward = self.ensure_shape(reward, self.reward.shape)
        terminated = self.ensure_shape(terminated, self.terminated.shape)

        # Handle circular buffer logic
        if self.cur_idx + batch_size <= self.capacity:
            # No overlap, simple slice assignment
            self.obs[self.cur_idx:self.cur_idx + batch_size] = obs
            self.action[self.cur_idx:self.cur_idx + batch_size] = action
            self.reward[self.cur_idx:self.cur_idx + batch_size] = reward
            self.terminated[self.cur_idx:self.cur_idx + batch_size] = terminated
        else:
            # Buffer wraps around, split the insertion
            first_part_size = self.capacity - self.cur_idx
            second_part_size = batch_size - first_part_size

            # Fill the buffer up to its capacity
            self.obs[self.cur_idx:] = obs[:first_part_size]
            self.action[self.cur_idx:] = action[:first_part_size]
            self.reward[self.cur_idx:] = reward[:first_part_size]
            self.terminated[self.cur_idx:] = terminated[:first_part_size]

            # Fill the remainder from the start
            self.obs[:second_part_size] = obs[first_part_size:]
            self.action[:second_part_size] = action[first_part_size:]
            self.reward[:second_part_size] = reward[first_part_size:]
            self.terminated[:second_part_size] = terminated[first_part_size:]

        # Update the current index and transition count
        self.cur_idx = (self.cur_idx + batch_size) % self.capacity
        self.count_transition = min(self.count_transition + batch_size, self.capacity)
        return True

    def add_batch(self, obs, action, next_obs, reward, terminated):
        # Convert inputs if needed
        obs = tensor_to_numpy(obs)
        action = tensor_to_numpy(action)
        next_obs = tensor_to_numpy(next_obs)
        reward = tensor_to_numpy(reward)
        terminated = tensor_to_numpy(terminated)

        # Ensure batch size is consistent across all inputs
        assert obs.ndim == 2
        batch_size = len(obs)

        reward = self.ensure_shape(reward, self.reward.shape)
        terminated = self.ensure_shape(terminated, self.terminated.shape)

        # Handle circular buffer logic
        if self.cur_idx + batch_size <= self.capacity:
            # No overlap, simple slice assignment
            self.obs[self.cur_idx:self.cur_idx + batch_size] = obs
            self.next_obs[self.cur_idx:self.cur_idx + batch_size] = next_obs
            self.action[self.cur_idx:self.cur_idx + batch_size] = action
            self.reward[self.cur_idx:self.cur_idx + batch_size] = reward
            self.terminated[self.cur_idx:self.cur_idx + batch_size] = terminated
        else:
            # Buffer wraps around, split the insertion
            first_part_size = self.capacity - self.cur_idx
            second_part_size = batch_size - first_part_size

            # Fill the buffer up to its capacity
            self.obs[self.cur_idx:] = obs[:first_part_size]
            self.next_obs[self.cur_idx:] = next_obs[:first_part_size]
            self.action[self.cur_idx:] = action[:first_part_size]
            self.reward[self.cur_idx:] = reward[:first_part_size]
            self.terminated[self.cur_idx:] = terminated[:first_part_size]

            # Fill the remainder from the start
            self.obs[:second_part_size] = obs[first_part_size:]
            self.next_obs[:second_part_size] = next_obs[first_part_size:]
            self.action[:second_part_size] = action[first_part_size:]
            self.reward[:second_part_size] = reward[first_part_size:]
            self.terminated[:second_part_size] = terminated[first_part_size:]

        # Update the current index and transition count
        self.cur_idx = (self.cur_idx + batch_size) % self.capacity
        self.count_transition = min(self.count_transition + batch_size, self.capacity)

        return True

    # Only used for debugging
    def sample(self, batch_size, replace=False):
        # Be careful to the replace=True
        # index_list = np.random.choice(min(self.count_transition, self.capacity), batch_size, replace=replace)
        # index_list = np.random.randint(0, min(self.count_transition, self.capacity), size=batch_size)
        index_list = self._rng.choice(min(self.count_transition, self.capacity), size=batch_size)

        batch_obs = self.obs[index_list]
        batch_act = self.action[index_list]
        batch_next_obs = self.next_obs[index_list]
        batch_reward = self.reward[index_list]
        batch_terminated = self.terminated[index_list]
        return batch_obs, batch_act, batch_next_obs, batch_reward, batch_terminated

    # Only used for debugging
    def sample_for_emsembles(self, num_model, batch_size):
        obs_list = []
        next_obs_list = []
        actions_list = []
        for i in range(num_model):
            batch_obs, batch_act, batch_next_obs = self.sample(batch_size)
            obs_list.append(batch_obs)
            actions_list.append(batch_act)
            next_obs_list.append(batch_next_obs)
        return np.stack(obs_list, axis=0), np.stack(actions_list, axis=0), np.stack(next_obs_list, axis=0)

    def sample_sequential(self, batch_size, replace=False):
        # Determine the end index
        end_idx = self.return_idx + batch_size

        # Handle case where the end index exceeds the count of transitions
        if end_idx > self.count_transition:
            end_idx = self.count_transition

        # Slice the transitions sequentially
        batch_obs = self.obs[self.return_idx:end_idx]
        batch_act = self.action[self.return_idx:end_idx]
        batch_next_obs = self.next_obs[self.return_idx:end_idx]
        batch_reward = self.reward[self.return_idx:end_idx]
        batch_terminated = self.terminated[self.return_idx:end_idx]

        # Update the return index
        self.return_idx = end_idx

        # Reset return index if we reach the end
        if self.return_idx >= self.count_transition:
            self.return_idx = 0

        return batch_obs, batch_act, batch_next_obs, batch_reward, batch_terminated

    def save(self):
        np.savez(
            "replay_buffer.npz",
            obs=self.obs[: self.count_transition],
            next_obs=self.next_obs[: self.count_transition],
            action=self.action[: self.count_transition],
            reward=self.reward[: self.count_transition]
        )

    def load(self, filename="replay_buffer.npz"):
        data = np.load(filename)

        # Extract data from the saved file
        loaded_obs = data["obs"]
        loaded_next_obs = data["next_obs"]
        loaded_action = data["action"]
        loaded_reward = data["reward"]

        # Determine how much data we have to load and ensure it fits within the buffer's capacity
        num_loaded_transitions = loaded_obs.shape[0]
        self.count_transition = min(num_loaded_transitions, self.capacity)

        # Copy data into the buffer, truncating if necessary
        self.obs[: self.count_transition] = loaded_obs[: self.count_transition]
        self.next_obs[: self.count_transition] = loaded_next_obs[: self.count_transition]
        self.action[: self.count_transition] = loaded_action[: self.count_transition]
        self.reward[: self.count_transition] = loaded_reward[: self.count_transition]

        # Set the current index to the next available position (for future additions)
        self.cur_idx = self.count_transition


class CEM:
    def __init__(self, device, num_action, planning_horizon, population_size, elite_ratio, cem_alpha, action_lb, action_ub, truncated_normal=True):
        self.device = torch.device(device)
        self.num_action = num_action
        self.planning_horizon = planning_horizon
        self.population_size = population_size
        self.truncated_normal = truncated_normal
        self.elite_ratio = elite_ratio
        self.elite_number = np.ceil(self.population_size * self.elite_ratio).astype(np.int32)

        # The range of all dim of action space is [-1,1]
        self.action_lb = torch.tensor(action_lb, device=self.device, dtype=torch.float32)
        self.action_ub = torch.tensor(action_ub, device=self.device, dtype=torch.float32)
        self.reset_mean_and_std()
        # alpha: update_ratio
        self.alpha = cem_alpha

        self.population = torch.zeros((self.population_size, self.planning_horizon, self.num_action)).to(self.device)

    def reset_mean_and_std(self):
        self.mean_act = (self.action_lb + self.action_ub) / 2
        self.std_act = torch.ones_like(self.mean_act)
        if self.truncated_normal:
            # Note: set the initial standard variance as shown below, such that 95.4% of
            # the sampled action are located within the action space
            # !!! Important: std_act here is actually the variance of act
            self.std_act = (self.action_ub - self.action_lb)**2 / 16

        self.mean_act_seq = torch.tile(self.mean_act, (self.planning_horizon, 1)) # dim [30,6]
        self.std_act_seq = torch.tile(self.std_act, (self.planning_horizon, 1))

    def keep_last_act_seq(self):
        self.mean_act_seq = self.mean_act_seq.roll(-1, 0)
        self.mean_act_seq[-1:] = self.mean_act

        self.std_act_seq = torch.tile(self.std_act, (self.planning_horizon, 1))
        # self.std_act_seq[-1:] = self.std_act

    def sample_population(self):
        # Function borrowed from MBRL-Lib
        if self.truncated_normal:
            lb_dist = self.mean_act_seq - self.action_lb
            ub_dist = self.action_ub - self.mean_act_seq
            mv = torch.min(torch.square(lb_dist/2), torch.square(ub_dist/2))
            # !!! Important: std_act_seq here is actually the variance of act
            constrained_std = torch.min(mv, self.std_act_seq)

            population = self.population
            population = truncated_normal_(population)
            return population * torch.sqrt(constrained_std) + self.mean_act_seq

        pop = self.mean_act_seq + self.std_act_seq * torch.randn_like(self.population)
        pop = torch.where(pop > self.action_lb, pop, self.action_lb)
        population = torch.where(pop < self.action_ub, pop, self.action_ub)
        return population

    def update_population(self, population, values):
        values[values.isnan()] = -1e-10
        best_values, elite_idx = values.topk(self.elite_number)
        elite = population[elite_idx]

        # Update the mean and std of population here
        new_mean_seq = torch.mean(elite, dim=0)
        new_std_seq = torch.std(elite, dim=0)

        self.mean_act_seq = self.alpha * self.mean_act_seq + (1 - self.alpha) * new_mean_seq
        # To produce the same result as mbrl-lib
        if self.truncated_normal:
            # !!! Important: std_act_seq here is actually the variance of act
            new_std_seq = torch.var(elite, dim=0)
            self.std_act_seq = self.alpha * self.std_act_seq + (1 - self.alpha) * new_std_seq
        else:
            self.std_act_seq = self.alpha * self.std_act_seq + (1 - self.alpha) * new_std_seq

        return self.mean_act_seq[0], torch.mean(best_values).item()

def Optimize_Action_With_CEM(num_iters, cem_optimizer, obs, wrapped_dynamic_model,torch_generator=None,
                             planning_horizon=100, print_log=False):
    optim_act = None
    for epoch in range(num_iters):
        population = cem_optimizer.sample_population() # shape of population: [population_size, horizon, action_dim]
        values = wrapped_dynamic_model.Evaluate_population(population, obs, torch_generator, planning_horizon)
        optim_act, ave_elite_value = cem_optimizer.update_population(population, values)
        if print_log:
            print('CEM Iter:',epoch,'Ave_elite_value:', ave_elite_value)
    cem_optimizer.keep_last_act_seq()
    action = optim_act.cpu().numpy()
    return action

