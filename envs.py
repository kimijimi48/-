import os
import platform
import numpy as np
import torch
from gym_min import Box

from wrapper.benchmarks import *
from wrapper.monitor import *
from wrapper.vec_env import VecEnvWrapper
from wrapper.shmem_vec_env import ShmemVecEnv
from wrapper.dummy_vec_env import DummyVecEnv


def _make_packing_env(args):
    """gym.make 대체 — 우리 챌린지 env(연속)를 직접 생성. (gym 의존성 제거)"""
    from pct_envs.PctContinuous0.bin3D import PackingContinuous
    return PackingContinuous(
        setting=args.setting,
        container_size=args.container_size,
        item_set=args.item_size_set,
        data_name=args.dataset_path,
        load_test_data=args.load_dataset,
        internal_node_holder=args.internal_node_holder,
        leaf_node_holder=args.leaf_node_holder,
        shuffle=args.shuffle,
        sample_from_distribution=args.sample_from_distribution,
        sample_left_bound=args.sample_left_bound,
        sample_right_bound=args.sample_right_bound,
    )


def make_env(env_id, seed, rank, log_dir, allow_early_resets, args):
    def _thunk():
        env = _make_packing_env(args)

        env.seed(seed + rank)

        if log_dir is not None:
            env = Monitor(
                env,
                os.path.join(log_dir, str(rank)),
                allow_early_resets=allow_early_resets)

        return env
    return _thunk

def make_vec_envs(args,
                  log_dir,
                  allow_early_resets):

    env_name = args.id
    seed = args.seed
    num_processes = args.num_processes
    device = args.device

    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)   # Monitor 로그 디렉터리 보장(없으면 워커 크래시)

    envs = [
        make_env(env_name, seed, i, log_dir, allow_early_resets, args)
        for i in range(num_processes)
    ]

    if len(envs) >= 1:
        """
            If you don't specify observation_space, we'll have to create a dummy
            environment to get it.
        """
        env = _make_packing_env(args)

        spaces = [env.observation_space, env.action_space]
        ctx = 'spawn' if platform.system() == 'Windows' else 'fork'
        envs = ShmemVecEnv(envs, spaces, context=ctx)

    else:
        envs = DummyVecEnv(envs)

    envs = VecPyTorch(envs, device)


    return envs

class VecPyTorch(VecEnvWrapper):
    def __init__(self, venv, device):
        """Return only every `skip`-th frame"""
        super(VecPyTorch, self).__init__(venv)
        self.device = device
        # TODO: Fix data types

    def reset(self):
        obs = self.venv.reset()
        obs = torch.from_numpy(np.array(obs)).float().to(self.device)
        return obs

    def step_async(self, actions):
        if isinstance(actions, torch.LongTensor):
            # Squeeze the dimension for discrete actions
            actions = actions.squeeze(1)

        self.venv.step_async(actions)

    def step_wait(self):
        obs, reward, done, info = self.venv.step_wait()
        obs = torch.from_numpy(np.array(obs)).float().to(self.device)
        reward = torch.from_numpy(reward).unsqueeze(dim=1).float()
        return obs, reward, done, info
