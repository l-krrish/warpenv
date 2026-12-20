"""Gymnasium's NumPy-vectorized CartPole behind warpenv's batched-env API.

This is the CPU-env baseline: the policy runs on the GPU, so every step pays a
device->host copy of actions and a host->device copy of obs/rewards/dones.

Gymnasium's CartPoleVectorEnv auto-resets on the *next* step. warpenv resets in the
*same* step and returns `final_obs`, which PPO needs to bootstrap time-limit truncation.
We reset finished envs right after stepping, using the env's own RNG and reset range,
so both backends present identical semantics to the trainer.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch


class GymNumpyCartPole:
    obs_shape = (4,)
    num_actions = 2

    def __init__(self, num_envs: int, device="cuda", seed: int = 0, max_steps: int = 500):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.seed = seed
        self.env = gym.make_vec("CartPole-v1", num_envs=num_envs,
                                vectorization_mode="vector_entry_point",
                                max_episode_steps=max_steps)
        self.inner = self.env.unwrapped
        pin = self.device.type == "cuda"
        # Pinned staging buffers make the host->device copies async-capable.
        self._obs = torch.empty((num_envs, 4), dtype=torch.float32, pin_memory=pin)
        self._final = torch.empty((num_envs, 4), dtype=torch.float32, pin_memory=pin)
        self._rew = torch.empty(num_envs, dtype=torch.float32, pin_memory=pin)
        self._term = torch.empty(num_envs, dtype=torch.bool, pin_memory=pin)
        self._trunc = torch.empty(num_envs, dtype=torch.bool, pin_memory=pin)

    def reset(self) -> torch.Tensor:
        obs, _ = self.env.reset(seed=self.seed)
        return torch.from_numpy(obs).to(self.device)

    def step(self, actions: torch.Tensor):
        a = actions.detach().to("cpu", dtype=torch.int64).numpy()  # forces a sync: the baseline's cost
        obs, rew, term, trunc, _ = self.env.step(a)
        done = term | trunc
        final = obs.copy()
        if done.any():
            u = self.inner
            n = int(done.sum())
            u.state[:, done] = u.np_random.uniform(low=u.low, high=u.high, size=(4, n))
            u.steps[done] = 0
            obs[done] = u.state[:, done].T.astype(np.float32)
        u = self.inner
        u.prev_done[:] = False  # we already reset; stop the env resetting again next step

        self._obs.numpy()[:] = obs
        self._final.numpy()[:] = final
        self._rew.numpy()[:] = rew
        self._term.numpy()[:] = term
        self._trunc.numpy()[:] = trunc
        nb = self.device.type == "cuda"
        return (self._obs.to(self.device, non_blocking=nb),
                self._rew.to(self.device, non_blocking=nb),
                self._term.to(self.device, non_blocking=nb),
                self._trunc.to(self.device, non_blocking=nb),
                self._final.to(self.device, non_blocking=nb))
