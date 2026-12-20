"""Batched environments whose state lives in torch tensors on one device.

API (same for every env):
    env = CartPole(num_envs, device="cuda", seed=0)
    obs = env.reset()                         # [E, *obs_shape] float32
    obs, reward, terminated, truncated, final_obs = env.step(actions)  # actions int64 [E]

Auto-reset happens inside the kernel. Where terminated | truncated, `obs` is already
the first observation of the next episode and `final_obs` is the last observation of
the finished one (use it to bootstrap V on truncation). The returned tensors are
buffers owned by the env and overwritten by the next step; clone them if you keep them.
"""
from __future__ import annotations

import torch

from ._ext import C


class _BatchedEnv:
    obs_shape: tuple[int, ...]
    num_actions: int

    def __init__(self, num_envs: int, device: str | torch.device, seed: int):
        self.num_envs = num_envs
        self.device = torch.device(device)
        E = num_envs
        kw = dict(device=self.device)
        self.rng = torch.empty(E, dtype=torch.int64, **kw)
        self.obs = torch.empty((E, *self.obs_shape), dtype=torch.float32, **kw)
        self.final_obs = torch.zeros((E, *self.obs_shape), dtype=torch.float32, **kw)
        self.reward = torch.zeros(E, dtype=torch.float32, **kw)
        self.terminated = torch.zeros(E, dtype=torch.bool, **kw)
        self.truncated = torch.zeros(E, dtype=torch.bool, **kw)
        self.seed(seed)

    def seed(self, seed: int) -> None:
        C.seed(self.rng, int(seed))

    def _actions(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.dtype != torch.int64 or actions.device != self.device:
            actions = actions.to(device=self.device, dtype=torch.int64)
        return actions.contiguous()

    def outputs(self):
        return self.obs, self.reward, self.terminated, self.truncated, self.final_obs


class CartPole(_BatchedEnv):
    """CartPole-v1 with Gymnasium's dynamics. State is SoA: [4, E] (x, x_dot, theta, theta_dot)."""

    obs_shape = (4,)
    num_actions = 2

    def __init__(self, num_envs: int, device="cuda", seed: int = 0, max_steps: int = 500):
        self.max_steps = max_steps
        self.state = torch.zeros((4, num_envs), dtype=torch.float32, device=device)
        self.steps = torch.zeros(num_envs, dtype=torch.int32, device=device)
        super().__init__(num_envs, device, seed)

    def _args(self):
        return (self.state, self.steps, self.rng, self.obs, self.final_obs, self.reward,
                self.terminated, self.truncated)

    def reset(self) -> torch.Tensor:
        C.cartpole_reset(*self._args())
        return self.obs

    def step(self, actions: torch.Tensor):
        C.cartpole_step(*self._args(), self._actions(actions), self.max_steps)
        return self.outputs()

    def set_state(self, state: torch.Tensor, steps: torch.Tensor | None = None) -> None:
        """Overwrite the physical state ([E, 4] like Gymnasium's), e.g. to mirror a gym env in tests."""
        self.state.copy_(state.to(self.state).T)
        self.obs.copy_(state.to(self.obs))
        if steps is not None:
            self.steps.copy_(steps.to(self.steps))


class Snake(_BatchedEnv):
    """Snake on an N x N grid; obs is [E, 3, N, N] (body, head, food). Actions: straight/left/right.

    obs_mode="fused" writes obs inside the step kernel (one thread per env); "split" writes it
    in a second, coalesced kernel (one thread per env cell). Results are bit-identical.
    """

    num_actions = 3
    HEAD_PTR, LENGTH, DIR, FOOD, STEPS, HUNGER = range(6)

    def __init__(self, num_envs: int, device="cuda", seed: int = 0, size: int = 10,
                 max_steps: int = 1000, hunger_limit: int | None = None, obs_mode: str = "fused"):
        if obs_mode not in ("fused", "split"):
            raise ValueError("obs_mode must be 'fused' or 'split'")
        self.fused_obs = obs_mode == "fused"
        self.size = size
        self.obs_shape = (3, size, size)
        self.max_steps = max_steps
        self.hunger_limit = hunger_limit if hunger_limit is not None else 2 * size * size
        C_ = size * size
        self.grid = torch.zeros((num_envs, size, size), dtype=torch.uint8, device=device)
        self.body = torch.zeros((num_envs, C_), dtype=torch.int16, device=device)
        self.scalars = torch.zeros((C.SNAKE_NUM_SCALARS, num_envs), dtype=torch.int32,
                                   device=device)
        super().__init__(num_envs, device, seed)

    def _args(self):
        return (self.grid, self.body, self.scalars, self.rng, self.obs, self.final_obs,
                self.reward, self.terminated, self.truncated)

    def reset(self) -> torch.Tensor:
        C.snake_reset(*self._args(), self.fused_obs)
        return self.obs

    def step(self, actions: torch.Tensor):
        C.snake_step(*self._args(), self._actions(actions), self.max_steps, self.hunger_limit,
                     self.fused_obs)
        return self.outputs()

    @property
    def length(self) -> torch.Tensor:
        return self.scalars[self.LENGTH]


def built_with_cuda() -> bool:
    return bool(C.built_with_cuda())
