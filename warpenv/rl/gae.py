"""Generalized Advantage Estimation with correct handling of time-limit truncation.

Convention: `next_values[t]` is the value of the state that follows step t *within the
same episode*:
    terminated at t  -> 0                    (true end, nothing to bootstrap)
    truncated  at t  -> V(final_obs_t)       (time limit; the episode would have gone on)
    otherwise        -> V(obs_{t+1})
and `dones[t] = terminated | truncated` cuts the advantage recursion at episode boundaries.
Everything stays on the tensors' device; the backward loop is T small elementwise kernels.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def build_next_values(values: torch.Tensor, last_value: torch.Tensor, final_values: torch.Tensor | None,
                      terminated: torch.Tensor, truncated: torch.Tensor) -> torch.Tensor:
    """values [T, E] = V(obs_t); last_value [E] = V(obs_T); final_values [T, E] = V(final_obs_t) or None.

    With final_values=None, truncation is treated like termination (no bootstrap).
    """
    nxt = torch.empty_like(values)
    nxt[:-1] = values[1:]
    nxt[-1] = last_value
    if final_values is not None:
        nxt = torch.where(truncated, final_values, nxt)
        return nxt.masked_fill(terminated, 0.0)
    return nxt.masked_fill(terminated | truncated, 0.0)


@torch.no_grad()
def compute_gae(rewards: torch.Tensor, values: torch.Tensor, next_values: torch.Tensor,
                dones: torch.Tensor, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """All inputs [T, E]. Returns (advantages, returns), both [T, E]."""
    deltas = rewards + gamma * next_values - values
    carry = gamma * lam * (~dones).to(rewards.dtype)
    adv = torch.empty_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in range(rewards.shape[0] - 1, -1, -1):
        last = deltas[t] + carry[t] * last
        adv[t] = last
    return adv, adv + values
