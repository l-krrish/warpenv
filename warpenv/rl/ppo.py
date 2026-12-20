"""PPO whose rollout, GAE and update all stay on one device.

The rollout loop has no host syncs: sampling is sync-free, episode stats accumulate in
device tensors, and logging reads them back once per iteration. With the warpenv backend
nothing crosses PCIe; with the gym backend, actions/obs cross every step (the baseline).

Each iteration is split into phases, timed with CUDA events (or wall clock on CPU)
and wrapped in NVTX ranges for Nsight Systems:
    policy  forward passes during the rollout (incl. V(final_obs) for truncation)
    env     env.step
    gae     next-value construction + GAE
    update  PPO epochs
With cuda_graphs=True the whole rollout (policy + env + GAE) is one captured graph, timed
as `rollout`, and each minibatch step is a captured graph replayed 16x per iteration;
`capture` is the one-off eager warmup iteration plus capture.
"""
from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

from .gae import build_next_values, compute_gae
from .policy import log_prob_entropy, make_agent, sample

PHASES = ("policy", "env", "gae", "update", "rollout", "capture")
DEFAULT_TARGETS = {"cartpole": 475.0, "snake": 10.0}


@dataclass
class PPOConfig:
    env: str = "cartpole"            # cartpole | snake
    backend: str = "warpenv"         # warpenv | gym (gym: CartPole only)
    num_envs: int = 4096
    num_steps: int = 32              # rollout length T per env
    total_steps: int = 20_000_000    # env steps budget
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    bootstrap_truncation: bool = True
    cuda_graphs: bool = False        # capture rollout + minibatch step as CUDA graphs (warpenv, CUDA)
    target_return: float | None = None   # default per env (DEFAULT_TARGETS)
    solve_min_episodes: int = 100    # solved = mean return over the latest >= this many episodes
    stop_on_solve: bool = True
    time_limit_s: float | None = None
    seed: int = 0
    device: str = "cuda"
    snake_size: int = 10
    snake_obs_mode: str = "fused"    # fused | split (coalesced obs kernel)
    log_path: str | None = None
    log_every: int = 1
    quiet: bool = False
    profile_iters: tuple[int, int] | None = None  # (start, stop) iteration window for cudaProfilerApi

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def num_iterations(self) -> int:
        return max(1, self.total_steps // self.batch_size)


def make_env(cfg: PPOConfig):
    if cfg.backend == "gym":
        if cfg.env != "cartpole":
            raise ValueError("the gym baseline only supports cartpole")
        from .gym_adapter import GymNumpyCartPole
        return GymNumpyCartPole(cfg.num_envs, device=cfg.device, seed=cfg.seed)
    import warpenv
    if cfg.env == "cartpole":
        return warpenv.CartPole(cfg.num_envs, device=cfg.device, seed=cfg.seed)
    if cfg.env == "snake":
        return warpenv.Snake(cfg.num_envs, device=cfg.device, seed=cfg.seed, size=cfg.snake_size,
                             obs_mode=cfg.snake_obs_mode)
    raise ValueError(f"unknown env {cfg.env}")


class PhaseTimer:
    """Accumulates per-phase time. CUDA: event pairs read once per iteration (no per-phase sync)."""

    def __init__(self, device: torch.device):
        self.cuda = device.type == "cuda"
        self.reset()

    def reset(self):
        self.pending = {p: [] for p in PHASES}
        self.host = {p: 0.0 for p in PHASES}

    @contextmanager
    def __call__(self, phase: str):
        if self.cuda:
            torch.cuda.nvtx.range_push(phase)
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            yield
            b.record()
            torch.cuda.nvtx.range_pop()
            self.pending[phase].append((a, b))
        else:
            t0 = time.perf_counter()
            yield
            self.host[phase] += time.perf_counter() - t0

    def collect(self) -> dict[str, float]:
        """Seconds per phase since the last collect. Call after a sync."""
        if self.cuda:
            out = {p: sum(a.elapsed_time(b) for a, b in ev) / 1e3 for p, ev in self.pending.items()}
        else:
            out = dict(self.host)
        self.reset()
        return out


class Rollout:
    """Preallocated [T, E, ...] storage on the training device."""

    def __init__(self, T: int, E: int, obs_shape, device, bootstrap: bool):
        kw = dict(device=device)
        self.obs = torch.zeros((T, E, *obs_shape), dtype=torch.float32, **kw)
        self.actions = torch.zeros((T, E), dtype=torch.int64, **kw)
        self.logp = torch.zeros((T, E), **kw)
        self.values = torch.zeros((T, E), **kw)
        self.rewards = torch.zeros((T, E), **kw)
        self.terminated = torch.zeros((T, E), dtype=torch.bool, **kw)
        self.truncated = torch.zeros((T, E), dtype=torch.bool, **kw)
        self.final_values = torch.zeros((T, E), **kw) if bootstrap else None


STAT_KEYS = ("pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac")


def minibatch_step(agent: nn.Module, opt: torch.optim.Optimizer, cfg: PPOConfig, b_obs, b_actions,
                   b_logp, b_adv, b_ret, idx: torch.Tensor, stats: dict[str, torch.Tensor],
                   zero_grad: bool = True) -> None:
    """One clipped-PPO gradient step on minibatch `idx`. Sync-free, so it can be graph-captured."""
    logits, v = agent(b_obs[idx])
    logp, ent = log_prob_entropy(logits, b_actions[idx])
    log_ratio = logp - b_logp[idx]
    ratio = log_ratio.exp()
    adv = b_adv[idx]
    if cfg.norm_adv:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pg_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
    v_loss = 0.5 * (v - b_ret[idx]).pow(2).mean()
    entropy = ent.mean()
    loss = pg_loss - cfg.ent_coef * entropy + cfg.vf_coef * v_loss
    if zero_grad:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
    opt.step()
    with torch.no_grad():
        stats["pg_loss"] += pg_loss
        stats["v_loss"] += v_loss
        stats["entropy"] += entropy
        stats["approx_kl"] += ((ratio - 1) - log_ratio).mean()
        stats["clipfrac"] += ((ratio - 1).abs() > cfg.clip_coef).float().mean()


def ppo_update(agent: nn.Module, opt: torch.optim.Optimizer, cfg: PPOConfig, b_obs, b_actions,
               b_logp, b_adv, b_ret) -> dict[str, torch.Tensor]:
    B = b_actions.shape[0]
    mb = B // cfg.num_minibatches
    dev = b_actions.device
    stats = {k: torch.zeros((), device=dev) for k in STAT_KEYS}
    for _ in range(cfg.update_epochs):
        perm = torch.randperm(B, device=dev)
        for i in range(cfg.num_minibatches):
            minibatch_step(agent, opt, cfg, b_obs, b_actions, b_logp, b_adv, b_ret,
                           perm[i * mb:(i + 1) * mb], stats)
    n = cfg.update_epochs * cfg.num_minibatches
    return {k: v / n for k, v in stats.items()}


class GraphedPPO:
    """Captured rollout graph + captured minibatch-step graph.

    Static inputs: env state and rollout buffers (fixed addresses), agent params and Adam
    state (updated in place; Adam is `capturable` with a tensor LR), and `idx`, the minibatch
    indices copied in before each replay. Sampling RNG is graph-safe (Philox offsets advance
    per replay), and the env kernels run on PyTorch's current stream, so they capture too.
    """

    def __init__(self, rollout_fn, agent, opt, cfg: PPOConfig, buf, obs_shape):
        T, E = cfg.num_steps, cfg.num_envs
        self.cfg, self.B = cfg, T * E
        self.mb = self.B // cfg.num_minibatches
        dev = buf.actions.device
        self.roll = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.roll):
            self.adv, self.ret = rollout_fn(lambda _name: nullcontext())
        self.idx = torch.zeros(self.mb, dtype=torch.int64, device=dev)
        self.stats = {k: torch.zeros((), device=dev) for k in STAT_KEYS}
        args = (buf.obs.reshape(self.B, *obs_shape), buf.actions.reshape(-1), buf.logp.reshape(-1),
                self.adv.reshape(-1), self.ret.reshape(-1))
        # Grads must be None at capture so backward allocates them in the graph's pool and
        # each replay overwrites (not accumulates) them.
        opt.zero_grad(set_to_none=True)
        self.step = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.step):
            minibatch_step(agent, opt, cfg, *args, self.idx, self.stats, zero_grad=False)

    def update(self) -> dict[str, torch.Tensor]:
        for v in self.stats.values():
            v.zero_()
        dev = self.idx.device
        for _ in range(self.cfg.update_epochs):
            perm = torch.randperm(self.B, device=dev)
            for i in range(self.cfg.num_minibatches):
                self.idx.copy_(perm[i * self.mb:(i + 1) * self.mb])
                self.step.replay()
        n = self.cfg.update_epochs * self.cfg.num_minibatches
        return {k: v / n for k, v in self.stats.items()}


def train(cfg: PPOConfig) -> dict:
    """Train until solved / budget / time limit. Returns a summary dict."""
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    target = cfg.target_return if cfg.target_return is not None else DEFAULT_TARGETS[cfg.env]

    env = make_env(cfg)
    agent = make_agent(env.obs_shape, env.num_actions).to(device)
    if cfg.cuda_graphs:
        if device.type != "cuda" or cfg.backend != "warpenv":
            raise ValueError("cuda_graphs needs device='cuda' and backend='warpenv'")
        # Tensor LR so annealing is an in-place fill the captured optimizer step reads.
        lr_t = torch.tensor(cfg.learning_rate, device=device)
        opt = torch.optim.Adam(agent.parameters(), lr=lr_t, eps=1e-5, capturable=True, foreach=True)
    else:
        opt = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)
    T, E = cfg.num_steps, cfg.num_envs
    buf = Rollout(T, E, env.obs_shape, device, cfg.bootstrap_truncation)
    timer = PhaseTimer(device)

    ep_ret = torch.zeros(E, device=device)
    ep_len = torch.zeros(E, device=device)
    fin_ret_sum = torch.zeros((), device=device)
    fin_len_sum = torch.zeros((), device=device)
    fin_count = torch.zeros((), device=device)

    log_f = None
    if cfg.log_path:
        Path(cfg.log_path).parent.mkdir(parents=True, exist_ok=True)
        log_f = open(cfg.log_path, "w")
        log_f.write(json.dumps({"config": asdict(cfg), "target_return": target}) + "\n")

    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    cur = {"obs": env.reset()}
    sync()

    def rollout(ph) -> tuple[torch.Tensor, torch.Tensor]:
        """T env steps + GAE. `ph(name)` is a timing context (a no-op while graph-capturing)."""
        with torch.no_grad():
            obs = cur["obs"]
            for t in range(T):
                with ph("policy"):
                    logits, value = agent(obs)
                    action, logp = sample(logits)
                    buf.obs[t] = obs
                    buf.actions[t] = action
                    buf.logp[t] = logp
                    buf.values[t] = value
                with ph("env"):
                    obs, rew, term, trunc, final_obs = env.step(action)
                with ph("policy"):
                    buf.rewards[t] = rew
                    buf.terminated[t] = term
                    buf.truncated[t] = trunc
                    if buf.final_values is not None:
                        buf.final_values[t] = agent.value(final_obs)
                    done = (term | trunc).float()
                    ep_ret.add_(rew)
                    ep_len.add_(1.0)
                    fin_ret_sum.add_((ep_ret * done).sum())
                    fin_len_sum.add_((ep_len * done).sum())
                    fin_count.add_(done.sum())
                    ep_ret.mul_(1.0 - done)
                    ep_len.mul_(1.0 - done)
            cur["obs"] = obs
            with ph("gae"):
                last_value = agent.value(obs)
                next_values = build_next_values(buf.values, last_value, buf.final_values,
                                                buf.terminated, buf.truncated)
                return compute_gae(buf.rewards, buf.values, next_values,
                                   buf.terminated | buf.truncated, cfg.gamma, cfg.gae_lambda)

    t_start = time.perf_counter()
    global_step = 0
    solved_at = None
    summary_hist = []
    ep_hist: list[tuple[float, float]] = []  # (episodes, return sum) per logged interval
    graphs: GraphedPPO | None = None

    for it in range(1, cfg.num_iterations + 1):
        if cfg.profile_iters and it == cfg.profile_iters[0] and device.type == "cuda":
            torch.cuda.profiler.start()
        if cfg.anneal_lr:
            lr_now = cfg.learning_rate * (1.0 - (it - 1) / cfg.num_iterations)
            if cfg.cuda_graphs:
                opt.param_groups[0]["lr"].fill_(lr_now)
            else:
                opt.param_groups[0]["lr"] = lr_now

        def eager_update(a, r):
            return ppo_update(agent, opt, cfg, buf.obs.reshape(T * E, *env.obs_shape),
                              buf.actions.reshape(-1), buf.logp.reshape(-1),
                              a.reshape(-1), r.reshape(-1))

        if cfg.cuda_graphs and graphs is None:
            # Iteration 1: run eagerly on a side stream (warms up cuBLAS/autograd and creates
            # Adam state), then capture. Its cost is reported as `capture`.
            with timer("capture"):
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    adv, ret = rollout(lambda _name: nullcontext())
                    stats = eager_update(adv, ret)
                torch.cuda.current_stream().wait_stream(side)
                graphs = GraphedPPO(rollout, agent, opt, cfg, buf, env.obs_shape)
        elif graphs is not None:
            with timer("rollout"):
                graphs.roll.replay()
            with timer("update"):
                stats = graphs.update()
        else:
            adv, ret = rollout(timer)
            with timer("update"):
                stats = eager_update(adv, ret)
        global_step += T * E

        if cfg.profile_iters and it == cfg.profile_iters[1] and device.type == "cuda":
            torch.cuda.profiler.stop()

        # ---- logging: the one sync per iteration ----
        if it % cfg.log_every == 0 or it == cfg.num_iterations:
            sync()
            wall = time.perf_counter() - t_start
            phases = timer.collect()
            n_ep = fin_count.item()
            mean_ret = fin_ret_sum.item() / n_ep if n_ep > 0 else float("nan")
            mean_len = fin_len_sum.item() / n_ep if n_ep > 0 else float("nan")
            ep_hist.append((n_ep, fin_ret_sum.item()))
            fin_ret_sum.zero_(); fin_len_sum.zero_(); fin_count.zero_()
            # Rolling window over the most recent intervals holding >= solve_min_episodes episodes.
            w_n = w_sum = 0.0
            for n_i, s_i in reversed(ep_hist):
                w_n += n_i
                w_sum += s_i
                if w_n >= cfg.solve_min_episodes:
                    break
            window_ret = w_sum / w_n if w_n >= cfg.solve_min_episodes else float("nan")
            rec = {
                "iter": it, "env_steps": global_step, "wall_s": wall,
                "sps": global_step / wall, "episodes": int(n_ep),
                "mean_return": mean_ret, "mean_length": mean_len, "window_return": window_ret,
                "lr": float(opt.param_groups[0]["lr"]),
                **{k: float(v) for k, v in stats.items()},
                **{f"t_{k}": v for k, v in phases.items()},
            }
            if log_f:
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            if not cfg.quiet:
                print(f"it {it:5d}  steps {global_step:>12,d}  wall {wall:7.1f}s  "
                      f"sps {rec['sps']:>12,.0f}  return {mean_ret:7.1f}  "
                      + (f"[rollout {phases['rollout']:.3f}s upd {phases['update']:.3f}s]"
                         if cfg.cuda_graphs else
                         f"[env {phases['env']:.2f}s pol {phases['policy']:.2f}s "
                         f"gae {phases['gae']:.2f}s upd {phases['update']:.2f}s]"), flush=True)
            summary_hist.append(rec)
            if solved_at is None and not math.isnan(window_ret) and window_ret >= target:
                solved_at = rec
                if cfg.stop_on_solve:
                    break
            if cfg.time_limit_s is not None and wall >= cfg.time_limit_s:
                break

    sync()
    wall = time.perf_counter() - t_start
    totals = {f"total_t_{p}": sum(r[f"t_{p}"] for r in summary_hist) for p in PHASES}
    summary = {
        "env": cfg.env, "backend": cfg.backend, "num_envs": E, "num_steps": T, "seed": cfg.seed,
        "cuda_graphs": cfg.cuda_graphs, "num_minibatches": cfg.num_minibatches,
        "update_epochs": cfg.update_epochs,
        "target_return": target, "solved": solved_at is not None,
        "time_to_solve_s": solved_at["wall_s"] if solved_at else None,
        "steps_to_solve": solved_at["env_steps"] if solved_at else None,
        "iters": summary_hist[-1]["iter"] if summary_hist else 0,
        "final_return": summary_hist[-1]["window_return"] if summary_hist else None,
        "wall_s": wall, "env_steps": global_step, "sps": global_step / wall,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        **totals,
    }
    if log_f:
        log_f.write(json.dumps({"summary": summary}) + "\n")
        log_f.close()
    return summary
