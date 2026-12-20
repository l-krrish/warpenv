"""Env-only throughput sweep: steps/sec vs number of parallel envs.

Backends:
  warpenv-cuda   our kernels (one thread per env)
  warpenv-cpu    same env code, OpenMP loop
  gym-numpy      Gymnasium's NumPy-vectorized CartPole (CartPole only)
  gym-sync       Gymnasium SyncVectorEnv, one Python env per slot (CartPole only)
  gym-async      Gymnasium AsyncVectorEnv, subprocess per env (CartPole only)

Random actions are pre-generated on the target device so the timing is env stepping,
not RNG or host->device copies.

  python bench/throughput.py --env cartpole --out results/cartpole.csv
  python bench/throughput.py --env snake --out results/snake.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warpenv  # noqa: E402

ACTION_BANK = 64  # distinct action vectors cycled through during timing


def time_warpenv(env_name, n, device, steps, warmup=20, snake_obs_mode="fused"):
    if env_name == "cartpole":
        env = warpenv.CartPole(n, device=device)
    else:
        env = warpenv.Snake(n, device=device, size=10, obs_mode=snake_obs_mode)
    env.reset()
    bank = torch.randint(0, env.num_actions, (ACTION_BANK, n), device=device)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for t in range(warmup):
        env.step(bank[t % ACTION_BANK])
    sync()
    t0 = time.perf_counter()
    for t in range(steps):
        env.step(bank[t % ACTION_BANK])
    sync()
    return n * steps / (time.perf_counter() - t0)


def time_gym(mode, n, steps, warmup=5):
    import gymnasium as gym

    if mode == "gym-numpy":
        env = gym.make_vec("CartPole-v1", num_envs=n, vectorization_mode="vector_entry_point")
    elif mode == "gym-sync":
        env = gym.make_vec("CartPole-v1", num_envs=n, vectorization_mode="sync")
    else:
        env = gym.make_vec("CartPole-v1", num_envs=n, vectorization_mode="async")
    env.reset(seed=0)
    bank = np.random.default_rng(0).integers(0, 2, (ACTION_BANK, n))
    for t in range(warmup):
        env.step(bank[t % ACTION_BANK])
    t0 = time.perf_counter()
    for t in range(steps):
        env.step(bank[t % ACTION_BANK])
    sps = n * steps / (time.perf_counter() - t0)
    env.close()
    return sps


# Per-backend caps so slow baselines don't take forever (or fork 1M processes).
CAPS = {
    "gym-async": 64,  # one subprocess per env
    "gym-sync": 4096,
    "gym-numpy": 1 << 20,
    "warpenv-cpu": 1 << 20,
    "warpenv-cuda": 1 << 22,
}


def steps_for(backend, n, base):
    # Keep each measurement around the same amount of total work.
    if backend.startswith("gym-sync") or backend == "gym-async":
        return max(20, min(base, 200_000 // n))
    if backend == "warpenv-cuda":
        return base
    return max(10, min(base, 20_000_000 // n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["cartpole", "snake"], default="cartpole")
    ap.add_argument("--min-log2", type=int, default=6)
    ap.add_argument("--max-log2", type=int, default=20)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--backends", nargs="*", default=None)
    ap.add_argument("--snake-obs-mode", choices=["fused", "split"], default="fused",
                    help="split = coalesced per-cell obs kernel (rows are labelled warpenv-*/split)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    backends = args.backends or (
        ["warpenv-cuda", "warpenv-cpu", "gym-numpy", "gym-sync", "gym-async"]
        if args.env == "cartpole" else ["warpenv-cuda", "warpenv-cpu"])
    if not (torch.cuda.is_available() and warpenv.built_with_cuda()):
        backends = [b for b in backends if b != "warpenv-cuda"]
    if args.env == "snake":
        backends = [b for b in backends if b.startswith("warpenv")]

    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "none"
    print(f"env={args.env} gpu={gpu} cpus={os.cpu_count()} torch={torch.__version__}")
    rows = []
    for k in range(args.min_log2, args.max_log2 + 1, 2):
        n = 1 << k
        for b in backends:
            if n > CAPS[b]:
                continue
            steps = steps_for(b, n, args.steps)
            label = b
            if b.startswith("warpenv"):
                sps = time_warpenv(args.env, n, b.split("-")[1], steps,
                                   snake_obs_mode=args.snake_obs_mode)
                if args.env == "snake" and args.snake_obs_mode == "split":
                    label = f"{b}/split"
            else:
                sps = time_gym(b, n, steps)
            rows.append(dict(env=args.env, backend=label, num_envs=n, steps=steps, sps=sps, gpu=gpu))
            print(f"  {label:19s} n={n:>9,d}  {sps:>16,.0f} steps/s")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
