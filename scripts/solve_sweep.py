"""Time-to-solve sweep: backends x num_envs x seeds, one row per run, resumable.

Hyperparameters are held fixed across the grid on purpose, so the only thing that changes
is how many envs feed each update. That includes the optimizer schedule: the LR is constant
(no annealing) and the budget is an iteration cap, because a linear anneal over
`total_steps / batch` would give each num_envs a different LR schedule. Rows already in the CSV are skipped, so an interrupted
SLURM job can just be rerun.

  python scripts/solve_sweep.py --env cartpole --out results/solve_cartpole.csv
  python scripts/solve_sweep.py --env cartpole --backends warpenv --num-envs 1024 4096 --seeds 0 1
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from warpenv.rl.ppo import PPOConfig, train  # noqa: E402

FIELDS = ["env", "backend", "variant", "num_envs", "num_steps", "seed", "cuda_graphs",
          "num_minibatches", "update_epochs", "solved", "time_to_solve_s", "steps_to_solve",
          "iters", "final_return", "wall_s", "env_steps", "sps", "total_t_policy", "total_t_env",
          "total_t_gae", "total_t_update", "total_t_rollout", "total_t_capture", "device"]


def done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    with open(path) as f:
        return {(r["backend"], r.get("variant", ""), int(r["num_envs"]), int(r["seed"]))
                for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="cartpole")
    ap.add_argument("--backends", nargs="+", default=["warpenv", "gym"])
    ap.add_argument("--num-envs", nargs="+", type=int,
                    default=[256, 1024, 4096, 16384, 65536, 262144])
    ap.add_argument("--gym-max-envs", type=int, default=16384,
                    help="skip larger gym runs (they are slow and the trend is clear)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--num-steps", type=int, default=32)
    ap.add_argument("--learning-rate", type=float, default=2.5e-3)
    ap.add_argument("--max-iters", type=int, default=400,
                    help="iteration budget per run (same for every num_envs)")
    ap.add_argument("--anneal-lr", action="store_true",
                    help="linear LR decay over the iteration budget (off by default)")
    ap.add_argument("--time-limit-s", type=float, default=300.0)
    ap.add_argument("--target-return", type=float, default=None)
    ap.add_argument("--cuda-graphs", action="store_true", help="capture rollout + update (warpenv only)")
    ap.add_argument("--num-minibatches", type=int, default=4)
    ap.add_argument("--update-epochs", type=int, default=4)
    ap.add_argument("--variant", default="",
                    help="label for this configuration (plots group by backend + variant)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log-dir", default="runs")
    args = ap.parse_args()

    out = Path(args.out or f"results/solve_{args.env}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    have = done_keys(out)
    new_file = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for backend in args.backends:
            for E in args.num_envs:
                if backend == "gym" and E > args.gym_max_envs:
                    continue
                for seed in args.seeds:
                    if (backend, args.variant, E, seed) in have:
                        continue
                    cfg = PPOConfig(
                        env=args.env, backend=backend, num_envs=E, num_steps=args.num_steps,
                        learning_rate=args.learning_rate, anneal_lr=args.anneal_lr,
                        total_steps=args.max_iters * E * args.num_steps,
                        time_limit_s=args.time_limit_s, target_return=args.target_return,
                        seed=seed, device=args.device, quiet=True,
                        cuda_graphs=args.cuda_graphs and backend == "warpenv",
                        num_minibatches=args.num_minibatches, update_epochs=args.update_epochs,
                        log_path=(f"{args.log_dir}/{args.env}_{backend}"
                                  f"{'_' + args.variant if args.variant else ''}_E{E}_s{seed}.jsonl"))
                    s = train(cfg)
                    w.writerow({**s, "variant": args.variant})
                    f.flush()
                    tts = f"{s['time_to_solve_s']:.1f}s" if s["solved"] else "not solved"
                    print(f"{backend:8s} {args.variant:10s} E={E:>7,d} seed={seed}  {tts:>12s}  "
                          f"steps={s['steps_to_solve'] or s['env_steps']:>12,d}  sps={s['sps']:>12,.0f}",
                          flush=True)
                    if args.device == "cuda":
                        torch.cuda.empty_cache()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
