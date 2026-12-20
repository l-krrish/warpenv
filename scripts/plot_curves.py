"""Learning curves from train.py / solve_sweep.py JSONL logs: return vs wall-clock and vs env steps.

  python scripts/plot_curves.py runs/snake_*.jsonl --out results/snake_curves.png
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load(path: str):
    cfg, recs = None, []
    for line in open(path):
        d = json.loads(line)
        if "config" in d:
            cfg = d["config"]
        elif "iter" in d:
            recs.append(d)
    return cfg, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default="results/curves.png")
    ap.add_argument("--key", default="window_return", help="window_return or mean_return")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for path in args.logs:
        cfg, recs = load(path)
        if not recs:
            continue
        lab = (f"{cfg['backend']} E={cfg['num_envs']:,}"
               f"{' graphs' if cfg.get('cuda_graphs') else ''} s{cfg['seed']}") if cfg else Path(path).stem
        pts = [(r["wall_s"], r["env_steps"], r[args.key]) for r in recs if r[args.key] == r[args.key]]
        if not pts:
            continue
        w, s, y = zip(*pts)
        axes[0].plot(w, y, label=lab)
        axes[1].plot(s, y, label=lab)
    axes[0].set_xlabel("wall-clock (s)")
    axes[1].set_xlabel("env steps"); axes[1].set_xscale("log")
    for ax in axes:
        ax.set_ylabel(args.key.replace("_", " ")); ax.grid(True, alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
