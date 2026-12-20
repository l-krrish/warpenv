"""Plot steps/sec vs num_envs (log-log) from one or more CSVs written by throughput.py.

  python bench/plot.py results/cartpole.csv results/snake.csv --out results/throughput.png
"""
import argparse
import csv
from collections import defaultdict

import matplotlib.pyplot as plt

STYLE = {
    "warpenv-cuda": dict(color="#2a6fdb", marker="o"),
    "warpenv-cpu": dict(color="#2a6fdb", marker="o", linestyle="--"),
    "gym-numpy": dict(color="#888888", marker="s"),
    "gym-sync": dict(color="#bbbbbb", marker="^"),
    "gym-async": dict(color="#bbbbbb", marker="v", linestyle="--"),
    "warpenv-cuda/split": dict(color="#e07b39", marker="o"),
    "warpenv-cpu/split": dict(color="#e07b39", marker="o", linestyle="--"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out", default="results/throughput.png")
    args = ap.parse_args()

    series = defaultdict(lambda: defaultdict(list))
    for path in args.csvs:
        with open(path) as f:
            for r in csv.DictReader(f):
                series[r["env"]][r["backend"]].append((int(r["num_envs"]), float(r["sps"])))

    envs = sorted(series)
    fig, axes = plt.subplots(1, len(envs), figsize=(6 * len(envs), 4.5), squeeze=False)
    for ax, env in zip(axes[0], envs):
        for backend, pts in series[env].items():
            pts.sort()
            ax.plot(*zip(*pts), label=backend, **STYLE.get(backend, {}))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("parallel environments")
        ax.set_ylabel("env steps / second")
        ax.set_title(env)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
