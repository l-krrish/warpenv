"""Plot one or more solve sweeps: time to solve, iterations to solve, ms per iteration,
and where the time goes. Series are grouped by backend + variant.

  python scripts/plot_solve.py results/solve_cartpole.csv --out results/solve_cartpole.png
  python scripts/plot_solve.py results/solve_cartpole.csv results/solve_cartpole_graphs.csv \
      --out results/solve_graphs_vs_eager.png
"""
import argparse
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"warpenv": "#2a6fdb", "gym": "#888888", "warpenv+graphs": "#e07b39"}
PHASES = ["env", "policy", "gae", "rollout", "update", "capture"]
PHASE_COLORS = ["#e07b39", "#2a6fdb", "#8fbf5a", "#4bb3c7", "#7a5cc7", "#cccccc"]


def label(r: dict) -> str:
    v = r.get("variant", "")
    return f"{r['backend']}+{v}" if v else r["backend"]


def phase_time(r: dict, p: str) -> float:
    return float(r.get(f"total_t_{p}") or 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    runs = defaultdict(list)
    for path in args.csvs:
        with open(path) as f:
            for r in csv.DictReader(f):
                runs[(label(r), int(r["num_envs"]))].append(r)
    env_name = next(iter(runs.values()))[0]["env"]
    labels = sorted({lab for lab, _ in runs}, key=lambda s: (s != "warpenv", s))
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color = {lab: COLORS.get(lab, cycle[i % len(cycle)]) for i, lab in enumerate(labels)}

    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
    metrics = (
        ("wall-clock to solve (s)",
         lambda r: float(r["time_to_solve_s"]) if r["solved"] == "True" else None),
        ("iterations to solve",
         lambda r: int(r["steps_to_solve"]) / (int(r["num_envs"]) * int(r["num_steps"]))
         if r["solved"] == "True" else None),
        ("ms per iteration (excl. capture)",
         lambda r: 1e3 * (float(r["wall_s"]) - phase_time(r, "capture"))
         / max(1, int(r["iters"]) - (1 if phase_time(r, "capture") > 0 else 0))),
    )
    for ax, (title, fn) in zip(axes, metrics):
        for lab in labels:
            Es = sorted(E for ll, E in runs if ll == lab)
            xs, med, lo, hi = [], [], [], []
            for E in Es:
                vals = [v for v in (fn(r) for r in runs[(lab, E)]) if v is not None]
                if not vals:
                    continue
                xs.append(E); med.append(np.median(vals)); lo.append(min(vals)); hi.append(max(vals))
            if xs:
                ax.plot(xs, med, marker="o", color=color[lab], label=lab)
                ax.fill_between(xs, lo, hi, color=color[lab], alpha=0.15)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("parallel environments"); ax.set_title(title)
        ax.grid(True, which="both", alpha=0.25); ax.legend(frameon=False, fontsize=8)

    ax = axes[3]
    bars = [(lab, E) for lab in labels for E in sorted(E for ll, E in runs if ll == lab)]
    bottoms = np.zeros(len(bars))
    for p, c in zip(PHASES, PHASE_COLORS):
        shares = []
        for key in bars:
            fr = []
            for r in runs[key]:
                tot = sum(phase_time(r, q) for q in PHASES)
                fr.append(phase_time(r, p) / tot if tot > 0 else 0)
            shares.append(np.median(fr))
        if any(shares):
            ax.bar(range(len(bars)), shares, bottom=bottoms, color=c, label=p)
            bottoms += shares
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([f"{lab}\n{E:,}" for lab, E in bars], rotation=90, fontsize=6)
    ax.set_ylabel("share of training time"); ax.set_title("where the time goes")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))

    fig.suptitle(f"PPO on {env_name}: fixed hyperparameters within each series")
    fig.tight_layout()
    out = args.out or args.csvs[0].replace(".csv", ".png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
