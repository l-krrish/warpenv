# warpenv

**Does a 2,000× faster RL environment make training 2,000× faster?** No: on CartPole it
made PPO 1.05–1.44× faster. This repo builds GPU-resident RL environments (one CUDA thread
per env, zero-copy into PyTorch), measures where the time goes once the env is free, and
then attacks the real bottleneck. CUDA Graphs over the rollout and the update cut
CartPole's best time to solve from 2.25 s to **0.43 s**, 7× faster than Gymnasium's
fastest CPU env with the same PPO.

All numbers: one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) on a 128-core AMD
EPYC host (CS Club *tiramisu*, SLURM), PyTorch 2.16 / CUDA 13.2. Five seeds per point
unless noted; medians reported.

## Summary of results

| | result |
|---|---|
| Env throughput, CartPole | **43.2 B steps/s** at 1M envs (Gymnasium NumPy: 21–31 M/s) |
| Env throughput, Snake | **1.14 B steps/s** after a coalescing fix (3–8× over the first kernel) |
| PPO time to solve CartPole, eager PyTorch | 2.25 s vs Gymnasium 2.90 s: only **1.3×** despite a ~2,000× faster env |
| Why | Iterations to solve are flat (~45) at every batch size; each iteration has a ~59 ms launch/Python floor; the env is 1% of training time |
| PPO time to solve with CUDA Graphs | **0.43 s** (256 envs): ms/iteration 60 → 8.3 |
| Big batches, more gradient steps | 262k envs: 48 → 16 iterations, 15.8 s → 5.6 s (64 minibatches) |
| Snake PPO | reaches 10 food in 30 s; ~57 food/episode (of 97 possible) after 10 min |

## Question and method

**Question.** Once env stepping is GPU-resident, where does RL training time go, and does
raw env throughput turn into faster wall-clock-to-solve?

**Environments** (`csrc/`). Each env's `reset_one` / `step_one` is a `__host__ __device__`
function in a header, so the CUDA kernel and an OpenMP CPU loop run the same code and
CPU-vs-GPU tests check the kernel, not a port. Per-env splitmix64 RNG gives identical
streams on both. Auto-reset happens in the kernel; `final_obs` keeps the last frame for
bootstrapping truncated episodes. Kernels run on PyTorch's current stream, so they order
with the policy and can be captured in CUDA graphs.

| env | obs | actions | role |
|---|---|---|---|
| CartPole | `[E, 4]` | 2 | Gymnasium CartPole-v1 dynamics; arithmetic only |
| Snake (10×10) | `[E, 3, 10, 10]` | 3 | branchy (rejection-sampled food, ring-buffer body); memory-heavy obs |

**Learner** (`warpenv/rl/`). PPO with rollout, GAE and update on the GPU and no host syncs
in the rollout (Gumbel-max sampling, episode stats in device tensors, one readback per
iteration). Truncation is bootstrapped with `V(final_obs)`, termination is not. Each
iteration is timed per phase (env / policy / gae / update) with CUDA events and NVTX.

**Baseline.** The same PPO driven by Gymnasium's NumPy-vectorized CartPole. Its auto-reset
was adapted to same-step semantics, so the trainer sees identical behaviour from both
backends and only the env's location differs.

**Controls.** Identical hyperparameters across a sweep (constant LR 2.5e-3, T = 32,
4 minibatches × 4 epochs unless the variant says otherwise). "Solved" = mean return over
the latest ≥ 100 finished episodes ≥ 475. Same iteration cap (400) for every env count.

## Results

### 1. Env throughput: launch-bound, then L2, then DRAM

![throughput](results/throughput.png)

| envs | CartPole cuda | CartPole cpu (128 cores) | Gymnasium NumPy |
|---:|---:|---:|---:|
| 4,096 | 0.77 B/s | 0.17 B/s | 24 M/s |
| 65,536 | 12.4 B/s | 0.55 B/s | 31 M/s |
| 1,048,576 | 43.2 B/s | 0.60 B/s | 21 M/s |
| 4,194,304 | 15.9 B/s | | |

- **Launch-bound below ~65k envs:** a flat ~5.3 µs per step from 64 to 65,536 envs.
- **L2 vs DRAM:** at 1M envs the ~86 MB of state stays in L2 (the implied ~3.7 TB/s is
  above DRAM bandwidth); at 4M it spills and runs at ~1.36 TB/s, ~75% of DRAM peak.

### 2. Coalescing fixes Snake (3–8×)

![snake obs modes](results/snake_obs_modes.png)

The first Snake kernel wrote each env's 300-float observation from one thread, so a
warp's stores hit 32 different rows. Splitting it into a state-update kernel plus an obs
kernel with one thread per (env, cell) makes neighbouring threads write neighbouring
floats. Outputs are bit-identical (tested); throughput rose **2.9–7.7×** depending on env
count, to a peak of 1.14 B steps/s at 65k envs (from 276 M/s).

### 3. A 2,000× faster env makes PPO only 1.05–1.44× faster

![solve](results/solve_graphs_vs_eager.png)

| envs | gym | warpenv (eager) | warpenv + CUDA graphs | iterations | ms/iter eager → graphs |
|---:|---:|---:|---:|---:|---:|
| 256 | 2.99 s | 2.84 s | **0.43 s** | 44–46 | 60 → 8.3 |
| 1,024 | 2.96 s | 2.28 s | 0.52 s | 41–47 | 58 → 9.6 |
| 4,096 | 2.90 s | 2.25 s | 0.57 s | 42–43 | 59 → 11.5 |
| 16,384 | 3.85 s | 2.67 s | 1.05 s | 43–46 | 58 → 22.2 |
| 65,536 | | 4.55 s | 4.13 s | 48–49 | 93 → 85 |
| 262,144 | | 15.8 s | 15.8 s | 48 | 330 → 329 |

All 80 runs in this table solved.

- **Iterations to solve are flat (41–49) across a 1,000× range of batch size.** Steps to
  solve grow linearly with env count: past ~256 envs, extra samples per update buy nothing
  on CartPole (its critical batch size is small).
- **So wall-clock ≈ iterations × time per iteration**, and an eager iteration costs a flat
  ~59 ms up to 16k envs: launch and Python overhead, not compute.
- **Amdahl.** The env is ~1% of warpenv's training time vs 10–31% of Gymnasium's; the PPO
  update takes 64–92%. Removing the env cost can't do better than ~1.4× here.
- **Nsight Systems (4,096 envs, eager):** one env step takes 44 µs on the GPU vs 458 µs in
  Gymnasium, but the update is 60–71% of the iteration either way (`results/profiles/`).

### 4. CUDA Graphs remove the floor where it matters

Capturing the whole 32-step rollout (policy + env + GAE) as one graph, and each PPO
minibatch step (forward, backward, grad clip, Adam with a tensor LR) as another, cuts an
iteration from ~59 ms to 8–11 ms below 4k envs. CartPole time to solve becomes **0.43 s
(6.6× vs eager, 7.0× vs Gymnasium)**. The gain shrinks as the batch grows and disappears
at ≥ 65k envs, where the work is compute-bound rather than overhead-bound. Learning is
unchanged: same iteration counts, and the GPU tests check that graph mode solves.

### 5. Big batches pay off only with more gradient steps

![minibatches](results/solve_minibatches.png)

At large batch sizes, PPO's default 16 gradient steps per iteration waste the data.
Raising the minibatch count (graphs on; 4-minibatch column 5 seeds, others 3 seeds):

| envs | 4 minibatches | 16 | 64 |
|---:|---:|---:|---:|
| 16,384 | 1.05 s (45 it) | **0.80 s** (20 it) | 2.09 s (17 it) |
| 65,536 | 4.13 s (48 it) | **1.80 s** (22 it) | 2.86 s (17 it) |
| 262,144 | 15.8 s (48 it) | 6.79 s (20 it) | **5.60 s** (16 it) |

More gradient steps per batch cut iterations to solve by ~2.5–3×. The best minibatch
count grows with the batch: more steps help until each iteration's extra cost outweighs
the iterations saved.

### 6. Snake: smaller batch wins in wall-clock too

![snake curves](results/snake_curves.png)

CNN policy, graphs on, split obs, 10 minutes per run, 1 seed. With 4,096 envs, PPO reached
10 food per episode in 30 s and ~57 (of 97 possible) by 10 minutes. 16,384 envs took 140 s
and reached ~48. The CNN update is ~86% of training time, so here, unlike CartPole, the
learner is compute-bound.

### Bugs found along the way

- **FMA contraction:** nvcc fused `lo + (hi - lo) * u` into an FMA, so GPU resets differed
  from CPU in the last bit. Fixed with `__fmul_rn`/`__fadd_rn` on device and
  `-ffp-contract=off` on the host.
- **Lucky episodes:** "solved" originally used one iteration's finished episodes, which at
  16 envs fired on a single 500-return episode. Now a ≥ 100-episode window.
- **LR schedule confound:** annealing over `total_steps / batch` gave each env count a
  different schedule (262k envs: LR hit 0 at iteration 59, 1/5 solved). The sweep now uses
  a constant LR and an iteration cap; the first sweep is kept as
  `results/solve_cartpole_annealed_lr.*`.

## Limitations

- One GPU model and one host; the absolute numbers (and the ~59 ms floor) depend on the
  CPU, the driver and the PyTorch version.
- CartPole is easy and has a tiny critical batch size, which is why bigger batches buy so
  little; harder tasks would shift the crossover.
- Hyperparameters were held fixed on purpose, not tuned per env count; only the minibatch
  count was varied.
- Snake results are one seed per setting.
- In graph mode the per-phase split inside the rollout is not measurable (it's one replay).
- The cluster runs jobs under CUDA MPS (set to 100% for these runs).

## Related work

The pieces are known; the contribution here is one controlled, end-to-end measurement of
how they interact.

- GPU-resident environments: CuLE (CUDA Atari, 2019), Isaac Gym (2021), Brax and the JAX
  ecosystem (gymnax, JaxMARL, MJX).
- Diminishing returns from large batches: McCandlish et al., *An Empirical Model of
  Large-Batch Training* (2018), which covers RL (Atari, Dota); Stooke & Abbeel,
  *Accelerated Methods for Deep RL* (2018).
- Overhead removal in RL training loops: LeanRL (torch.compile + CUDA graphs) and
  PufferLib's CUDA-native trainer.

## Reproduce

Needs an NVIDIA driver, a CUDA toolkit ≥ 12.8 (`sm_120`) and a matching PyTorch. No system
toolkit (e.g. a shared cluster)? Inside your venv, `source scripts/setup_pip_cuda.sh`
installs an nvcc that matches torch's CUDA runtime.

```bash
pip install -r requirements.txt
pytest -q tests                              # 48 tests; CUDA ones run when a GPU is present

# env throughput
python bench/throughput.py --env cartpole --out results/cartpole.csv
python bench/throughput.py --env snake --snake-obs-mode split --out results/snake_split.csv

# training
python scripts/train.py --env cartpole --num-envs 4096 --cuda-graphs true --anneal-lr false \
    --learning-rate 2.5e-3
python scripts/train.py --env cartpole --backend gym --num-envs 4096   # CPU-env baseline

# sweeps and plots (SLURM: sbatch scripts/sweep.sbatch, sbatch scripts/ablations.sbatch)
python scripts/solve_sweep.py --env cartpole --out results/solve_cartpole.csv
python scripts/solve_sweep.py --env cartpole --backends warpenv --cuda-graphs --variant graphs \
    --out results/solve_cartpole_graphs.csv
python scripts/plot_solve.py results/solve_cartpole.csv results/solve_cartpole_graphs.csv
bash scripts/profile_nsys.sh warpenv 4096
```

```python
import torch, warpenv
env = warpenv.CartPole(num_envs=65536, device="cuda", seed=0)
obs = env.reset()
for _ in range(1000):
    actions = torch.randint(0, 2, (env.num_envs,), device="cuda")
    obs, reward, terminated, truncated, final_obs = env.step(actions)
```

## Repo layout

```
csrc/common.cuh      HD macro, splitmix64 RNG
csrc/cartpole.cuh    CartPole reset/step (shared host/device)
csrc/snake.cuh       Snake reset/step, fused and split (coalesced) obs
csrc/kernels.cu      one-thread-per-env kernels + per-cell obs kernel
csrc/ops.cpp         tensor checks, CPU OpenMP path, pybind bindings
warpenv/             Python env wrappers, JIT build
warpenv/rl/          PPO: GAE, actor-critics, trainer (eager + CUDA graphs), Gymnasium adapter
scripts/             train, solve sweep, plots, profiling, SLURM jobs, pip CUDA setup
bench/               env throughput sweep + plot
tests/               pytest suite (CPU + CUDA)
results/             CSVs, logs, plots and profiles behind every number above
```
