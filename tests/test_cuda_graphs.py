"""CUDA-graph PPO: same learning behaviour as eager, LR schedule still applies, and it's faster."""
import json
import math

import pytest

from warpenv.rl.ppo import PPOConfig, train

pytestmark = pytest.mark.cuda


def _cfg(**kw):
    base = dict(device="cuda", num_envs=1024, num_steps=32, learning_rate=2.5e-3,
                anneal_lr=False, total_steps=1024 * 32 * 400, quiet=True)
    base.update(kw)
    return PPOConfig(**base)


def test_graphs_solve_cartpole():
    s = train(_cfg(cuda_graphs=True, seed=0))
    assert s["solved"], f"graph mode did not solve (final {s['final_return']})"
    assert s["total_t_capture"] > 0 and s["total_t_rollout"] > 0
    assert s["total_t_env"] == 0 and s["total_t_policy"] == 0  # all inside the rollout graph


def test_graph_iterations_to_solve_match_eager_range():
    """Same algorithm, so iterations-to-solve should be in the same band as eager (not bit-equal:
    graph-safe RNG draws a different stream)."""
    it_g = [train(_cfg(cuda_graphs=True, seed=s))["steps_to_solve"] // (1024 * 32) for s in (1, 2)]
    it_e = [train(_cfg(cuda_graphs=False, seed=s))["steps_to_solve"] // (1024 * 32) for s in (1, 2)]
    assert max(it_g) < 3 * max(it_e) and min(it_g) > min(it_e) / 3, (it_g, it_e)


def test_graph_lr_annealing(tmp_path):
    log = tmp_path / "g.jsonl"
    train(_cfg(cuda_graphs=True, anneal_lr=True, total_steps=1024 * 32 * 5, stop_on_solve=False,
               log_path=str(log)))
    lrs = [json.loads(x)["lr"] for x in log.read_text().splitlines()[1:-1]]
    assert len(lrs) == 5 and all(a > b for a, b in zip(lrs, lrs[1:]))
    assert math.isclose(lrs[0], 2.5e-3, rel_tol=1e-6)


def test_graph_iteration_is_faster_than_eager():
    kw = dict(stop_on_solve=False, total_steps=1024 * 32 * 60, seed=0)
    g = train(_cfg(cuda_graphs=True, **kw))
    e = train(_cfg(cuda_graphs=False, **kw))
    per_it_g = (g["wall_s"] - g["total_t_capture"]) / (g["iters"] - 1)
    per_it_e = e["wall_s"] / e["iters"]
    assert per_it_g < per_it_e, (per_it_g, per_it_e)


def test_graphs_snake_runs():
    s = train(_cfg(env="snake", cuda_graphs=True, num_envs=256, total_steps=256 * 32 * 4,
                   stop_on_solve=False))
    assert s["iters"] == 4 and s["env_steps"] == 256 * 32 * 4
