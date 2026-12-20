"""PPO end to end: logging format, both backends, and that it actually learns CartPole."""
import json
import math

import pytest
import torch

from conftest import DEVICES
from warpenv.rl.ppo import PPOConfig, train


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("env,backend", [("cartpole", "warpenv"), ("cartpole", "gym"), ("snake", "warpenv")])
def test_smoke_and_log_format(tmp_path, device, env, backend):
    log = tmp_path / "run.jsonl"
    cfg = PPOConfig(env=env, backend=backend, device=device, num_envs=32, num_steps=16,
                    total_steps=32 * 16 * 3, log_path=str(log), quiet=True, stop_on_solve=False)
    s = train(cfg)
    assert s["iters"] == 3 and s["env_steps"] == 32 * 16 * 3
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert "config" in lines[0] and "summary" in lines[-1]
    recs = lines[1:-1]
    assert len(recs) == 3
    for r in recs:
        for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "t_env", "t_policy", "t_gae", "t_update"):
            assert math.isfinite(r[k]), k
        assert r["t_env"] >= 0 and r["t_update"] > 0


def test_learns_cartpole_cpu():
    torch.set_num_threads(2)
    s = train(PPOConfig(device="cpu", num_envs=16, num_steps=128, total_steps=300_000,
                        learning_rate=2.5e-3, log_every=10, quiet=True))
    assert s["solved"], f"did not reach 475 (final return {s['final_return']})"


def test_no_truncation_bootstrap_still_runs():
    s = train(PPOConfig(device="cpu", num_envs=8, num_steps=8, total_steps=8 * 8 * 2,
                        bootstrap_truncation=False, quiet=True, stop_on_solve=False))
    assert s["iters"] == 2
