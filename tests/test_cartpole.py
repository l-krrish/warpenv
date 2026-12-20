"""CartPole correctness: dynamics match Gymnasium, auto-reset and truncation behave."""
import gymnasium as gym
import numpy as np
import pytest
import torch

from conftest import DEVICES
from warpenv import CartPole


@pytest.mark.parametrize("device", DEVICES)
def test_single_step_matches_gymnasium(device):
    """From 2000 random in-bounds states, one step must match gym to fp32 precision."""
    rng = np.random.default_rng(0)
    E = 2000
    states = np.column_stack([
        rng.uniform(-2.0, 2.0, E), rng.uniform(-2, 2, E),
        rng.uniform(-0.15, 0.15, E), rng.uniform(-2, 2, E),
    ]).astype(np.float32)
    actions = rng.integers(0, 2, E)

    env = CartPole(E, device=device)
    env.reset()
    env.set_state(torch.from_numpy(states))
    obs, rew, term, trunc, final = env.step(torch.from_numpy(actions))
    final = final.cpu().numpy()
    term = term.cpu().numpy()

    g = gym.make("CartPole-v1").unwrapped
    g.reset(seed=0)
    for i in range(E):
        g.state = states[i].astype(np.float64)
        g_obs, g_rew, g_term, _, _ = g.step(int(actions[i]))
        np.testing.assert_allclose(final[i], g_obs, rtol=1e-5, atol=1e-6)
        assert bool(term[i]) == g_term, f"env {i}: termination mismatch"
        assert g_rew == 1.0
    assert torch.all(rew == 1.0)


@pytest.mark.parametrize("device", DEVICES)
def test_trajectory_matches_gymnasium(device):
    """Roll 64 envs side by side with gym under shared random actions until each terminates."""
    E, T = 64, 200
    env = CartPole(E, device=device, seed=1)
    env.reset()
    gyms = [gym.make("CartPole-v1").unwrapped for _ in range(E)]
    start = env.obs.cpu().numpy().copy()
    for i, g in enumerate(gyms):
        g.reset(seed=i)
        g.state = start[i].astype(np.float64)
    alive = np.ones(E, dtype=bool)
    act_rng = np.random.default_rng(1)
    for t in range(T):
        actions = act_rng.integers(0, 2, E)
        _, _, term, _, final = env.step(torch.from_numpy(actions))
        term, final = term.cpu().numpy(), final.cpu().numpy()
        for i in np.flatnonzero(alive):
            g_obs, _, g_term, _, _ = gyms[i].step(int(actions[i]))
            # fp32 vs fp64 error grows along a trajectory; this bound holds well past
            # the typical episode length under random actions.
            np.testing.assert_allclose(final[i], g_obs, rtol=1e-3, atol=1e-4,
                                       err_msg=f"env {i} step {t}")
            assert bool(term[i]) == g_term
            if g_term:
                alive[i] = False
        if not alive.any():
            break
    assert not alive.any(), "every env should have terminated under random actions"


@pytest.mark.parametrize("device", DEVICES)
def test_auto_reset(device):
    E = 256
    env = CartPole(E, device=device, seed=2)
    env.reset()
    pushes = torch.ones(E, dtype=torch.long)  # always push right -> falls fast
    for _ in range(100):
        obs, _, term, trunc, final = env.step(pushes)
        done = (term | trunc).cpu()
        if done.any():
            o = obs.cpu()[done]
            assert torch.all(o.abs() <= 0.05), "post-reset obs must be in the reset range"
            assert torch.all(env.steps.cpu()[done] == 0)
            f = final.cpu()[done]
            out_x = f[:, 0].abs() > 2.4
            out_th = f[:, 2].abs() > 12 * 2 * np.pi / 360
            assert torch.all(out_x | out_th), "final_obs must be the terminal state"
    assert env.steps.max() < 100


@pytest.mark.parametrize("device", DEVICES)
def test_truncation_at_max_steps(device):
    E = 8
    env = CartPole(E, device=device, max_steps=500)
    env.reset()
    env.set_state(torch.zeros(E, 4), steps=torch.full((E,), 499, dtype=torch.int32))
    _, _, term, trunc, _ = env.step(torch.zeros(E, dtype=torch.long))
    assert not term.any()
    assert trunc.all()
    assert (env.steps == 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_seeding_is_deterministic(device):
    a = CartPole(128, device=device, seed=7)
    b = CartPole(128, device=device, seed=7)
    c = CartPole(128, device=device, seed=8)
    assert torch.equal(a.reset(), b.reset())
    assert not torch.equal(a.obs, c.reset())
    acts = torch.randint(0, 2, (50, 128), generator=torch.Generator().manual_seed(0))
    for t in range(50):
        a.step(acts[t]); b.step(acts[t])
        assert torch.equal(a.obs, b.obs)


@pytest.mark.cuda
def test_cpu_and_cuda_agree():
    """Same seed + same actions: CPU and GPU builds must produce near-identical rollouts.

    Not bit-exact: nvcc may contract a*b+c into FMA and uses its own sinf/cosf, so we
    compare per step from a shared state rather than over long chaotic rollouts.
    """
    E, T = 4096, 300
    cpu = CartPole(E, device="cpu", seed=3)
    gpu = CartPole(E, device="cuda", seed=3)
    assert torch.equal(cpu.reset(), gpu.reset().cpu())  # RNG streams are identical
    g = torch.Generator().manual_seed(0)
    for _ in range(T):
        acts = torch.randint(0, 2, (E,), generator=g)
        gpu.state.copy_(cpu.state)
        gpu.steps.copy_(cpu.steps)
        gpu.rng.copy_(cpu.rng)
        oc = [t.clone() for t in cpu.step(acts)]
        og = [t.cpu() for t in gpu.step(acts.cuda())]
        torch.testing.assert_close(og[4], oc[4], rtol=1e-5, atol=1e-6)  # final_obs
        assert torch.equal(og[2], oc[2]) and torch.equal(og[3], oc[3])
