"""GAE against a plain-Python reference, including truncation bootstrapping."""
import torch

from warpenv.rl.gae import build_next_values, compute_gae


def reference_gae(r, v, nv, d, gamma, lam):
    T, E = r.shape
    adv = torch.zeros(T, E, dtype=torch.float64)
    for e in range(E):
        last = 0.0
        for t in reversed(range(T)):
            delta = r[t, e] + gamma * nv[t, e] - v[t, e]
            last = delta + gamma * lam * (0.0 if d[t, e] else 1.0) * last
            adv[t, e] = last
    return adv


def test_gae_matches_reference():
    g = torch.Generator().manual_seed(0)
    T, E = 37, 11
    r = torch.randn(T, E, generator=g, dtype=torch.float64)
    v = torch.randn(T, E, generator=g, dtype=torch.float64)
    nv = torch.randn(T, E, generator=g, dtype=torch.float64)
    d = torch.rand(T, E, generator=g) < 0.1
    adv, ret = compute_gae(r, v, nv, d, 0.99, 0.95)
    torch.testing.assert_close(adv, reference_gae(r, v, nv, d, 0.99, 0.95))
    torch.testing.assert_close(ret, adv + v)


def test_next_values_handle_termination_and_truncation():
    T, E = 4, 3
    values = torch.arange(T * E, dtype=torch.float32).view(T, E) + 1
    last = torch.full((E,), 100.0)
    final = torch.full((T, E), -7.0)
    term = torch.zeros(T, E, dtype=torch.bool)
    trunc = torch.zeros(T, E, dtype=torch.bool)
    term[1, 0] = True
    trunc[2, 1] = True
    trunc[3, 2] = True  # truncated on the last step: must use final value, not V(obs_T)

    nv = build_next_values(values, last, final, term, trunc)
    assert nv[1, 0] == 0.0
    assert nv[2, 1] == -7.0
    assert nv[3, 2] == -7.0
    assert nv[0, 0] == values[1, 0] and nv[3, 0] == 100.0

    nv_nb = build_next_values(values, last, None, term, trunc)
    assert nv_nb[2, 1] == 0.0 and nv_nb[3, 2] == 0.0 and nv_nb[1, 0] == 0.0


def test_constant_reward_return_under_truncation():
    """Reward 1 per step, perfect critic V = 1/(1-gamma): advantages should be ~0 at a time limit."""
    gamma, T, E = 0.99, 8, 1
    vstar = 1.0 / (1.0 - gamma)
    r = torch.ones(T, E)
    v = torch.full((T, E), vstar)
    term = torch.zeros(T, E, dtype=torch.bool)
    trunc = torch.zeros(T, E, dtype=torch.bool)
    trunc[4] = True
    nv = build_next_values(v, torch.full((E,), vstar), torch.full((T, E), vstar), term, trunc)
    adv, _ = compute_gae(r, v, nv, term | trunc, gamma, 0.95)
    assert adv.abs().max() < 1e-4
    # Treating the time limit as termination would create a spurious negative advantage.
    nv_bad = build_next_values(v, torch.full((E,), vstar), None, term, trunc)
    adv_bad, _ = compute_gae(r, v, nv_bad, term | trunc, gamma, 0.95)
    assert adv_bad[4, 0] < -90
