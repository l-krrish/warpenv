"""The Gymnasium baseline must present the same step semantics as warpenv."""
import numpy as np
import torch

from warpenv.rl.gym_adapter import GymNumpyCartPole


def test_same_step_autoreset_and_final_obs():
    E = 64
    env = GymNumpyCartPole(E, device="cpu", seed=0)
    obs = env.reset()
    assert obs.shape == (E, 4) and obs.abs().max() <= 0.05
    push = torch.ones(E, dtype=torch.long)
    saw_done = False
    for _ in range(60):
        obs, rew, term, trunc, final = env.step(push)
        assert torch.all(rew == 1.0), "no zero-reward 'reset' steps should leak through"
        done = term | trunc
        if done.any():
            saw_done = True
            assert torch.all(obs[done].abs() <= 0.05), "obs must already be the new episode"
            f = final[done]
            assert torch.all((f[:, 0].abs() > 2.4) | (f[:, 2].abs() > 12 * 2 * np.pi / 360))
            assert torch.all(torch.from_numpy(env.inner.steps)[done] == 0)
    assert saw_done


def test_truncation_at_500():
    env = GymNumpyCartPole(4, device="cpu", seed=0, max_steps=500)
    env.reset()
    env.inner.state[:] = 0.0
    env.inner.steps[:] = 499
    alternate = torch.tensor([0, 1, 0, 1])
    _, _, term, trunc, _ = env.step(alternate)
    assert trunc.all() and not term.any()
    assert (env.inner.steps == 0).all()
