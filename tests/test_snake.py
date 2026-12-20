"""Snake correctness: invariants under random play plus hand-built scenarios."""
import pytest
import torch

from conftest import DEVICES
from warpenv import Snake

S = Snake  # scalar row indices live on the class


def check_invariants(env: Snake):
    E, N = env.num_envs, env.size
    C = N * N
    grid = env.grid.cpu().view(E, C).long()
    body = env.body.cpu().long()
    sc = env.scalars.cpu().long()
    obs = env.obs.cpu().view(E, 3, C)
    for i in range(E):
        L, hp, food = sc[S.LENGTH, i], sc[S.HEAD_PTR, i], sc[S.FOOD, i]
        cells = body[i, [(hp - k) % C for k in range(L)]]
        assert len(set(cells.tolist())) == L, f"env {i}: body overlaps itself"
        assert grid[i].sum() == L, f"env {i}: grid count {grid[i].sum()} != length {L}"
        assert torch.all(grid[i, cells] == 1)
        # consecutive body cells are 4-neighbours
        for a, b in zip(cells[:-1].tolist(), cells[1:].tolist()):
            assert abs(a // N - b // N) + abs(a % N - b % N) == 1, f"env {i}: broken body"
        if food >= 0:
            assert grid[i, food] == 0, f"env {i}: food on body"
            assert obs[i, 2, food] == 1 and obs[i, 2].sum() == 1
        assert obs[i, 1, cells[0]] == 1 and obs[i, 1].sum() == 1
        assert torch.equal(obs[i, 0], grid[i].float())


@pytest.mark.parametrize("device", DEVICES)
def test_reset_state(device):
    env = Snake(64, device=device, size=10)
    env.reset()
    assert torch.all(env.length == 3)
    check_invariants(env)


@pytest.mark.parametrize("device", DEVICES)
def test_invariants_under_random_play(device):
    env = Snake(128, device=device, size=8, seed=4)
    env.reset()
    g = torch.Generator().manual_seed(0)
    deaths = ate = 0
    for t in range(400):
        _, r, term, trunc, _ = env.step(torch.randint(0, 3, (128,), generator=g))
        deaths += int((r == -1).sum()); ate += int((r == 1).sum())
        assert torch.all(~(term & trunc))
        if t % 25 == 0:
            check_invariants(env)
    check_invariants(env)
    assert deaths > 0 and ate > 0


@pytest.mark.parametrize("device", DEVICES)
def test_wall_death(device):
    """Fresh snake: head at column N/2 heading right, so N - N/2 straight moves hit the wall."""
    N = 10
    env = Snake(4, device=device, size=N)
    env.reset()
    env.scalars[S.FOOD] = 0  # park food in the top-left corner, out of the way
    straight = torch.zeros(4, dtype=torch.long)
    for k in range(N - N // 2 - 1):
        _, r, term, _, _ = env.step(straight)
        assert not term.any() and torch.all(r == 0), f"died early at move {k}"
    _, r, term, _, _ = env.step(straight)
    assert term.all() and torch.all(r == -1)
    assert torch.all(env.length == 3)  # auto-reset


@pytest.mark.parametrize("device", DEVICES)
def test_eating_grows(device):
    N = 10
    env = Snake(4, device=device, size=N)
    env.reset()
    head = int(env.body[0, 2])
    env.scalars[S.FOOD] = head + 1  # food directly ahead
    _, r, term, _, _ = env.step(torch.zeros(4, dtype=torch.long))
    assert torch.all(r == 1) and not term.any()
    assert torch.all(env.length == 4)
    assert torch.all(env.scalars[S.HUNGER] == 0)
    check_invariants(env)


@pytest.mark.parametrize("device", DEVICES)
def test_moving_into_old_tail_is_legal(device):
    """A length-4 snake in a 2x2 loop chases its own tail forever without dying."""
    N = 6
    env = Snake(1, device=device, size=N, max_steps=10_000, hunger_limit=10_000)
    env.reset()
    loop = [2 * N + 2, 2 * N + 3, 3 * N + 3, 3 * N + 2]  # tail -> head, clockwise
    env.grid.zero_()
    env.body.zero_()
    for k, c in enumerate(loop):
        env.body[0, k] = c
        env.grid.view(1, -1)[0, c] = 1
    env.scalars[S.HEAD_PTR] = 3
    env.scalars[S.LENGTH] = 4
    env.scalars[S.DIR] = 3  # head at (3,2) moving left would leave; turn right -> up
    env.scalars[S.FOOD] = 0
    right = torch.full((1,), 2, dtype=torch.long)
    for _ in range(20):
        _, r, term, trunc, _ = env.step(right)
        assert not term.any() and r.item() == 0
    assert env.length.item() == 4


@pytest.mark.parametrize("device", DEVICES)
def test_hunger_truncation(device):
    env = Snake(2, device=device, size=10, hunger_limit=3)
    env.reset()
    env.scalars[S.FOOD] = 0
    left_right = [torch.full((2,), a, dtype=torch.long) for a in (1, 2, 2)]
    outs = [tuple(t.clone() for t in env.step(a)[1:4]) for a in left_right]
    assert not outs[1][2].any()
    assert outs[2][2].all() and not outs[2][1].any()  # truncated, not terminated


@pytest.mark.cuda
def test_cpu_and_cuda_agree():
    """Snake is integer-only, so CPU and GPU must match bit for bit."""
    E, T = 2048, 500
    cpu = Snake(E, device="cpu", size=10, seed=5)
    gpu = Snake(E, device="cuda", size=10, seed=5)
    assert torch.equal(cpu.reset(), gpu.reset().cpu())
    g = torch.Generator().manual_seed(1)
    for _ in range(T):
        a = torch.randint(0, 3, (E,), generator=g)
        oc = cpu.step(a)
        og = gpu.step(a.cuda())
        for x, y in zip(oc[:4], og[:4]):
            assert torch.equal(x, y.cpu())
    assert torch.equal(cpu.grid, gpu.grid.cpu())
    assert torch.equal(cpu.scalars, gpu.scalars.cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_split_obs_matches_fused(device):
    """The coalesced split-obs kernel must produce bit-identical obs and final_obs."""
    E, T = 512, 300
    fused = Snake(E, device=device, size=10, seed=9, obs_mode="fused")
    split = Snake(E, device=device, size=10, seed=9, obs_mode="split")
    assert torch.equal(fused.reset(), split.reset())
    g = torch.Generator().manual_seed(2)
    for _ in range(T):
        a = torch.randint(0, 3, (E,), generator=g).to(device)
        of = [x.clone() for x in fused.step(a)]
        os_ = split.step(a)
        for x, y in zip(of[:4], os_[:4]):
            assert torch.equal(x, y)
        done = of[2] | of[3]
        assert torch.equal(of[4][done], os_[4][done])
    check_invariants(split)


def test_bad_obs_mode():
    with pytest.raises(ValueError):
        Snake(4, device="cpu", obs_mode="nope")
