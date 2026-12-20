"""Sampling matches the categorical distribution; nets produce the right shapes."""
import torch

from warpenv.rl.policy import CNNActorCritic, MLPActorCritic, log_prob_entropy, make_agent, sample


def test_gumbel_sampling_matches_softmax():
    torch.manual_seed(0)
    logits = torch.tensor([[2.0, 0.0, -1.0]]).expand(200_000, 3)
    actions, logp = sample(logits)
    freq = torch.bincount(actions, minlength=3).float() / actions.numel()
    torch.testing.assert_close(freq, torch.softmax(logits[0], -1), atol=5e-3, rtol=0)
    torch.testing.assert_close(logp, torch.log_softmax(logits, -1)[torch.arange(len(actions)), actions])


def test_log_prob_entropy_matches_torch_categorical():
    torch.manual_seed(1)
    logits = torch.randn(64, 5)
    actions = torch.randint(0, 5, (64,))
    logp, ent = log_prob_entropy(logits, actions)
    dist = torch.distributions.Categorical(logits=logits)
    torch.testing.assert_close(logp, dist.log_prob(actions))
    torch.testing.assert_close(ent, dist.entropy())


def test_agent_shapes():
    mlp = make_agent((4,), 2)
    assert isinstance(mlp, MLPActorCritic)
    logits, v = mlp(torch.zeros(8, 4))
    assert logits.shape == (8, 2) and v.shape == (8,) and mlp.value(torch.zeros(8, 4)).shape == (8,)
    cnn = make_agent((3, 10, 10), 3)
    assert isinstance(cnn, CNNActorCritic)
    logits, v = cnn(torch.zeros(8, 3, 10, 10))
    assert logits.shape == (8, 3) and v.shape == (8,)
