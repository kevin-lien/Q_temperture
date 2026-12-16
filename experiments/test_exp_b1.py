import pytest
import torch
from experiments.maniskill_core import Actor, TD3Agent, GPUReplayBuffer


def make(mode):
    torch.manual_seed(11)
    return TD3Agent(3, 2, torch.device("cpu"), hidden_dims=(16, 16),
                    bootstrap_rule="hard", boot_teacher=Actor(3, 2, (16,)),
                    b1_mode=mode)


def test_targets_share_noise_and_mask_but_student_cannot_pick_teacher():
    a = make("dual")
    inputs = []
    def value(obs, act):
        inputs.append(act.clone())
        return torch.full((2,), float(len(inputs)))
    a.independent.target.min_q = value
    a.critic_target.min_q = value
    with torch.no_grad():
        y = a._td_target(torch.zeros(2, 2), torch.ones(2), torch.zeros(2, 3), torch.tensor([1., 0.]))
    assert len(inputs) == 3
    torch.testing.assert_close(inputs[0], inputs[1])
    torch.testing.assert_close(a._student_target, torch.tensor([1.9, 1.]))
    torch.testing.assert_close(y, torch.tensor([3.7, 1.]))


def test_blend_in_place():
    a = make("dual")
    obs, act = torch.rand(8, 3), torch.rand(8, 2)
    a.independent.online.q1 = lambda o, x: x[:, 0] * 2
    a.critic.q1 = lambda o, x: x[:, 0]
    ptr = a.independent.alpha.data_ptr()
    a.independent.probe(1.)
    a.independent.probe(0.)
    assert a.independent.alpha.data_ptr() == ptr
    torch.testing.assert_close(a._actor_q(obs, act), 1.16 * act[:, 0])


@pytest.mark.parametrize("log_grads", [False, True])
def test_shadow_matches_baseline_and_independent_updates(log_grads):
    a, b = make(None), make("shadow")
    r = GPUReplayBuffer(32, 3, 2, torch.device("cpu"))
    r.add_batch(torch.randn(32, 3), torch.rand(32, 2), torch.ones(32),
                torch.randn(32, 3), torch.ones(32))
    old = [p.clone() for p in b.independent.target.parameters()]
    for agent in (a, b):
        torch.manual_seed(42)
        agent.update_many(r, 6, 8, True, log_grads)
    assert b.independent.probe(1.)["b1/next_alpha"] == 0
    assert b.independent.updates == 6
    assert any(not torch.equal(x, y) for x, y in zip(old, b.independent.target.parameters()))
    for m, n in [(a.actor, b.actor), (a.critic, b.critic)]:
        for x, y in zip(m.parameters(), n.parameters()):
            torch.testing.assert_close(x, y)


def test_nonzero_alpha_changes_policy_and_not_assisted_target():
    shadow, dual = make("shadow"), make("dual")
    r = GPUReplayBuffer(32, 3, 2, torch.device("cpu"))
    r.add_batch(torch.randn(32, 3), torch.rand(32, 2), torch.ones(32),
                torch.randn(32, 3), torch.ones(32))
    for a in (shadow, dual):
        a.independent.probe(1.)
        torch.manual_seed(78)
        a.update_many(r, 2, 16)
    for x, y in zip(shadow.critic_target.parameters(), dual.critic_target.parameters()):
        torch.testing.assert_close(x, y)
    assert any(not torch.equal(x, y) for x, y in zip(shadow.actor.parameters(), dual.actor.parameters()))
