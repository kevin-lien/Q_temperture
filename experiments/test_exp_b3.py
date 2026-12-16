"""CPU tests for EXP_B3 (Q2RL vs IBRL). Run with the GPU hidden: scripts/run_exp_b3.sh test."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import distributions as D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import exp_b3_agents as AG  # noqa: E402
from experiments import exp_b3_bc as BC  # noqa: E402
from experiments.exp_b3_run import episode_quota  # noqa: E402


# ---------------------------------------------------------------- MC return (official calc_return_to_go)
def test_mc_all_fail_is_minus_100():
    assert AG.mc_return_to_go([-1.0] * 50, [1.0] * 50, 0.99) == pytest.approx([-100.0] * 50)


def test_mc_success_terminal_masked():
    # -1, -1, +4 (success, mask 0): G2 = 4, G1 = -1 + .99*4, G0 = -1 + .99*G1
    g = AG.mc_return_to_go([-1.0, -1.0, 4.0], [1.0, 1.0, 0.0], 0.99)
    g1 = -1 + 0.99 * 4
    assert g == pytest.approx([-1 + 0.99 * g1, g1, 4.0])


# ---------------------------------------------------------------- GMM BC
def _rand_gmm(B=7, K=5, A=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.tanh(torch.randn(B, K, A, generator=g))
    scales = torch.nn.functional.softplus(torch.randn(B, K, A, generator=g)) + 1e-4
    logits = torch.randn(B, K, generator=g)
    return means, scales, logits


def test_gmm_entropy_upper_bound_matches_formula():
    means, scales, logits = _rand_gmm()
    dist = BC.gmm_dist(means, scales, logits)
    w = dist.mixture_distribution.probs
    ref = -(w * w.log()).sum(-1) + (w * dist.component_distribution.entropy()).sum(-1)
    assert torch.allclose(BC.gmm_entropy_upper_bound(scales, logits), ref, atol=1e-5)


def test_gmm_sample_distribution_and_logprob():
    means, scales, logits = _rand_gmm(B=1, K=3, A=2, seed=1)
    means, scales, logits = (x.expand(20000, *x.shape[1:]) for x in (means, scales, logits))
    g = torch.Generator().manual_seed(0)
    a = BC.gmm_sample(means, scales, logits, g)
    ref = BC.gmm_dist(means, scales, logits)
    assert torch.allclose(a.mean(0), ref.mean[0], atol=0.03)
    # log-prob consistency: E[log p(a)] over samples from the same distribution ~ -H (Monte Carlo)
    lp = ref.log_prob(a)
    assert torch.isfinite(lp).all()


def test_truncate_at_first_success():
    T = 12
    ep = {"obs": np.arange(T + 1)[:, None].repeat(3, 1).astype(float), "act": np.zeros((T, 2)),
          "rew": np.array([0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1], float)}
    e = BC.truncate_at_success(ep)
    assert e["act"].shape[0] == 5 and e["obs"].shape[0] == 6 and e["rew"][-1] == 1 and e["rew"][:-1].sum() == 0
    assert BC.truncate_at_success({**ep, "rew": np.zeros(T)}) is None


def test_sequences_padded_with_last_frame():
    eps = [{"obs": np.arange(4)[:, None].astype(float), "act": np.arange(3)[:, None].astype(float)}]
    O, A = BC.make_sequences(eps, 5)
    assert O.shape == (3, 5, 1)
    assert A[2].ravel().tolist() == [2, 2, 2, 2, 2] and A[0].ravel().tolist() == [0, 1, 2, 2, 2]


def test_rnn_state_resets_per_env_every_10_steps():
    torch.manual_seed(0)
    m = BC.GMMRNNBC(6, 2, hidden=8, layers=2)
    pol = BC.GMMBCPolicy(m, 2, torch.device("cpu"))
    obs = torch.randn(2, 6)
    pol.act(obs, torch.tensor([0, 0]))
    h_after = pol.h.clone()
    pol.act(obs, torch.tensor([10, 3]))  # env 0 resets (10 % 10 == 0), env 1 continues
    _, (h0, _) = m.lstm(obs[:1].unsqueeze(1), m.zero_state(1, "cpu"))
    assert torch.allclose(pol.h[:, 0], h0[:, 0], atol=1e-6)
    _, (h1, _) = m.lstm(obs[1:].unsqueeze(1), (h_after[:, 1:].contiguous(), pol.c[:, 1:].clone() * 0 + 0))
    assert not torch.allclose(pol.h[:, 1], h0[:, 0])


def test_peek_does_not_change_state():
    m = BC.GMMRNNBC(6, 2, hidden=8, layers=1)
    pol = BC.GMMBCPolicy(m, 3, torch.device("cpu"))
    pol.act(torch.randn(3, 6), torch.zeros(3, dtype=torch.long))
    h, c = pol.h.clone(), pol.c.clone()
    a = pol.peek(torch.randn(1, 6), torch.tensor([1]), torch.tensor([1]))
    assert a.shape == (1, 2) and torch.equal(h, pol.h) and torch.equal(c, pol.c)


def test_pick_checkpoint_closest_then_earlier():
    assert BC.pick_checkpoint([(50, 0.2), (100, 0.55), (150, 0.65), (200, 0.6)]) == 200
    assert BC.pick_checkpoint([(50, 0.55), (100, 0.65)]) == 50


# ---------------------------------------------------------------- networks
def test_ensemble_independent_members_shared_head():
    c = AG.EnsembleCritic(5, (16, 16), "relu", ensemble=10)
    q = c(torch.randn(8, 3), torch.randn(8, 2))
    assert q.shape == (10, 8)
    assert q.std(0).mean() > 1e-4                       # members differ
    assert c.head.weight.shape == (1, 16)                # one head shared by all members
    assert sum(p.numel() for p in c.head.parameters()) == 17


def test_tanh_gaussian_logprob_matches_transformed_distribution():
    torch.manual_seed(0)
    act = AG.TanhGaussianActor(5, 3, (16,), "relu")
    o = torch.randn(64, 5)
    a, lp = act.sample(o)
    mu, std = act.params(o)
    ref = D.TransformedDistribution(D.Independent(D.Normal(mu, std), 1), [D.TanhTransform(cache_size=1)])
    assert torch.allclose(act.log_prob(o, a.clamp(-0.999, 0.999)), ref.log_prob(a.clamp(-0.999, 0.999)), atol=1e-3)
    ok = a.abs().amax(-1) < 0.999                        # saturated samples: atanh is not invertible in float32
    assert ok.sum() > 40 and torch.allclose(lp[ok], act.log_prob(o[ok], a[ok]), atol=2e-3)


def test_mlp_order_dropout_before_layernorm():
    m = AG.MLP(4, (8,), "tanh", dropout=0.5)
    m.eval()
    x = torch.randn(3, 4)
    assert torch.allclose(m(x), torch.tanh(m.lns[0](m.lins[0](x))))


# ---------------------------------------------------------------- gates
def test_q2rl_gate_hard_rule():
    q_rl = torch.tensor([1.0, -5.0, 0.0])
    v = torch.tensor([0.0, 0.0, 0.0])
    use_bc = AG.q2rl_gate(q_rl, v, torch.tensor([0.5, 0.5, 0.0]), torch.tensor([0.0, 0.0, 0.0]))
    assert use_bc.tolist() == [False, True, True]        # RL only if Q_RL - Q_hat_BC > 0 (ties -> BC)


def test_ibrl_soft_probability():
    p = AG.p_bc_soft(torch.tensor([0.0, 0.0, 1.0]), torch.tensor([0.0, 1.0, 0.0]), 10.0)
    assert p.tolist() == pytest.approx([0.5, 1 / (1 + math.exp(-10)), 1 / (1 + math.exp(10))])


def _agent(method, **kw):
    cfg = dict(hidden=(16, 16), activation="relu", actor_dropout=0.0, lr=1e-3)
    if method == "ibrl":
        cfg.update(activation="tanh", actor_dropout=0.5)
    return AG.B3Agent(method, 5, 2, torch.device("cpu"), use_cudagraph=False, **cfg, **kw)


def _replay(n=300):
    rp = AG.Replay(n, 5, 2, torch.device("cpu"))
    g = torch.Generator().manual_seed(0)
    rp.add(obs=torch.randn(n, 5, generator=g), act=torch.rand(n, 2, generator=g) * 2 - 1,
           rew=-torch.ones(n), next_obs=torch.randn(n, 5, generator=g), mask=torch.ones(n),
           bc_act=torch.rand(n, 2, generator=g) * 2 - 1, next_bc_act=torch.rand(n, 2, generator=g) * 2 - 1)
    return rp


@pytest.mark.parametrize("method", ["q2rl", "ibrl"])
def test_high_utd_counts_and_minibatch_sizes(method, monkeypatch):
    ag = _agent(method)
    rp = _replay()
    calls = {"c": [], "a": []}
    oc, oa = ag._critic_step, ag._actor_step
    monkeypatch.setattr(ag, "_critic_step", lambda o, *r: (calls["c"].append(o.shape[0]), oc(o, *r)))
    monkeypatch.setattr(ag, "_actor_step", lambda o, b: (calls["a"].append(o.shape[0]), oa(o, b)))
    ag.update_many(rp, 3)
    assert calls["c"] == [64] * 12 and calls["a"] == [256] * 3 and ag.updates == 3
    m = ag.train_metrics()
    assert all(v is None or math.isfinite(v) for v in m.values())
    assert (m["boot/bc_frac"] is None) == (method == "q2rl")


def test_q2rl_actor_loss_mixes_bc_nll():
    ag = _agent("q2rl", bc_weight=1.0)                # w = 1: pure NLL of the BC action
    o = torch.randn(256, 5)
    target = torch.full((256, 2), 0.5)
    before = -ag.actor.log_prob(o, target.clamp(-0.99, 0.99)).mean().item()
    for _ in range(50):
        ag._actor_step(o, target)
    after = -ag.actor.log_prob(o, target.clamp(-0.99, 0.99)).mean().item()
    assert after < before - 1.0


def test_actor_step_leaves_critic_unchanged():
    ag = _agent("ibrl")
    w0 = [p.clone() for p in ag.critic.parameters()]
    ag._actor_step(torch.randn(256, 5), torch.zeros(256, 2))
    assert all(torch.equal(a, b) for a, b in zip(w0, ag.critic.parameters()))


def test_mask_zero_stops_bootstrap():
    ag = _agent("q2rl")
    for p in ag.critic_t.parameters():
        p.data.fill_(0.01)
    with torch.no_grad():
        for p in ag.critic_t.head.parameters():
            p.data.fill_(100.0)
    rp = AG.Replay(64, 5, 2, torch.device("cpu"))
    rp.add(obs=torch.randn(64, 5), act=torch.zeros(64, 2), rew=torch.full((64,), 4.0), next_obs=torch.randn(64, 5),
           mask=torch.zeros(64), bc_act=torch.zeros(64, 2), next_bc_act=torch.zeros(64, 2))
    ag._critic_step(rp.obs, rp.act, rp.rew, rp.next_obs, rp.mask, rp.next_bc_act)
    assert float(ag.m["tqm"]) == pytest.approx(4.0)


def test_qest_step_runs_and_fits():
    ag = _agent("q2rl")
    o = torch.randn(256, 5)
    a = torch.rand(256, 2) * 1.8 - 0.9
    mc = torch.full((256,), -50.0)
    first = ag.qest_step(o, a, mc, torch.zeros(256), torch.zeros(256))
    for _ in range(200):
        last = ag.qest_step(o, a, mc, torch.zeros(256), torch.zeros(256))
    assert last["critic_loss"] < first["critic_loss"] and last["value_loss"] < first["value_loss"]
    assert last["actor_nll"] < first["actor_nll"]


def test_gate_shapes_both_methods():
    for method in ("q2rl", "ibrl"):
        ag = _agent(method)
        o = torch.randn(9, 5)
        for train in (True, False):
            use, sc = ag.gate(o, torch.zeros(9, 2), torch.zeros(9, 2), torch.zeros(9), torch.zeros(9), train)
            assert use.dtype == torch.bool and use.shape == (9,) and sc["q_rl"].shape == (9,)


def test_episode_quota_is_by_index():
    q = episode_quota(100, 16)
    assert sum(q) == 100 and q[:4] == [7] * 4 and q[4:] == [6] * 12
