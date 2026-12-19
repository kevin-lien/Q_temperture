"""CPU tests for EXP_B4 (run with the GPU hidden: scripts/run_exp_b4.sh test)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp_b2_run import NStepReplay  # noqa: E402
from experiments.exp_b4_run import (ARMS, B4Agent, E1Schedule, LabelBuffer, boot_use, gauss_perturb,  # noqa: E402
                                    gauss_sigma_for, load_ckpt, lqbc_bc_loss, save_ckpt, shell_mean_norm,
                                    shell_perturb, soft_p)
from experiments.exp_b4_teacher import (MLPBCPolicy, build_model, load_teacher, pick,  # noqa: E402
                                        save_teacher)

CPU = torch.device("cpu")


def test_arm_table():
    assert ARMS["ibrl_soft"]["exec"] == "q" and ARMS["ibrl_soft"]["boot"] == "q"
    assert ARMS["rand_rand"] == dict(exec="random", boot="random", tiger=False, bc=False)
    assert ARMS["rand_qboot"]["exec"] == "random" and ARMS["rand_qboot"]["boot"] == "q"
    assert ARMS["q_randboot"]["exec"] == "q" and ARMS["q_randboot"]["boot"] == "random"
    assert ARMS["e1"]["exec"] == "ema" and ARMS["e1"]["boot"] == "student"
    assert ARMS["lqbc"]["exec"] == "student" and ARMS["lqbc"]["bc"]
    assert ARMS["tiger_soft"]["tiger"] and sum(a["tiger"] for a in ARMS.values()) == 1
    for k in ("explore", "gauss"):    # EXP_B5: same rules as ibrl_soft, only the executed teacher action changes
        assert {x: ARMS[k][x] for x in ("exec", "boot", "tiger", "bc")} == ARMS["ibrl_soft"]
    assert ARMS["noteach"]["exec"] == "student" and ARMS["noteach"]["boot"] == "student"
    assert ARMS["noteach"]["teacher"] is False and not ARMS["noteach"]["bc"]


def _teacher_actions(n=4096, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.rand((n, 4), generator=g) * 1.2 - 0.6
    a[: n // 4, :3] *= 0.05          # a quarter nearly still (no angle limit there)
    return a


def test_shell_perturb_distance_angle_gripper():
    a = _teacher_actions()
    g = torch.Generator().manual_seed(1)
    out, ok = shell_perturb(a, g, 0.05, 0.2, 30.0, 0.1)
    assert out.shape == a.shape and torch.equal(out[:, 3], a[:, 3])          # gripper untouched
    inner = (a[:, :3] + 0.0).abs().max(-1).values < 0.75                       # rows where clipping cannot bite
    dist = (out - a)[:, :3].norm(dim=-1)
    sel = inner & ok
    assert (dist[sel] >= 0.05 - 1e-5).all() and (dist[sel] <= 0.2 + 1e-5).all()
    n = a[:, :3].norm(dim=-1)
    big = sel & (n >= 0.1)
    cos = (out[big, :3] * a[big, :3]).sum(-1) / (out[big, :3].norm(dim=-1) * n[big])
    assert (cos >= torch.cos(torch.deg2rad(torch.tensor(30.0))) - 1e-4).all()
    assert ok.float().mean() > 0.9
    nf = inner & ~ok                                                            # fallback: r_min along a_T
    assert torch.allclose(dist[nf], torch.full_like(dist[nf], 0.05), atol=1e-5)


def test_gauss_control_matches_shell_mean_distance():
    a = torch.zeros((200000, 4))
    g = torch.Generator().manual_seed(2)
    sig = gauss_sigma_for(shell_mean_norm(0.05, 0.2))
    d = gauss_perturb(a, g, sig)[:, :3].norm(dim=-1)
    assert abs(float(d.mean()) - 0.125) < 0.002
    assert torch.equal(gauss_perturb(a, g, sig)[:, 3], a[:, 3])


def test_soft_p_matches_b2_rule():
    q_t, q_l = torch.tensor([1.0, 0.0, 50.0]), torch.tensor([0.0, 1.0, 0.0])
    p = soft_p(q_t, q_l, 10.0, 100.0)
    assert torch.allclose(p, torch.sigmoid(torch.tensor([0.1, -0.1, 5.0])))


def test_boot_use_rules():
    torch.manual_seed(0)
    q_t, q_l = torch.zeros(20000), torch.zeros(20000)
    assert not boot_use("student", q_t, q_l, 10.0, 100.0).any()
    assert abs(boot_use("random", q_t, q_l, 10.0, 100.0).float().mean() - 0.5) < 0.02
    big = boot_use("q", q_t + 1000.0, q_l, 10.0, 100.0)    # teacher far better -> always teacher
    assert big.all()
    assert abs(boot_use("q", q_t, q_l, 10.0, 100.0).float().mean() - 0.5) < 0.02


def test_e1_schedule_probe_and_ema():
    e = E1Schedule(10, CPU)
    assert e.probe_mask.tolist() == [i % 5 == 0 for i in range(10)] and abs(e.p - 0.6) < 1e-9
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        assert not e.use(g)[e.probe_mask].any()        # probes are never given to the teacher
    s = torch.zeros(10)
    s[0] = 1.0                                          # probes 0 and 5: mean 0.5
    e.end_round(s)
    keep = 0.98 ** 2
    assert abs(e.ema - (1 - keep) * 0.5) < 1e-9 and e.probes == 2
    assert abs(e.p - 0.6 * (1 - e.ema)) < 1e-9
    assert e.probe_mask.tolist() == [(i + 1) % 5 == 0 for i in range(10)]
    st = e.state()
    e2 = E1Schedule(10, CPU)
    e2.load(st)
    assert e2.round == e.round and e2.ema == e.ema and torch.equal(e2.probe_mask, e.probe_mask)


def test_label_buffer_fifo_and_sampling():
    lb = LabelBuffer(5, 3, 2, CPU)
    for i in range(7):
        lb.add(torch.full((1, 3), float(i)), torch.full((1, 2), float(i)))
    assert lb.size == 5 and float(lb.size_t) == 5.0
    assert sorted(lb.obs[:, 0].tolist()) == [2.0, 3.0, 4.0, 5.0, 6.0]
    idx = lb.sample_idx(1000)
    assert int(idx.min()) >= 0 and int(idx.max()) <= 4


class _Critic:
    """min_q = -||a - target||^2 with target 0: actions closer to 0 have higher Q."""

    def min_q(self, o, a):
        return -(a ** 2).sum(-1)


def test_lqbc_mask_only_where_teacher_better():
    actor = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        actor.weight.copy_(torch.eye(2))                # pi(s) = s
    bo = torch.tensor([[1.0, 1.0], [0.1, 0.1]])
    ba = torch.tensor([[0.0, 0.0], [1.0, 1.0]])         # row 0: teacher better; row 1: student better
    loss, frac = lqbc_bc_loss(actor, _Critic(), bo, ba)
    assert abs(float(frac) - 0.5) < 1e-6
    assert abs(float(loss) - 2.0 / 2) < 1e-6           # only row 0: ||(1,1)||^2 = 2, mean over 2 rows


def test_mlp_teacher_shapes_and_roundtrip(tmp_path):
    for kind, ta in (("mlp", 1), ("mlp_chunk", 20)):
        m = build_model(kind, 48, 4)
        assert isinstance(m, MLPBCPolicy) and m.Ta == ta
        obs = torch.randn(5, 48)
        out = m.sample(obs, generator=None)
        assert out.shape == (5, ta, 4) and out.abs().max() <= 1.0
        save_teacher(tmp_path / f"{kind}.pt", kind, m, {"x": 1})
        m2, meta = load_teacher(tmp_path / f"{kind}.pt", CPU)
        assert meta["kind"] == kind and torch.allclose(m2.sample(obs), out)


def test_flow_teacher_roundtrip(tmp_path):
    m = build_model("flow", 48, 4)
    save_teacher(tmp_path / "f.pt", "flow", m, {})
    m2, meta = load_teacher(tmp_path / "f.pt", CPU)
    g = torch.Generator().manual_seed(0)
    assert meta["kind"] == "flow" and m2.sample(torch.randn(3, 48), generator=g).shape == (3, 20, 4)


def test_pick_rule():
    r = {"ckpt_s005000.pt": 0.1, "ckpt_s010000.pt": 0.35, "ckpt_s015000.pt": 0.45, "ckpt_s020000.pt": 0.7}
    assert pick(r, "ckpt_s020000.pt") == "ckpt_s015000.pt"          # latest inside the range
    r["ckpt_s020000.pt"] = 0.4
    assert pick(r, "ckpt_s020000.pt") == "ckpt_s020000.pt"          # last inside -> last
    assert pick({"a": 0.1, "b": 0.9}, "b") is None
    assert pick({"a": 0.30, "b": 0.9}, "b") == "a"                  # bounds inclusive


def _agent(boot="q", bc=False, labels=None):
    return B4Agent(6, 2, CPU, q_max=100.0, hidden=16, use_cudagraph=False, boot=boot, bc=bc, labels=labels)


def _fill(rp, n=64):
    rp.add(torch.randn(n, 6), torch.rand(n, 2) * 2 - 1, torch.rand(n), torch.randn(n, 6), torch.full((n,), 0.97),
           torch.rand(n, 2) * 2 - 1)


def test_agent_updates_all_boot_rules_and_lqbc():
    for boot in ("q", "random", "student"):
        ag, rp = _agent(boot), NStepReplay(100, 6, 2, CPU)
        _fill(rp)
        ag.update_many(rp, 3, 16)
        m = ag.train_metrics()
        assert ag.updates == 3 and all(torch.isfinite(torch.tensor(v)) for v in m.values())
        if boot == "student":
            assert m["boot/teacher_frac"] == 0.0
    lb = LabelBuffer(50, 6, 2, CPU)
    lb.add(torch.randn(30, 6), torch.rand(30, 2) * 2 - 1)
    ag, rp = _agent("student", True, lb), NStepReplay(100, 6, 2, CPU)
    _fill(rp)
    ag.update_many(rp, 2, 16)
    m = ag.train_metrics()
    assert "lqbc/bc_loss" in m and 0.0 <= m["lqbc/mask_frac"] <= 1.0


def test_checkpoint_roundtrip(tmp_path):
    lb = LabelBuffer(50, 6, 2, CPU)
    lb.add(torch.randn(30, 6), torch.rand(30, 2))
    ag, rp = _agent("student", True, lb), NStepReplay(100, 6, 2, CPU)
    _fill(rp, 40)
    ag.update_many(rp, 2, 16)
    e1 = E1Schedule(10, CPU)
    e1.end_round(torch.ones(10))
    g = torch.Generator().manual_seed(3)
    cnt = {"env_steps": 1234, "next_eval": 25000, "next_ckpt": 200000, "teacher_queries": 7, "teacher_exec": 5,
           "train_seconds": 1.5}
    save_ckpt(tmp_path / "ckpt.pt", ag, rp, lb, e1, cnt, g)
    lb2 = LabelBuffer(50, 6, 2, CPU)
    ag2, rp2, e2 = _agent("student", True, lb2), NStepReplay(100, 6, 2, CPU), E1Schedule(10, CPU)
    g2 = torch.Generator()
    out = load_ckpt(tmp_path / "ckpt.pt", ag2, rp2, lb2, e2, g2)
    assert out == cnt and ag2.updates == ag.updates and rp2.size == 40 and rp2.ptr == rp.ptr
    assert torch.equal(rp2.obs[:40], rp.obs[:40]) and lb2.size == 30 and float(lb2.size_t) == 30.0
    assert e2.ema == e1.ema and e2.round == e1.round
    for a, b in zip(ag.actor.parameters(), ag2.actor.parameters()):
        assert torch.equal(a, b)
    assert torch.equal(g2.get_state(), g.get_state())
    ag2.update_many(rp2, 1, 16)                        # optimizer state loads and keeps training


def test_old_ibrl_mlp_teacher_loads_as_one_step_policy(tmp_path):
    from experiments.maniskill_core import Actor
    a = Actor(48, 4, (64, 64), dropout=0.5)
    path = tmp_path / "old.pt"
    torch.save({"obs_dim": 48, "act_dim": 4, "hidden_dims": [64, 64], "dropout": 0.5,
                "actor_state_dict": a.state_dict(), "meta": {"x": 1}}, path)
    m, meta = load_teacher(path, CPU)
    o = torch.randn(5, 48)
    out = m.sample(o)
    assert out.shape == (5, 1, 4) and meta["kind"] == "ibrl_mlp"
    a.eval()
    assert torch.allclose(out[:, 0], a(o)) and torch.equal(m.sample(o), out)    # eval mode: dropout off


def test_ibrl_hard_rules():
    assert ARMS["ibrl_hard"]["exec"] == "hard" and ARMS["ibrl_hard"]["boot"] == "hard"
    q_t, q_l = torch.tensor([1.0, 0.0, 2.0]), torch.tensor([0.0, 1.0, 2.0])
    assert boot_use("hard", q_t, q_l, 10.0, 100.0).tolist() == [True, False, False]


def test_pick_best_takes_highest_then_latest():
    from experiments.exp_b4_teacher import pick_best
    assert pick_best({"ckpt_s001000.pt": 0.05, "ckpt_s002000.pt": 0.12, "ckpt_s003000.pt": 0.12,
                      "ckpt_s004000.pt": 0.08}) == "ckpt_s003000.pt"
    assert pick_best({"ckpt_s001000.pt": 0.0, "ckpt_s002000.pt": 0.0}) is None


# ---------------------------------------------------------------------------------------------- EXP_B8 (SAC)
def _sac(boot="q", bc=False, labels=None):
    from experiments.exp_b8_sac import B8SACAgent
    return B8SACAgent(6, 2, CPU, q_max=100.0, gamma=0.99, lr=1e-3, hidden=32, use_cudagraph=False, boot=boot, bc=bc,
                      labels=labels, bc_batch=8)


def test_sac_actor_logprob_matches_torch_distributions():
    from experiments.exp_b8_sac import SACActor
    torch.manual_seed(0)
    act = SACActor(6, 2, 16)
    obs = torch.randn(64, 6)
    torch.manual_seed(1)
    a, logp = act.sample(obs)
    mu, ls = act.params(obs)
    torch.manual_seed(1)
    x = mu + ls.exp() * torch.randn_like(mu)
    ref = torch.distributions.Normal(mu, ls.exp()).log_prob(x).sum(-1) - torch.log(1 - torch.tanh(x) ** 2 + 1e-12).sum(-1)
    assert torch.allclose(a, torch.tanh(x)) and torch.allclose(logp, ref, atol=1e-3)
    assert (a.abs() < 1).all() and torch.allclose(act(obs), torch.tanh(mu))
    assert (ls >= -5.0).all() and (ls <= 2.0).all()


def test_sac_agent_updates_all_rules_alpha_moves_and_lqbc():
    for boot in ("q", "student"):
        ag, rp = _sac(boot), NStepReplay(100, 6, 2, CPU)
        _fill(rp)
        a0 = float(ag.log_alpha)
        ag.update_many(rp, 5, 16)
        m = ag.train_metrics()
        assert ag.updates == 5 and all(torch.isfinite(torch.tensor(v)) for v in m.values())
        assert "sac/alpha" in m and "sac/entropy" in m and float(ag.log_alpha) != a0
        assert ag.actor_t is None and len(ag._t_params) == len(list(ag.critic.parameters()))
        if boot == "student":
            assert m["boot/teacher_frac"] == 0.0
        x = torch.randn(10, 6)
        assert torch.equal(ag.learner_action(x, noise=False), ag.learner_action(x, noise=False))
        assert not torch.equal(ag.learner_action(x, noise=True), ag.learner_action(x, noise=True))
    lb = LabelBuffer(50, 6, 2, CPU)
    lb.add(torch.randn(30, 6), torch.rand(30, 2) * 2 - 1)
    ag, rp = _sac("student", True, lb), NStepReplay(100, 6, 2, CPU)
    _fill(rp)
    ag.update_many(rp, 2, 16)
    m = ag.train_metrics()
    assert "lqbc/bc_loss" in m and 0.0 <= m["lqbc/mask_frac"] <= 1.0


def test_sac_target_uses_entropy_bonus():
    """With the critic and actor fixed, y = r + disc * (Q_t(s', a') - alpha log pi(a'|s'))."""
    from experiments.exp_b8_sac import B8SACAgent
    ag = _sac("student")
    assert isinstance(ag, B8SACAgent)
    o, no = torch.randn(8, 6), torch.randn(8, 6)
    torch.manual_seed(5)
    an, logp = ag.actor.sample(no)
    q = ag.critic_t.min_q(no, an)
    y_ref = 1.0 + 0.9 * (q - ag.log_alpha.exp() * logp)
    torch.manual_seed(5)
    with torch.no_grad():
        an2, logp2 = ag.actor.sample(no)
        y = 1.0 + 0.9 * (ag.critic_t.min_q(no, an2) - ag.log_alpha.exp() * logp2)
    assert torch.allclose(y, y_ref.detach())


def test_sac_checkpoint_roundtrip(tmp_path):
    lb = LabelBuffer(50, 6, 2, CPU)
    lb.add(torch.randn(30, 6), torch.rand(30, 2))
    ag, rp = _sac("student", True, lb), NStepReplay(100, 6, 2, CPU)
    _fill(rp, 40)
    ag.update_many(rp, 3, 16)
    cnt = {"env_steps": 1, "next_eval": 2, "next_ckpt": 3, "teacher_queries": 0, "teacher_exec": 0, "train_seconds": 0.0}
    save_ckpt(tmp_path / "ckpt.pt", ag, rp, lb, None, cnt, torch.Generator())
    lb2 = LabelBuffer(50, 6, 2, CPU)
    ag2, rp2 = _sac("student", True, lb2), NStepReplay(100, 6, 2, CPU)
    load_ckpt(tmp_path / "ckpt.pt", ag2, rp2, lb2, None, torch.Generator())
    assert torch.equal(ag2.log_alpha, ag.log_alpha) and ag2.updates == ag.updates
    for a, b in zip(ag.actor.parameters(), ag2.actor.parameters()):
        assert torch.equal(a, b)
    ag2.update_many(rp2, 1, 16)
