"""Unit tests for ManiSkill3 StackCube-v1 Experiment 2 core logic (CPU-safe, no GPU required)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import (
    ActionSelector,
    Actor,
    FrozenTeacher,
    GPULabelBuffer,
    GPUReplayBuffer,
    TD3Agent,
    TwinCritic,
    save_teacher_checkpoint,
)


def test_replay_and_label_buffer_wraparound() -> None:
    dev = torch.device("cpu")
    rb = GPUReplayBuffer(capacity=10, obs_dim=4, act_dim=2, device=dev)
    for i in range(4):
        v = torch.full((4, 4), float(i))
        a = torch.full((4, 2), float(i))
        r = torch.full((4,), float(i))
        m = torch.ones((4,))
        rb.add_batch(v, a, r, v + 1.0, m)
    assert rb.size == 10
    assert rb.ptr == 6
    batch = rb.sample(8)
    assert batch["obs"].shape == (8, 4)
    assert batch["act"].shape == (8, 2)
    assert torch.allclose(batch["next_obs"] - batch["obs"], torch.ones_like(batch["obs"]))

    lb = GPULabelBuffer(capacity=10, obs_dim=4, act_dim=2, device=dev, seed=0)
    for i in range(4):
        lb.add_batch(torch.full((4, 4), float(i)), torch.full((4, 2), float(i)))
    assert lb.size == 10
    s, a = lb.sample(5)
    assert s.shape == (5, 4) and a.shape == (5, 2)


def test_selector_modes_and_isolated_rng() -> None:
    dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        tpath = Path(tmp) / "teacher.pt"
        t_actor = Actor(obs_dim=6, act_dim=4, hidden_dims=(16, 16))
        with torch.no_grad():
            for p in t_actor.parameters():
                p.zero_()
            t_actor.net[-1].bias.fill_(10.0)  # tanh(10) ~ +1.0
        save_teacher_checkpoint(tpath, t_actor, {"control_mode": "pd_ee_delta_pos"})
        teacher = FrozenTeacher(tpath, device=dev)

        critic = TwinCritic(obs_dim=6, act_dim=4, hidden_dims=(16, 16), layer_norm=False)
        # Make critic score actions near +1 much higher than actions near -1.
        with torch.no_grad():
            for net in (critic.q1_net, critic.q2_net):
                for p in net.parameters():
                    p.zero_()
                net[0].weight[:, 6:] = 1.0  # sum of action components -> positive for +1, 0 after ReLU for -1
                net[2].weight.fill_(1.0)
                net[4].weight.fill_(0.01)

        obs = torch.zeros((200, 6))
        learner_act = torch.full((200, 4), -1.0)

        # Hard: teacher (+1) has strictly higher min_q than learner (-1) -> 100% teacher
        sel_hard = ActionSelector("hard", teacher=teacher, seed=0, device=dev)
        chosen = sel_hard.choose(critic, obs, learner_act)
        assert torch.allclose(chosen, torch.ones_like(chosen), atol=1e-3)
        assert sel_hard.metrics()["exec/teacher_fraction"] == 1.0

        # Random 0.3: ~30% teacher
        sel_r30 = ActionSelector("random", teacher=teacher, seed=0, probability=0.3, device=dev)
        big_obs = torch.zeros((4000, 6))
        big_l = torch.full((4000, 4), -1.0)
        sel_r30.choose(critic, big_obs, big_l)
        frac = sel_r30.metrics()["exec/teacher_fraction"]
        assert 0.26 <= frac <= 0.34, f"Expected ~0.30, got {frac}"

        # Soft T=0.2 with huge positive gap -> near 100% teacher
        sel_soft = ActionSelector("soft", teacher=teacher, seed=0, temperature=0.2, device=dev)
        sel_soft.choose(critic, obs, learner_act)
        assert sel_soft.metrics()["exec/teacher_fraction"] > 0.95

        # Live Q-filter BC mode: mode=learner + labels -> executes learner (0% teacher) but fills LabelBuffer!
        lb = GPULabelBuffer(capacity=500, obs_dim=6, act_dim=4, device=dev, seed=0)
        sel_bc = ActionSelector("learner", teacher=teacher, seed=0, labels=lb, device=dev)
        chosen_bc = sel_bc.choose(critic, obs, learner_act)
        assert torch.allclose(chosen_bc, learner_act)
        assert sel_bc.metrics()["exec/teacher_fraction"] == 0.0
        assert lb.size == 200


def test_td3_agent_with_and_without_live_qfilter_bc() -> None:
    dev = torch.device("cpu")
    rb = GPUReplayBuffer(capacity=200, obs_dim=6, act_dim=4, device=dev)
    rb.add_batch(
        torch.randn(100, 6),
        torch.randn(100, 4).clamp(-1, 1),
        torch.rand(100),
        torch.randn(100, 6),
        torch.ones(100),
    )

    # Pure execution arm (lambda2 = 0, no labels)
    a_exec = TD3Agent(obs_dim=6, act_dim=4, device=dev, hidden_dims=(16, 16), lambda1=1.0, lambda2=0.0)
    m = a_exec.update(rb, batch_size=32, collect_metrics=True, log_grads=True)
    m = a_exec.update(rb, batch_size=32, collect_metrics=True, log_grads=True)
    assert m["train/bc_loss"] == 0.0
    assert m["train/actor_bc_grad_norm"] == 0.0
    assert m["train/actor_rl_grad_norm"] > 0.0

    # Live Q-filter BC arm (lambda2 = 1.0, with labels)
    lb = GPULabelBuffer(capacity=200, obs_dim=6, act_dim=4, device=dev, seed=0)
    lb.add_batch(torch.randn(100, 6), torch.randn(100, 4).clamp(-1, 1))
    a_bc = TD3Agent(
        obs_dim=6,
        act_dim=4,
        device=dev,
        hidden_dims=(16, 16),
        lambda1=1.0,
        lambda2=1.0,
        bc_batch_size=32,
        live_labels=lb,
    )
    a_bc.update(rb, batch_size=32, collect_metrics=False, log_grads=False)
    m_bc = a_bc.update(rb, batch_size=32, collect_metrics=True, log_grads=True)
    assert "train/accepted_demo_fraction" in m_bc
    assert "train/actor_bc_grad_norm" in m_bc
    assert np.isfinite(m_bc["train/actor_loss"])


# ---------------------------------------------------------------- IBRL / RLPD / EMA comparison
def _plus_one_teacher(tmp: str) -> FrozenTeacher:
    t_actor = Actor(obs_dim=6, act_dim=4, hidden_dims=(16, 16))
    with torch.no_grad():
        for p in t_actor.parameters():
            p.zero_()
        t_actor.net[-1].bias.fill_(10.0)  # tanh(10) ~ +1
    path = Path(tmp) / "teacher.pt"
    save_teacher_checkpoint(path, t_actor, {"control_mode": "pd_ee_delta_pos"})
    return FrozenTeacher(path, device=torch.device("cpu"))


def _prefer_plus_one(critic: TwinCritic) -> None:
    """Q grows with the sum of the action components (no LayerNorm): +1 actions beat 0 / -1."""
    with torch.no_grad():
        for net in (critic.q1_net, critic.q2_net):
            for p in net.parameters():
                p.zero_()
            net[0].weight[:, 6:] = 1.0
            net[2].weight.fill_(1.0)
            net[4].weight.fill_(0.01)


def test_ema_probe_rounds_and_schedule() -> None:
    from experiments.maniskill_core import ema_factor

    dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        teacher = _plus_one_teacher(tmp)
        critic = TwinCritic(obs_dim=6, act_dim=4, hidden_dims=(16, 16), layer_norm=False)
        n = 10
        sel = ActionSelector("ema", teacher=teacher, seed=0, device=dev, num_envs=n, probe_every=5,
                             ema_alpha=0.02, p0=0.6, ema_form="linear")
        # Round 0: probes are envs with i % 5 == 0; p = 0.6 * (1 - 0)
        assert sel.probe_mask.nonzero().flatten().tolist() == [0, 5]
        assert abs(sel.p - 0.6) < 1e-12
        obs, learner = torch.zeros((n, 6)), torch.full((n, 4), -1.0)
        used = torch.zeros(n)
        for _ in range(2000):
            out = sel.choose(critic, obs, learner)
            used += (out[:, 0] > 0).float()
        assert used[0] == 0 and used[5] == 0, "probe envs must never run the teacher"
        frac_nonprobe = used[[1, 2, 3, 4, 6, 7, 8, 9]].mean().item() / 2000
        assert 0.57 <= frac_nonprobe <= 0.63, frac_nonprobe
        m = sel.metrics()
        # lazy queries: only executed teacher steps count; no eager queries
        assert teacher.queries == 0
        assert m["exec/teacher_queries"] == m["exec/teacher_steps_total"] == used.sum().item()

        # End of round 0: both probes succeed -> s = 1 - 0.98^2, round 1 probes are (i + 1) % 5 == 0
        success = torch.zeros(n)
        success[[0, 5]] = 1.0
        success[[1, 2]] = 1.0  # non-probe successes are ignored
        sel.end_round(success)
        expected = 1.0 - 0.98 ** 2
        assert abs(sel.success_ema - expected) < 1e-9 and sel.probes == 2 and sel.round == 1
        assert sel.probe_mask.nonzero().flatten().tolist() == [4, 9]
        assert abs(sel.p - 0.6 * (1.0 - expected)) < 1e-9
        # Closed form == K sequential per-probe updates when all probes have the same outcome
        s_seq = 0.0
        for _ in range(2):
            s_seq = 0.98 * s_seq + 0.02 * 1.0
        assert abs(s_seq - expected) < 1e-12
        m = sel.metrics()
        assert m["exec/probe_episodes"] == 2.0 and abs(m["exec/p"] - sel.p) < 1e-12

    assert ema_factor("square", 0.5) == 0.25
    assert ema_factor("teacher", 0.2, 0.4) == 0.5 and ema_factor("teacher", 0.6, 0.4) == 0.0
    try:
        ActionSelector("ema", teacher=teacher, device=dev, num_envs=4, ema_form="teacher")
        raise AssertionError("ema_form teacher without teacher_success must fail")
    except ValueError:
        pass


def test_bootstrap_rules_in_td_target() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        teacher = _plus_one_teacher(tmp)
        b = 64
        obs, nxt = torch.zeros((b, 6)), torch.zeros((b, 6))
        act, rew, mask = torch.zeros((b, 4)), torch.full((b,), 0.5), torch.ones(b)

        def agent(rule, **kw):
            a = TD3Agent(obs_dim=6, act_dim=4, device=dev, hidden_dims=(16, 16), critic_layer_norm=False,
                         policy_noise=0.0, bootstrap_rule=rule, boot_teacher=None if rule == "none" else teacher.actor, **kw)
            _prefer_plus_one(a.critic_target)
            with torch.no_grad():
                for p in a.actor_target.parameters():
                    p.zero_()  # target actor proposes 0, teacher proposes +1 -> teacher has the higher Q
            return a

        base = agent("none")
        q_l = base.critic_target.min_q(nxt, torch.zeros((b, 4)))
        q_t = base.critic_target.min_q(nxt, torch.ones((b, 4)))
        assert (q_t > q_l).all()
        with torch.no_grad():
            t_none = base._td_target(act, rew, nxt, mask)
            assert torch.allclose(t_none, rew + 0.9 * q_l, atol=1e-5)

            hard = agent("hard")
            assert torch.allclose(hard._td_target(act, rew, nxt, mask), rew + 0.9 * q_t, atol=1e-5)
            assert hard.boot_metrics()["exec/boot_teacher_fraction"] == 1.0

            soft = agent("soft", boot_temperature=1e-4)  # huge positive gap / tiny T -> always teacher
            assert torch.allclose(soft._td_target(act, rew, nxt, mask), rew + 0.9 * q_t, atol=1e-5)

            bern = agent("bernoulli")
            bern.set_boot_p(0.0)
            assert torch.allclose(bern._td_target(act, rew, nxt, mask), t_none, atol=1e-6)
            m0 = bern.boot_metrics()
            assert m0["exec/boot_teacher_fraction"] == 0.0 and m0["exec/teacher_boot_queries"] == 0.0
            bern.set_boot_p(1.0)
            assert torch.allclose(bern._td_target(act, rew, nxt, mask), rew + 0.9 * q_t, atol=1e-5)
            bern.set_boot_p(0.5)
            for _ in range(50):
                bern._td_target(act, rew, nxt, mask)
            frac = bern.boot_metrics()["exec/boot_teacher_fraction"]
            assert 0.45 <= frac <= 0.55, frac

        # A full update with a bootstrap rule runs and stays finite
        rb = GPUReplayBuffer(capacity=200, obs_dim=6, act_dim=4, device=dev)
        rb.add_batch(torch.randn(100, 6), torch.randn(100, 4).clamp(-1, 1), torch.rand(100), torch.randn(100, 6), torch.ones(100))
        m = hard.update_many(rb, 4, 32, collect_metrics=True)
        assert np.isfinite(m["train/critic_loss"])
        try:
            TD3Agent(obs_dim=6, act_dim=4, device=dev, bootstrap_rule="hard")
            raise AssertionError("bootstrap without a teacher must fail")
        except ValueError:
            pass


def test_rlpd_agent_and_offline_buffer() -> None:
    from experiments.maniskill_rlpd import OfflineBuffer, RLPDAgent

    dev = torch.device("cpu")
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "offline.pt"
        n = 300
        torch.save({"obs": torch.randn(n, 6), "act": torch.rand(n, 4) * 2 - 1, "rew": torch.rand(n),
                    "next_obs": torch.randn(n, 6), "mask": torch.ones(n), "meta": {"reward_mode": "sparse"}}, path)
        off = OfflineBuffer(path, dev)
        assert off.size == n
        assert OfflineBuffer(path, dev, max_steps=100).size == 100
        try:
            OfflineBuffer(path, dev, max_steps=n + 1)
            raise AssertionError("asking for more rows than stored must fail")
        except ValueError:
            pass

        rb = GPUReplayBuffer(capacity=200, obs_dim=6, act_dim=4, device=dev)
        rb.add_batch(torch.randn(100, 6), torch.rand(100, 4) * 2 - 1, torch.rand(100), torch.randn(100, 6), torch.ones(100))
        agent = RLPDAgent(obs_dim=6, act_dim=4, device=dev, offline=off, hidden_dims=(16, 16, 16),
                          online_batch=8, offline_batch=8)
        batch = agent._batch(rb)
        assert batch["obs"].shape[0] == 16
        m = agent.update_many(rb, 4, 256, collect_metrics=True)
        assert agent.critic_updates == 4 and agent.actor_updates == 2
        assert all(np.isfinite(v) for v in m.values())
        q = agent.critic(batch["obs"], batch["act"])
        assert q.shape == (10, 16)
        q_sub = agent.critic(batch["obs"], batch["act"], torch.tensor([3, 7]))
        assert torch.allclose(q_sub, q[[3, 7]], atol=1e-5)
        a = agent.actor(torch.randn(5, 6))
        assert a.shape == (5, 4) and (a.abs() <= 1).all()
        agent.save(Path(tmp) / "final.pt", {"arm": "rlpd"})


def test_compare_launcher_gpu_guard_and_budget() -> None:
    import json
    import os
    import subprocess

    from experiments import maniskill_compare as mc

    assert mc.GPU1_UUID != mc.GPU0_UUID
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for seed, steps in ((0, 70_000), (1, 80_000), (2, 90_000)):
            d = root / f"s{seed}-e1"
            d.mkdir()
            (d / "run.json").write_text(json.dumps({"status": "completed", "teacher_steps_total": steps}))
        # mean 80k -> rounded up to whole rounds of 256 x 50 = 12,800 steps -> 89,600
        assert mc.e1_budget(root, [0, 1, 2]) == 89_600

        script = str(ROOT / "experiments" / "maniskill_compare.py")
        for uuid, visible in ((mc.GPU0_UUID, mc.GPU0_UUID), (mc.GPU1_UUID, f"{mc.GPU0_UUID},{mc.GPU1_UUID}"), (mc.GPU1_UUID, "0")):
            env = {**os.environ, "SPRED_GPU_UUID": uuid, "CUDA_VISIBLE_DEVICES": visible}
            r = subprocess.run([sys.executable, script, "--validate-only"], env=env, capture_output=True, text=True)
            assert r.returncode != 0 and "GPU 0 is never used" in r.stderr, r.stderr


if __name__ == "__main__":
    test_replay_and_label_buffer_wraparound()
    test_selector_modes_and_isolated_rng()
    test_td3_agent_with_and_without_live_qfilter_bc()
    test_ema_probe_rounds_and_schedule()
    test_bootstrap_rules_in_td_target()
    test_rlpd_agent_and_offline_buffer()
    test_compare_launcher_gpu_guard_and_budget()
    print("ALL MANISKILL EXP2 UNIT TESTS PASSED")


# ---------------------------------------------------------------- C4: segments (roadmap_ibrl_compare_harder.md §8)
def _run_segments(mode, segment, tmp, rounds=3, n=16, horizon=50, critic_seed=0, **kw):
    dev = torch.device("cpu")
    teacher = _plus_one_teacher(tmp)
    torch.manual_seed(critic_seed)
    critic = TwinCritic(6, 4, (16, 16))
    extra = dict(num_envs=n, probe_every=5) if mode == "ema" else {}
    sel = ActionSelector(mode, teacher=teacher, seed=0, device=dev, segment=segment, **extra, **kw)
    gen = torch.Generator().manual_seed(7)
    uses = []
    for r in range(rounds):
        steps = []
        for t in range(horizon):
            obs = torch.randn((n, 6), generator=gen)
            learner = torch.rand((n, 4), generator=gen) * 2 - 1
            act = sel.choose(critic, obs, learner)
            steps.append((act - learner).abs().sum(1) > 1e-6)  # teacher executed
        dones = torch.ones(n, dtype=torch.bool)
        sel.reset_segments(dones)
        if mode == "ema":
            sel.end_round(torch.zeros(n))
        uses.append(torch.stack(steps, 1))  # (n, horizon)
    return torch.stack(uses), sel  # (rounds, n, horizon)


def test_segment_one_equals_per_step_on_gpu_selector() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for mode, kw in (("ema", {}), ("hard", {}), ("soft", {"temperature": 0.2})):
            a, sa = _run_segments(mode, None, tmp, **kw)
            b, sb = _run_segments(mode, 1, tmp, **kw)
            assert torch.equal(a, b), mode
            assert sa.teacher_queries_total() == sb.teacher_queries_total(), mode
            ma, mb = sa.metrics(), sb.metrics()
            assert abs(ma["exec/teacher_fraction_total"] - mb["exec/teacher_fraction_total"]) < 1e-12
            if mode != "ema":
                assert abs(ma["exec/q_gap_mean"] - mb["exec/q_gap_mean"]) < 1e-9


def test_segment_ten_and_mix_on_gpu_selector() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("ema", "hard"):
            u, sel = _run_segments(mode, 10, tmp)
            blocks = u.reshape(u.shape[0], u.shape[1], 5, 10)
            assert torch.all(blocks.all(-1) | ~blocks.any(-1)), mode  # constant within each 10-step segment
            m = sel.metrics()
            assert m["exec/segments"] == 3 * 16 * 5 and abs(m["exec/segment_mean_length"] - 10.0) < 1e-9
            if mode == "hard":  # one paid answer per segment start, plus the other 9 steps of teacher segments
                assert sel.teacher_queries_total() == 3 * 16 * 5 + 9 * int(sel._seg_teacher_gpu.item())
        u, sel = _run_segments("ema", "mix", tmp, rounds=6, n=64)
        hist = sel._seg_hist_gpu[1:].float()
        assert sel._seg_hist_gpu[0] == 0 and (hist > 0).all()
        assert hist.min() > 0.7 * hist.mean() and hist.max() < 1.3 * hist.mean()
        # A segment as long as the episode (50): one decision per env per episode, histogram sized to fit.
        u50, sel50 = _run_segments("ema", 50, tmp)
        assert torch.all(u50.all(-1) | ~u50.any(-1)) and int(sel50._seg_hist_gpu[50].item()) == 3 * 16
        k1, _ = _run_segments("ema", 1, tmp, rounds=6, n=64)
        assert abs(u.float().mean().item() - k1.float().mean().item()) < 0.06
        for bad in (dict(mode="random", segment=10), dict(mode="hard", segment=0)):
            try:
                ActionSelector(bad["mode"], teacher=_plus_one_teacher(tmp), device=torch.device("cpu"),
                               segment=bad["segment"])
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")


def test_short_segments_two_three_and_geometric() -> None:
    """C6: segments 2 and 3 hold one decision per block (the last block of an episode may be cut by
    its end); geo2 draws lengths with P(L=l) ~ 0.5^l on 1..10 (mean ~2) and keeps the teacher share."""
    with tempfile.TemporaryDirectory() as tmp:
        u2, s2 = _run_segments("ema", 2, tmp)
        assert torch.all(u2.reshape(3, 16, 25, 2).all(-1) | ~u2.reshape(3, 16, 25, 2).any(-1))
        assert s2.metrics()["exec/segments"] == 3 * 16 * 25
        u3, s3 = _run_segments("ema", 3, tmp)
        b3 = u3[:, :, :48].reshape(3, 16, 16, 3)
        assert torch.all(b3.all(-1) | ~b3.any(-1)) and torch.all(u3[..., 48] == u3[..., 49])
        assert s3.metrics()["exec/segments"] == 3 * 16 * 17  # 16 full segments + 1 cut by the episode end
        ug, sg = _run_segments("ema", "geo2", tmp, rounds=6, n=64)
        hist = sg._seg_hist_gpu.double()
        assert hist[0] == 0 and hist.shape[0] == 11
        frac = hist[1:] / hist.sum()
        assert abs(frac[0] - 0.5) < 0.03 and abs(frac[1] - 0.25) < 0.03 and abs(frac[2] - 0.125) < 0.03
        mean_drawn = float((torch.arange(11, dtype=torch.float64) * hist).sum() / hist.sum())
        assert abs(mean_drawn - 2.0) < 0.1
        k1, _ = _run_segments("ema", 1, tmp, rounds=6, n=64)
        assert abs(ug.float().mean().item() - k1.float().mean().item()) < 0.06
        switches = lambda u: (u[..., 1:] != u[..., :-1]).float().mean().item()
        assert switches(u2) < switches(k1[:3, :16]) and switches(ug) < switches(k1)
        assert sg.describe()["segment"] == "geometric_p0.5_truncated_1_to_10"


def test_lazy_bootstrap_uses_only_stored_teacher_actions() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(0)
    b = 8
    a = TD3Agent(obs_dim=6, act_dim=4, device=dev, hidden_dims=(16, 16), critic_layer_norm=False,
                 policy_noise=0.0, bootstrap_rule="lazy")  # lazy needs no teacher network
    _prefer_plus_one(a.critic_target)
    with torch.no_grad():
        for p in a.actor_target.parameters():
            p.zero_()
    nxt, act, rew, mask = torch.zeros((b, 6)), torch.zeros((b, 4)), torch.full((b,), 0.5), torch.ones(b)
    q_l = a.critic_target.min_q(nxt, torch.zeros((b, 4)))
    q_t = a.critic_target.min_q(nxt, torch.ones((b, 4)))
    valid = torch.tensor([True, False] * (b // 2))
    with torch.no_grad():
        t = a._td_target(act, rew, nxt, mask, torch.ones((b, 4)), valid)
    want = rew + 0.9 * torch.where(valid, q_t, q_l)
    assert torch.allclose(t, want, atol=1e-5)
    m = a.boot_metrics()
    assert m["exec/boot_teacher_fraction"] == 0.5 and m["exec/teacher_boot_queries"] == 0.0
    assert m["exec/boot_valid_fraction_total"] == 0.5

    # Replay: new rows start invalid; set_next_teacher fills the rows of the last add_batch (wraparound too).
    rb = GPUReplayBuffer(capacity=10, obs_dim=6, act_dim=4, device=dev)
    rb.enable_next_teacher(4)
    rb.add_batch(torch.randn(8, 6), torch.zeros(8, 4), torch.zeros(8), torch.randn(8, 6), torch.ones(8))
    rb.set_next_teacher(rb.last_rows, torch.ones(8, 4), torch.ones(8, dtype=torch.bool))
    rb.add_batch(torch.randn(4, 6), torch.zeros(4, 4), torch.zeros(4), torch.randn(4, 6), torch.ones(4))
    assert rb.last_rows.tolist() == [8, 9, 0, 1]
    assert rb.next_tvalid.tolist() == [False, False, True, True, True, True, True, True, False, False]
    batch = rb.sample(16)
    assert "next_tact" in batch and batch["next_tvalid"].dtype == torch.bool
    m = a.update_many(rb, 4, 8, collect_metrics=True)
    assert np.isfinite(m["train/critic_loss"])


def test_ppo_gae_and_agent_shapes() -> None:
    """C6-b PPO: GAE with time-limit bootstrap matches a hand computation; agent shapes; eval actor."""
    from experiments.maniskill_ppo import DeterministicActor, PPOAgent, gae

    r = torch.tensor([[0.0], [1.0], [0.0]])
    v = torch.tensor([[0.5], [0.4], [0.3]])
    nv = torch.tensor([[0.4], [0.3], [0.2]])  # nv[-1] = V(final obs) after truncation
    g, lam = 0.8, 0.9
    d = r + g * nv - v
    want = torch.zeros_like(r)
    want[2] = d[2]
    want[1] = d[1] + g * lam * want[2]
    want[0] = d[0] + g * lam * want[1]
    assert torch.allclose(gae(r, v, nv, g, lam), want, atol=1e-6)
    torch.manual_seed(0)
    agent = PPOAgent(54, 7)
    obs = torch.randn(5, 54)
    a, logp, ent, val = agent.act_and_value(obs)
    assert a.shape == (5, 7) and logp.shape == (5,) and ent.shape == (5,) and val.shape == (5,)
    _, logp2, _, _ = agent.act_and_value(obs, a)
    assert torch.allclose(logp, logp2)
    actor = DeterministicActor(agent, 1.0)
    assert actor(obs).shape == (5, 7) and actor.action_high == 1.0


def test_stage_keys_and_ppo_arm_in_launcher() -> None:
    from experiments import maniskill_compare as mc
    from experiments.maniskill_core import STAGE_KEYS

    assert STAGE_KEYS == ("is_peg_grasped", "is_peg_cube_fit", "is_cube_placed")
    assert mc.ARMS["ppo_sparse"][1] == "ppo" and Path(mc.PPO_WORKER).exists()
