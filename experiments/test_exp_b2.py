"""CPU tests for EXP_B2 (TIGER vs IBRL). Run with the GPU hidden: scripts/run_exp_b2.sh test."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import tiger as T  # noqa: E402
from experiments.exp_b2_run import (B2Actor, IBRLAgent, NStepReplay, NStepWindow, choose_teacher,  # noqa: E402
                                    demo_nstep_rows, ga_cql_pretrain)


def test_quaternion_roundtrip_and_alignment():
    torch.manual_seed(0)
    w = torch.randn(50, 3) * 0.7
    back = T.quat_to_axis_angle(T.axis_angle_to_quat(w))
    assert torch.allclose(back, w, atol=1e-5)
    q = T.quat_normalize(torch.randn(10, 4))
    p = torch.randn(10, 3)
    assert torch.allclose(T.alignment(p, q, p, q), torch.ones(10), atol=1e-5)
    assert torch.allclose(T.alignment(p, q, p, -q), torch.ones(10), atol=1e-5)  # double cover
    pg = p + torch.tensor([0.1, 0.0, 0.0])
    assert torch.allclose(T.alignment(p, q, pg, q), torch.full((10,), math.exp(-0.5)), atol=1e-5)
    qr = T.quat_mul(T.axis_angle_to_quat(torch.tensor([[0.0, 0.0, 0.1]])).expand(10, 4), q)
    assert torch.allclose(T.alignment(p, qr, p, q), torch.full((10,), math.exp(-1.0)), atol=1e-4)


def _synthetic_episodes(n=60, T_=50, seed=0):
    """Delta p_t = 0.25 u_t + 0.15 u_{t-1} (FIR K=1) plus small noise; no rotation."""
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n):
        a = np.clip(rng.normal(0, 0.6, (T_, 4)), -1, 1)
        u = T.stage1(a)
        y = np.zeros((T_, 6))
        for t in range(T_):
            prev = u[t - 1] if t > 0 else np.zeros(4)
            y[t, :3] = 0.25 * u[t, :3] + 0.15 * prev[:3]
        y += rng.normal(0, 1e-5, y.shape)
        eps.append((u, y))
    return eps


def test_mapping_fit_recovers_fir_and_torch_matches_numpy():
    eps = _synthetic_episodes()
    model, rep = T.fit_mapping(eps)
    assert rep["chosen_val_rollout_rmse"] < 0.1 * rep["identity_val_rollout_rmse"]
    assert np.allclose(T.dc_gain(model)[:3, :3], 0.4 * np.eye(3), atol=0.01)
    tm = T.TorchMap(model, "cpu", dtype=torch.float64)
    u, _ = eps[0]
    hist = np.zeros((tm.hist, 4))
    ref = T.predict_chunk_np(model, u[:20], hist)
    got = tm.deltas(torch.as_tensor(u[None, :20]), torch.as_tensor(hist[None]))[0].numpy()
    assert np.allclose(ref, got, atol=1e-9)
    # Stage 3 accumulates positions from the anchor
    p0, q0 = torch.zeros(1, 3, dtype=torch.float64), torch.tensor([[1.0, 0, 0, 0]], dtype=torch.float64)
    ps, qs = tm.accumulate(p0, q0, torch.as_tensor(got[None]))
    assert ps.shape == (1, 21, 3) and np.allclose(ps[0, -1].numpy(), got[:, :3].sum(0), atol=1e-9)
    # lag-0 block for the single-step look-ahead
    assert np.allclose(model.lag0()[:3, :3], 0.25 * np.eye(3), atol=0.01)


def test_mapping_json_roundtrip(tmp_path):
    model, rep = T.fit_mapping(_synthetic_episodes(n=20))
    T.save_mapping(tmp_path / "m.json", model, rep)
    back = T.load_mapping(tmp_path / "m.json")
    assert back.blocks == model.blocks and np.allclose(back.W, model.W)


def test_chunk_targets_pad_with_last_action():
    act = np.arange(5, dtype=float)[:, None].repeat(4, 1)
    ch = T.chunk_targets(act, 3)
    assert ch.shape == (5, 3, 4)
    assert ch[3, :, 0].tolist() == [3, 4, 4] and ch[4, :, 0].tolist() == [4, 4, 4]


def test_flow_bc_learns_toy_chunks():
    torch.manual_seed(0)
    obs = torch.randn(512, 48)
    target = torch.tanh(obs[:, :4]).unsqueeze(1).expand(512, 20, 4).contiguous()
    m = T.FlowBCPolicy(Ta=20, base=32, dropout=0.0)
    m.set_normalizer(obs)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    first = None
    for i in range(300):
        loss = m.loss(obs[i % 4 * 128:(i % 4 + 1) * 128], target[i % 4 * 128:(i % 4 + 1) * 128])
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or float(loss)
    assert float(loss) < 0.5 * first
    m.eval()
    s = m.sample(obs[:64])
    assert s.shape == (64, 20, 4) and s.abs().max() <= 1.0
    assert float((s - target[:64]).abs().mean()) < 0.35


def _lin_map(gain=0.4):
    W = np.zeros((6, 4))
    W[0, 0] = W[1, 1] = W[2, 2] = gain
    return T.LinearMap("III", [("u", 0)], W, np.zeros(6), 0.0)


def test_guide_goal_and_reward_telescopes():
    tm = T.TorchMap(_lin_map(), "cpu")
    g = T.TigerGuide(tm, 2, 4, Ta=20, TH=10, device="cpu")
    obs = torch.zeros(2, 48)
    obs[:, T.QUAT] = torch.tensor([1.0, 0, 0, 0])
    chunk = torch.zeros(2, 20, 4)
    chunk[:, :, 0] = 1.0                      # +x at 0.1 m * 0.4 = 4 cm per step
    g.refresh(obs, chunk, torch.ones(2, dtype=torch.bool))
    assert torch.allclose(g.goal[:, 0], torch.full((2,), 0.4), atol=1e-6)   # pose after T_H = 10 steps
    # reward over a segment telescopes to m_end - m_start
    xs = torch.linspace(0, 0.4, 11)
    ms = []
    for x in xs:
        o = obs.clone()
        o[:, 18] = x
        ms.append(g.m(o))
    r = torch.stack([ms[i + 1] - ms[i] for i in range(10)])
    assert torch.allclose(r.sum(0), ms[-1] - ms[0], atol=1e-6) and bool((r > 0).all())
    assert torch.allclose(ms[-1], torch.ones(2), atol=1e-5)


def test_relabel_demo_refreshes_every_TH():
    tm = T.TorchMap(_lin_map(), "cpu")
    Tn = 25
    obs = np.zeros((Tn + 1, 48))
    obs[:, 21] = 1.0
    obs[:, 18] = np.linspace(0, 0.5, Tn + 1)
    ep = {"obs": obs, "act": np.zeros((Tn, 4)), "rew": np.zeros(Tn), "mask": np.ones(Tn)}
    chunks = np.zeros((Tn + 1, 20, 4))
    chunks[:, :, 0] = np.linspace(0, 1, Tn + 1)[:, None]  # different chunk per state
    goals, r_t, rew = T.relabel_demo_episode(ep, chunks, tm, 10, 1.0, 10.0)
    gx = goals[:, 0]
    assert np.all(gx[0:10] == gx[0]) and np.all(gx[10:20] == gx[10]) and np.all(gx[20:] == gx[20])
    assert gx[0] != gx[10] != gx[20]
    assert np.allclose(rew, r_t)  # rew = 1 * r_t + 10 * 0


def test_lookahead_and_ga_cql():
    tm = T.TorchMap(_lin_map(), "cpu")
    o = torch.zeros(3, 55)
    o[:, T.QUAT] = torch.tensor([1.0, 0, 0, 0])
    o[:, 48] = 0.04                            # goal 4 cm along +x
    o[:, 51] = 1.0
    toward = T.lookahead_m(tm, o, torch.tensor([[1.0, 0, 0, 0]]).expand(3, 4))
    away = T.lookahead_m(tm, o, torch.tensor([[-1.0, 0, 0, 0]]).expand(3, 4))
    assert bool((toward > 0.99).all()) and bool((away < toward).all())
    qp = torch.randn(4, 30)
    qd = torch.randn(4)
    std = torch.logsumexp(qp, 1) - math.log(30) - qd
    assert torch.allclose(T.ga_cql_term(qp, torch.ones(4, 30), qd), std, atol=1e-6)   # alpha = 0 -> CQL
    qpos = qp.abs() + 1
    assert bool((T.ga_cql_term(qpos, torch.full((4, 30), 0.5), qd) < T.ga_cql_term(qpos, torch.ones(4, 30), qd)).all())


def test_choose_teacher_hard_soft_and_scale_invariance():
    qt, ql = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    assert choose_teacher(qt, ql, "hard", 10, 100).tolist() == [True, False]
    torch.manual_seed(0)
    dq = 5.0
    qt, ql = torch.full((200000,), dq), torch.zeros(200000)
    p = choose_teacher(qt, ql, "soft", 10.0, 100.0).float().mean().item()
    assert abs(p - 1 / (1 + math.exp(-10 * dq / 100))) < 0.01
    p2 = choose_teacher(qt * 10, ql, "soft", 10.0, 1000.0).float().mean().item()   # TIGER-scaled Q, Q_max
    assert abs(p - p2) < 0.01


def test_nstep_window_and_demo_rows():
    g = 0.9
    w = NStepWindow(3, g)
    rows = []
    for t in range(5):
        rows += w.push(torch.tensor([[float(t)]]), torch.zeros(1, 1), torch.tensor([float(t + 1)]),
                       torch.tensor([[float(t + 1)]]), torch.tensor([[10.0 + t + 1]]))
    rows += w.flush()
    assert len(rows) == 5
    o, a, R, nx, disc, tact = rows[0]
    assert float(R) == pytest.approx(1 + g * 2 + g * g * 3) and float(nx) == 3 and float(disc) == pytest.approx(g ** 3)
    assert float(tact) == 13
    o, a, R, nx, disc, tact = rows[-1]                    # last step: 1-step row to the final state
    assert float(o) == 4 and float(R) == 5 and float(nx) == 5 and float(disc) == pytest.approx(g)
    d = demo_nstep_rows(np.arange(6, dtype=float)[:, None], np.zeros((5, 1)), np.arange(1, 6, dtype=float),
                        10.0 + np.arange(6, dtype=float)[:, None], 3, g)
    for i, (o, a, R, nx, disc, tact) in enumerate(rows):
        assert d["rew"][i] == pytest.approx(float(R)) and d["next_obs"][i, 0] == float(nx)
        assert d["disc"][i] == pytest.approx(float(disc)) and d["tact"][i, 0] == float(tact)


def test_agent_updates_and_selection_cpu():
    torch.manual_seed(0)
    ag = IBRLAgent(55, 4, torch.device("cpu"), "soft", 1000.0, hidden=64, use_cudagraph=False)
    rp = NStepReplay(1000, 55, 4, "cpu")
    n = 300
    rp.add(torch.randn(n, 55), torch.rand(n, 4) * 2 - 1, torch.rand(n), torch.randn(n, 55),
           torch.full((n,), 0.99 ** 3), torch.rand(n, 4) * 2 - 1)
    before = [p.clone() for p in ag.actor.parameters()]
    ag.update_many(rp, 4, 32)
    assert ag.updates == 4 and any((p - b).abs().sum() > 0 for p, b in zip(ag.actor.parameters(), before))
    m = ag.train_metrics()
    assert all(math.isfinite(v) for v in m.values()) and 0.0 <= m["boot/teacher_frac"] <= 1.0
    a, use = ag.select_action(torch.randn(8, 55), torch.zeros(8, 4), torch.ones(8, 4))
    assert a.shape == (8, 4) and use.dtype == torch.bool
    assert torch.equal(a[use], torch.ones(int(use.sum()), 4))
    # target polyak moved towards the online nets
    assert any((pt - p).abs().sum() > 0 for pt, p in zip(ag.actor_t.parameters(), ag.actor.parameters()))
    assert isinstance(ag.actor, B2Actor) and ag.actor_t.training


def test_ga_cql_pretrain_runs_cpu():
    torch.manual_seed(0)
    tm = T.TorchMap(_lin_map(), "cpu")
    ag = IBRLAgent(55, 4, torch.device("cpu"), "hard", 1000.0, hidden=64, use_cudagraph=False)
    n = 200
    obs = torch.randn(n, 55)
    obs[:, T.QUAT] = torch.tensor([1.0, 0, 0, 0])
    obs[:, 51:55] = torch.tensor([1.0, 0, 0, 0])
    data = {"obs": obs, "act": torch.rand(n, 4) * 2 - 1, "rew": torch.rand(n), "next_obs": obs.roll(1, 0),
            "mask": torch.ones(n)}
    log = ga_cql_pretrain(ag, data, tm, epochs=3, batch=64)
    assert len(log) == 3 and all(math.isfinite(v) for r in log for v in r.values())
    assert 0.0 < log[-1]["w_mean"] <= 1.0 and log[0]["updates"] == 4


def test_worker_rejects_wrong_arm_flags():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    r = subprocess.run([sys.executable, str(ROOT / "experiments/exp_b2_run.py"), "--arm", "tiger_soft", "--select",
                        "soft", "--tiger", "--seed", "0", "--out-dir", "x", "--demos", "d", "--flow-bc", "b",
                        "--mapping", "m", "--bc-eval", "e"], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "needs select/tiger/pretrain" in r.stderr


def _fake_run(d: Path, arm: str, tiger: bool, pretrain: bool, steps=50000, good=True):
    d.mkdir(parents=True)
    rows = [{"train_env_steps": 0, "eval_deployed/success": 0.1, "eval_student/success": 0.0}]
    for s in range(25000, steps + 1, 25000):
        r = {"train_env_steps": s, "eval_deployed/success": 0.3, "eval_student/success": 0.2, "perf/updates": 10,
             "perf/avg_sps": 1000.0, "exec/teacher_frac": 0.4, "boot/teacher_frac": 0.3 if good else 0.0}
        if tiger:
            r["tiger/shaping_fail_max"] = 1.2
        rows.append(r)
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    run = {"status": "completed", "train_env_steps": steps, "config": {"eval_every": 25000, "pretrain_epochs": 2},
           "tiger": tiger, "pretrain": pretrain, "obs_dim": 55 if tiger else 48, "lambda_env": 10.0 if tiger else 1.0,
           "final_eval": {"eval_deployed/episodes": 512, "eval_student/episodes": 512}, "seed": 0}
    if pretrain:
        run["pretrain_log"] = [{"epoch": 1, "td": 1.0}, {"epoch": 2, "td": 0.5}]
    (d / "run.json").write_text(json.dumps(run))


def test_check_script(tmp_path):
    for arm, tg, pt in (("ibrl_soft", False, False), ("tiger_soft", True, True)):
        _fake_run(tmp_path / f"{arm}-s0", arm, tg, pt)
    cmd = [sys.executable, str(ROOT / "experiments/exp_b2_check.py"), "formal", str(tmp_path), "--steps", "50000",
           "--runs", "ibrl_soft:0", "tiger_soft:0"]
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    _fake_run(tmp_path / "ibrl_hard-s0", "ibrl_hard", False, False, good=False)
    cmd[-2:] = ["ibrl_hard:0", "tiger_soft:0"]
    assert subprocess.run(cmd, capture_output=True).returncode == 1
