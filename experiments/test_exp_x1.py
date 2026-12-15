"""exp_x1 unit tests (CPU-safe; run with the GPU hidden): progress labels and model, round-end self-BC
selection, the self-BC buffer and actor term, selector source flags, launcher arms."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import (  # noqa: E402
    ActionSelector,
    Actor,
    FrozenTeacher,
    GPUReplayBuffer,
    SelfBCBuffer,
    TD3Agent,
    TwinCritic,
    save_teacher_checkpoint,
    self_bc_loss,
)
from experiments.progress_model import demo_labels, first_success_state, load_progress_model, spearman, train  # noqa: E402
from experiments.self_bc import SelfBCRound, first_reward_step, progress_weights, select_rows  # noqa: E402


# ---------------------------------------------------------------- progress labels / model
def test_demo_labels_saturate_after_first_success() -> None:
    # episode 0: T=8, reward from transition 3 on -> first successful state 4; episode 1: T=5, success at state 1
    rew = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
    y, t, ep = demo_labels(rew, [8, 5])
    assert first_success_state(rew[:8]) == 4
    np.testing.assert_allclose(y[:8], [0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(y[8:], [0.0, 1.0, 1.0, 1.0, 1.0])
    assert list(t[8:]) == [0, 1, 2, 3, 4] and list(ep[8:]) == [1] * 5
    # never-successful episode -> NaN labels (dropped from training)
    y2, _, _ = demo_labels(np.zeros(4, dtype=np.float32), [4])
    assert np.isnan(y2).all()
    assert abs(spearman(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])) - 1.0) < 1e-9


def test_progress_model_trains_on_synthetic_demos_and_loads() -> None:
    # obs[0] = time / 10 makes progress learnable; 12 episodes of 12 steps, success at state 6
    obs, rew, lengths = [], [], []
    g = torch.Generator().manual_seed(0)
    for e in range(12):
        T = 12
        tt = torch.arange(T, dtype=torch.float32)
        o = torch.randn((T, 4), generator=g) * 0.01
        o[:, 0] = tt / 10.0
        obs.append(o)
        r = torch.zeros(T)
        r[5:] = 1.0  # transition 5 reaches the first successful state 6
        rew.append(r)
        lengths.append(T)
    with tempfile.TemporaryDirectory() as tmp:
        demos = Path(tmp) / "demos.pt"
        torch.save({"obs": torch.cat(obs), "rew": torch.cat(rew), "meta": {"lengths": lengths}}, demos)
        out = Path(tmp) / "progress.pt"
        meta = train(str(demos), str(out), k=2, val_demos=3, steps=1500, batch=64, lr=3e-3, hidden=32, seed=0)
        assert out.exists() and out.with_suffix(".json").exists()
        assert meta["val"]["spearman_median"] > 0.9 and meta["G1_pass"]
        assert 0.0 < meta["g"] <= 1.0 and abs(meta["g_from_labels"] - 2 / 6) < 1e-6
        net, m2 = load_progress_model(out, torch.device("cpu"))
        p = net(torch.cat(obs)[:12])
        assert p.shape == (12,) and float(p[-1]) > float(p[0])
        assert m2["k"] == 2 and not any(q.requires_grad for q in net.parameters())


# ---------------------------------------------------------------- round-end selection
def _prog_example() -> torch.Tensor:
    # T = 6 transitions, 3 envs; states 0..6
    return torch.tensor([
        [0.0, 0.0, 0.5],
        [0.1, 0.0, 0.5],
        [0.3, 0.0, 0.4],
        [0.6, 0.0, 0.3],
        [0.9, 0.2, 0.2],
        [1.0, 0.2, 0.1],
        [1.0, 0.2, 0.0],
    ])


def test_progress_weights_window_and_clip() -> None:
    prog = _prog_example()
    w, valid = progress_weights(prog, k=2, g=0.4)
    assert w.shape == (6, 3)
    assert valid[:5].all() and not valid[5:].any()  # t + k <= T = 6 -> t <= 4
    # env 0: gains 0.3, 0.5, 0.6, 0.4, 0.1 -> /0.4 clipped
    torch.testing.assert_close(w[:5, 0], torch.tensor([0.75, 1.0, 1.0, 1.0, 0.25]))
    torch.testing.assert_close(w[:5, 2], torch.zeros(5))  # progress only goes down
    assert float(w[5].abs().sum()) == 0.0
    # k larger than the horizon -> nothing valid
    w2, v2 = progress_weights(prog, k=7, g=0.4)
    assert not v2.any() and float(w2.sum()) == 0.0


def test_select_rows_progress_random_matched_success() -> None:
    prog = _prog_example()
    rew = torch.zeros((6, 3))
    rew[3:, 0] = 1.0  # env 0 succeeds at transition 3 and stays successful
    succ = torch.tensor([True, False, False])

    w, chosen, n_prog = select_rows("progress", prog, rew, succ, k=2, g=0.4)
    assert n_prog == int(chosen.sum()) == int((w > 0).sum())
    assert not chosen[5:].any() and not chosen[:, 2].any()

    gen = torch.Generator().manual_seed(3)
    wr, cr, n_r = select_rows("random_matched", prog, rew, succ, k=2, g=0.4, generator=gen)
    assert n_r == n_prog and int(cr.sum()) == n_prog  # same count as progress
    assert not cr[5:].any()  # only rows with t + k <= T
    torch.testing.assert_close(torch.sort(wr[cr]).values, torch.sort(w[chosen]).values)  # same weights, shuffled

    ws, cs, _ = select_rows("success", None, rew, succ, k=2, g=0.4)
    assert cs[:, 1:].sum() == 0  # failed episodes never
    assert cs[:, 0].tolist() == [True, True, True, True, False, False]  # rows t <= first reward step 3
    assert torch.equal(ws, cs.float())
    assert first_reward_step(rew).tolist() == [3, 6, 6]


class _FirstFeature(torch.nn.Module):
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[..., 0]


def test_self_bc_round_collects_rows_and_stats() -> None:
    T, N = 6, 3
    rnd = SelfBCRound("progress", T, N, obs_dim=2, act_dim=1, device=torch.device("cpu"),
                      progress=_FirstFeature(), k=2, g=0.4)
    prog = _prog_example()
    for t in range(T):
        obs = torch.stack([prog[t], torch.full((N,), float(t))], dim=1)
        act = torch.full((N, 1), float(10 * t))
        teacher = torch.tensor([t % 2 == 0, False, True])
        rew = torch.tensor([1.0 if t >= 3 else 0.0, 0.0, 0.0])
        rnd.add_step(obs, act, teacher, rew)
    final = torch.stack([prog[T], torch.full((N,), float(T))], dim=1)
    o, a, w, src = rnd.finish(final, torch.tensor([1.0, 0.0, 0.0]))
    # chosen rows: env 0 t=0..4 (all gains > 0), env 1 t=2,3 (0 -> 0.2) -> 7 rows
    assert o.shape == (7, 2) and a.shape == (7, 1) and w.shape == (7,) and src.shape == (7,)
    torch.testing.assert_close(a[:, 0], o[:, 1] * 10)  # each action stays with its own state
    assert bool((w > 0).all())
    m = rnd.metrics()
    assert m["sbc/rows_added"] == 7.0 and m["sbc/progress_rows"] == 7.0
    assert abs(m["sbc/accept_rate"] - 7 / 15) < 1e-9  # valid rows = (T + 1 - k) * N
    assert abs(m["sbc/from_failed_ep_frac"] - 2 / 7) < 1e-9
    assert abs(m["sbc/teacher_src_frac"] - 3 / 7) < 1e-9  # env 0 at t = 0, 2, 4
    assert abs(m["sbc/p_end_success"] - 1.0) < 1e-6
    assert rnd.metrics()["sbc/rows_added"] == 0.0  # window reset
    # a round that is too long is an error
    for t in range(T):
        rnd.add_step(final, torch.zeros((N, 1)), None, torch.zeros(N))
    try:
        rnd.add_step(final, torch.zeros((N, 1)), None, torch.zeros(N))
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass


# ---------------------------------------------------------------- buffer, actor term, selector flag
def test_self_bc_buffer_wraparound_keeps_rows_aligned() -> None:
    buf = SelfBCBuffer(capacity=10, obs_dim=2, act_dim=1, device=torch.device("cpu"), seed=0)
    for i in range(4):
        v = torch.arange(4, dtype=torch.float32) + 10 * i
        buf.add_weighted(torch.stack([v, v], 1), v.unsqueeze(1), v / 100.0, (v.long() % 2) == 0)
    assert buf.size == 10 and buf.ptr == 6
    torch.testing.assert_close(buf.act[:, 0], buf.obs[:, 0])
    torch.testing.assert_close(buf.w, buf.obs[:, 0] / 100.0)
    assert torch.equal(buf.teacher, (buf.obs[:, 0].long() % 2) == 0)
    o, a, w = buf.sample_weighted(32)
    torch.testing.assert_close(w, o[:, 0] / 100.0)
    buf.add_weighted(torch.zeros((0, 2)), torch.zeros((0, 1)), torch.zeros(0), torch.zeros(0, dtype=torch.bool))
    assert buf.size == 10


def test_td3_self_bc_term_pulls_actor_to_rows() -> None:
    torch.manual_seed(0)
    dev = torch.device("cpu")
    rb = GPUReplayBuffer(capacity=200, obs_dim=6, act_dim=4, device=dev)
    rb.add_batch(torch.randn(100, 6), torch.randn(100, 4).clamp(-1, 1), torch.zeros(100), torch.randn(100, 6),
                 torch.ones(100))
    buf = SelfBCBuffer(capacity=500, obs_dim=6, act_dim=4, device=dev, seed=0)
    target = torch.full((200, 4), 0.8)
    s_obs = torch.randn(200, 6)
    buf.add_weighted(s_obs, target, torch.ones(200), torch.zeros(200, dtype=torch.bool))
    agent = TD3Agent(obs_dim=6, act_dim=4, device=dev, hidden_dims=(32, 32), lambda1=0.0, lambda2=0.0,
                     self_bc=buf, sbc_lambda=1.0, sbc_batch_size=64, policy_delay=1, actor_lr=3e-3)
    before = float(self_bc_loss(agent.actor, s_obs, target, torch.ones(200)))
    for i in range(150):
        m = agent.update(rb, batch_size=32, collect_metrics=(i == 149), log_grads=(i == 148))
    after = float(self_bc_loss(agent.actor, s_obs, target, torch.ones(200)))
    assert after < 0.2 * before, (before, after)
    assert m["train/sbc_term"] > 0.0 and abs(m["train/sbc_batch_mean_w"] - 1.0) < 1e-6
    # zero weights -> no pull; buffer smaller than the batch -> term off
    small = SelfBCBuffer(capacity=500, obs_dim=6, act_dim=4, device=dev, seed=0)
    small.add_weighted(s_obs[:10], target[:10], torch.ones(10), torch.zeros(10, dtype=torch.bool))
    a2 = TD3Agent(obs_dim=6, act_dim=4, device=dev, hidden_dims=(32, 32), self_bc=small, sbc_lambda=1.0,
                  sbc_batch_size=64, policy_delay=1)
    m2 = a2.update(rb, batch_size=32, collect_metrics=True)
    assert m2["train/sbc_term"] == 0.0
    try:
        TD3Agent(obs_dim=6, act_dim=4, device=dev, sbc_lambda=0.5)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def _plus_one_teacher(tmp: str) -> FrozenTeacher:
    t_actor = Actor(obs_dim=6, act_dim=4, hidden_dims=(16, 16))
    with torch.no_grad():
        for p in t_actor.parameters():
            p.zero_()
        t_actor.net[-1].bias.fill_(10.0)
    path = Path(tmp) / "teacher.pt"
    save_teacher_checkpoint(path, t_actor, {"control_mode": "pd_ee_delta_pos"})
    return FrozenTeacher(path, device=torch.device("cpu"))


def test_selector_reports_teacher_executed_rows() -> None:
    dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        teacher = _plus_one_teacher(tmp)
        critic = TwinCritic(6, 4, (16, 16))
        obs = torch.randn(64, 6)
        learner = torch.rand(64, 4) * 2 - 1
        for mode, kw in (("hard", {}), ("soft", {}), ("random", {"probability": 0.5}),
                         ("ema", {"num_envs": 64, "probe_every": 5}), ("hard", {"segment": 3})):
            sel = ActionSelector(mode, teacher=teacher, seed=0, device=dev, **kw)
            act = sel.choose(critic, obs, learner)
            executed = (act - learner).abs().sum(1) > 1e-6
            assert torch.equal(sel.last_exec_teacher, executed), mode
        sel = ActionSelector("learner", teacher=None, seed=0, device=dev)
        sel.choose(critic, obs, learner)
        assert sel.last_exec_teacher is None


# ---------------------------------------------------------------- launcher
def test_launcher_x1_arms_and_progress_model_flag() -> None:
    from experiments import maniskill_compare as mc

    for arm in mc.X1_ARMS:
        assert arm in mc.ARMS
    for arm, mode in (("x1_rand_sbc", "random_matched"), ("x1_prog_sbc", "progress"), ("x1_succ_sbc", "success")):
        label, sel_mode, extra = mc.ARMS[arm]
        assert sel_mode == "hard" and extra[extra.index("--bootstrap") + 1] == "hard"
        assert extra[extra.index("--self-bc") + 1] == mode
    assert mc.ARMS["ibrl_hard"][2] == ["--bootstrap", "hard"]  # control unchanged

    with tempfile.TemporaryDirectory() as tmp:
        teacher = Path(tmp) / "t.pt"
        demos = Path(tmp) / "d.pt"
        prog = Path(tmp) / "p.pt"
        for f in (teacher, demos, prog):
            f.write_bytes(b"x")
        # "-1" hides every GPU from the --validate-only subprocess but passes the launcher's GPU-0 guard.
        env = {**os.environ, "SPRED_GPU_UUID": mc.GPU1_UUID, "CUDA_VISIBLE_DEVICES": "-1",
               "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/lvp_icd.json", "MANISKILL_PYTHON": sys.executable}
        env.pop("MANISKILL_PROGRESS_MODEL", None)
        base = [sys.executable, str(ROOT / "experiments" / "maniskill_compare.py"), "--validate-only",
                "--arms", ",".join(mc.X1_ARMS), "--seeds", "0", "--teacher", str(teacher), "--demos", str(demos),
                "--run-root", str(Path(tmp) / "runs")]
        r = subprocess.run(base, env=env, capture_output=True, text=True)
        assert r.returncode != 0 and "needs --progress-model" in r.stderr, r.stderr
        r = subprocess.run(base + ["--progress-model", str(prog), "--final-eval-episodes", "512", "--sbc-lambda", "0.5"],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        runs = {row["arm"]: row["args"] for row in json.loads(r.stdout)["runs"]}
        for arm in mc.X1_ARMS:
            assert runs[arm][runs[arm].index("--final-eval-episodes") + 1] == "512"
            assert "--demo-data" in runs[arm]
            assert ("--progress-model" in runs[arm]) == arm.startswith("x1_")
        assert runs["x1_prog_sbc"][runs["x1_prog_sbc"].index("--sbc-lambda") + 1] == "0.5"


# ---------------------------------------------------------------- X3 progress check
def _fake_rollout(path: Path, R: int = 2, N: int = 4, T: int = 6, D: int = 48) -> None:
    """Time-major rollout like maniskill_teacher_rollout.py; obs[0] = round, obs[1] = step, obs[2] = env.
    Env 0 succeeds; env 1 lifts cube A at t=2 and drops it at t=4; others fail."""
    obs = torch.zeros((R, T, N, D))
    nxt = torch.zeros((R, T, N, D))
    rew = torch.zeros((R, T, N))
    for r in range(R):
        for t in range(T + 1):
            s = torch.zeros((N, D))
            s[:, 0], s[:, 1], s[:, 2] = r, t, torch.arange(N, dtype=torch.float32)
            s[:, 27] = 0.02
            if t in (2, 3):
                s[1, 27] = 0.06
            if t < T:
                obs[r, t] = s
            if t > 0:
                nxt[r, t - 1] = s
        rew[r, 3:, 0] = 1.0
    torch.save({"obs": obs.reshape(-1, D), "next_obs": nxt.reshape(-1, D), "rew": rew.reshape(-1),
                "act": torch.zeros((R * T * N, 4)), "mask": torch.ones(R * T * N),
                "meta": {"num_envs": N, "horizon": T, "action_noise": 0.0}}, path)


def test_progress_check_reshape_auroc_and_drops() -> None:
    from experiments import exp_x1_progress_check as pc
    from experiments.progress_model import ProgressNet

    assert pc.auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert pc.auroc(np.array([1.0]), np.array([1.0])) == 0.5
    with tempfile.TemporaryDirectory() as tmp:
        roll = Path(tmp) / "roll.pt"
        _fake_rollout(roll)
        ep = pc.episodes_from_rollout(str(roll))
        assert ep["states"].shape == (8, 7, 48) and ep["rew"].shape == (8, 6)
        # episode e = r * N + n; its states run t = 0..T in order
        for e in range(8):
            r, n = divmod(e, 4)
            np.testing.assert_allclose(ep["states"][e, :, 1], np.arange(7))
            assert (ep["states"][e, :, 0] == r).all() and (ep["states"][e, :, 2] == n).all()
        assert ep["success"].tolist() == [True, False, False, False] * 2
        prog = np.tile(np.linspace(0, 1, 7), (8, 1))
        prog[1, 4:] = 0.0  # progress collapses after the fall in round 0
        evs = pc.drop_events(ep["states"], prog, ep["success"])
        assert [ev["episode"] for ev in evs] == [1, 5]
        assert evs[0]["t_lift"] == 2 and evs[0]["t_fall"] == 4 and evs[0]["drop"] > 0.2
        assert evs[1]["drop"] < 0  # round 1: P keeps rising -> not a pass

        # end-to-end on CPU with a random 48-dim progress model
        net = ProgressNet(48, 16)
        model = Path(tmp) / "p.pt"
        torch.save({"state_dict": net.state_dict(), "obs_dim": 48, "hidden": 16,
                    "meta": {"k": 2, "g": 0.3, "val": {"spearman_median": 0.95, "spearman_min": 0.9}}}, model)
        out = Path(tmp) / "out"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        r = subprocess.run([sys.executable, str(ROOT / "experiments" / "exp_x1_progress_check.py"),
                            "--progress-model", str(model), "--rollouts", str(roll), str(roll), "--out-dir", str(out)],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 1, r.stderr
        res = json.loads((out / "progress_check.json").read_text())
        assert res["G1"]["pass"] and res["G3"]["events"] == 4  # 2 events x 2 copies
        assert (out / "fig_progress_check.png").exists() and (out / "progress_check.md").exists()


# ---------------------------------------------------------------- X4 smoke check / X6 results on fake runs
def _fake_run(d: Path, arm: str, seed: int, max_steps: int, speed: float, final_eps: int = 512) -> None:
    d.mkdir(parents=True)
    rows = []
    for i, step in enumerate(range(25_000, max_steps + 1, 25_000)):
        sr = float(min(1.0, speed * step / max_steps))
        row = {"train_env_steps": step, "eval/success_rate": sr, "perf/avg_sps": 1400.0}
        updates = (step//256-39)*32+96
        row.update({"eval/episodes":128, "exec/teacher_fraction":.6, "exec/boot_teacher_fraction":.5,
                    "x1/critic_updates":updates, "x1/actor_updates":updates//2})
        if arm.startswith("x1_"):
            succ_window = sr > 0.1
            n = 100 if (arm != "x1_succ_sbc" or succ_window) else 0
            row.update({"sbc/rows_added": n, "sbc/progress_rows": 100, "sbc/rows_added_total": 100.0 * (i + 1),
                        "sbc/accept_rate": 0.2, "sbc/teacher_src_frac": 0.7, "sbc/from_failed_ep_frac": 0.4,
                        "train/sbc_term": 0.01})
            if arm == "x1_succ_sbc" and succ_window:
                row["sbc/success_episodes"] = 1
        rows.append(row)
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "final_actor.pt").touch()
    final = {"eval/episodes":final_eps, "eval_seed":50000+100*seed,"eval/success_rate":min(1.0,speed)}
    (d / "run.json").write_text(json.dumps({"status": "completed", "train_env_steps": max_steps,
                                            "arm":arm, "seed":seed, "demo_rows":9897, "bootstrap":"hard",
                                            "gpu_uuid":"GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e",
                                            "reward_mode":"sparse", "env_id":"StackCube-v1", "final_eval":final, "teacher_steps_total": 1000,
                                            "elapsed_seconds": 600.0, "self_bc_rows_total": 5}))
    (d / "final_eval.json").write_text(json.dumps(final))


def test_smoke_check_and_results_on_fake_runs() -> None:
    arms = ("ibrl_hard", "d_e1_hboot_nf", "x1_rand_sbc", "x1_prog_sbc", "x1_succ_sbc")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "smoke"
        for arm in arms:
            _fake_run(root / f"s0-{arm}", arm, 0, 200_000, 1.0)
        r = subprocess.run([sys.executable, str(ROOT / "experiments" / "exp_x1_smoke_check.py"), "--root", str(root)],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        # a mismatched random-matched count must fail
        p = root / "s0-x1_rand_sbc" / "metrics.jsonl"
        p.write_text(p.read_text().replace('"sbc/rows_added": 100', '"sbc/rows_added": 99', 1))
        r = subprocess.run([sys.executable, str(ROOT / "experiments" / "exp_x1_smoke_check.py"), "--root", str(root)],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 1 and "random rows != progress count" in r.stdout

        root = Path(tmp) / "formal"
        speeds = {"ibrl_hard": 1.0, "d_e1_hboot_nf": 1.0, "x1_rand_sbc": 1.0, "x1_prog_sbc": 1.6, "x1_succ_sbc": 1.1}
        for arm in arms:
            for s in (0, 1, 2):
                _fake_run(root / f"s{s}-{arm}", arm, s, 1_000_000, speeds[arm] + 0.01 * s)
        out = Path(tmp) / "out"
        r = subprocess.run([sys.executable, str(ROOT / "experiments" / "exp_x1_results.py"), "--root", str(root),
                            "--out", str(out)], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        res = json.loads((out / "results.json").read_text())
        v = res["verdicts"]
        assert res["complete"] and v["H1_weak"]["pass"] and v["H1_strong"]["pass"] and v["H2"]["pass"]
        assert v["H3"]["pass"] and v["H4"]["pass"] and v["go_to_exp_x2"]
        assert (out / "fig_exp_x1.png").exists() and "判讀" in (out / "results.md").read_text()


def test_gate_and_missing_evaluations(tmp_path):
    from experiments.exp_x1_progress_check import g3_pass
    from experiments.exp_x1_smoke_check import check_run
    from experiments.exp_x1_results import steps_to
    import numpy as np
    assert not g3_pass(19, 1) and g3_pass(20, .7) and not g3_pass(20, .69)
    assert steps_to(np.arange(4), np.zeros(4), .8) is None
    d = tmp_path / "s0-ibrl_hard"
    _fake_run(d, "ibrl_hard", 0, 200000, .7)
    (d / "metrics.jsonl").write_text("")
    (d / "final_eval.json").write_text("{}")
    fails = check_run(d, "ibrl_hard", 200000, 512)["fails"]
    assert "invalid final evaluation" in fails and "incomplete evaluations" in fails


def test_graph_indices_and_rollout_boundary():
    buf = SelfBCBuffer(256, 1, 1, torch.device("cpu"))
    idx = torch.zeros((16, 128), dtype=torch.long)
    buf.size = 127
    buf.graph_indices(idx, 128)
    assert (idx == 255).all() and buf.w[255] == 0
    buf.size = 128
    buf.graph_indices(idx, 128)
    assert (idx < 128).all()
    p = torch.zeros(51, 1)
    w, valid = progress_weights(p, 5, .3)
    assert valid[45] and not valid[46] and not w.any()
    rnd = SelfBCRound("progress", 50, 1, 1, 1, torch.device("cpu"), progress=_FirstFeature())
    for t in range(50):
        rnd.add_step(p[t:t+1], p[t:t+1], torch.tensor([t == 48]), torch.tensor([float(t==2)]))
    rnd.finish(torch.ones(1,1), torch.zeros(1))
    m = rnd.metrics()
    assert m["sbc/rescued_window_rows"] == m["sbc/lost_rows"] == m["sbc/rows_added"] == 1
    assert sum(m[f"sbc/{a}_{b}_rows"] for a in ("teacher","student") for b in ("success","failure")) == 1
