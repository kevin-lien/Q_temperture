"""Live status page for the running GPU experiments: results/running.md + results/running_fig.png (both gitignored).

  python experiments/running_status.py            # refresh once (CPU only, reads run folders)
  python experiments/running_status.py --loop 600 # refresh every 10 min while an experiment chain is alive

Covers EXP_B2 (15 formal runs + 3 ablations, 1M steps each) and the EXP_B3 chain queued behind it (BC teacher,
2 smoke runs, 6 formal runs). "renew running" = refresh this page now.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B2 = ROOT / "runs" / "tmp2" / "EXP_B2"
OUT_MD = ROOT / "results" / "running.md"
OUT_FIG = ROOT / "results" / "running_fig.png"
OUT_FIG_B3 = ROOT / "results" / "running_fig_b3.png"
OUT_FIG_B4 = ROOT / "results" / "running_fig_b4.png"
B4 = ROOT / "runs" / "tmp2" / "EXP_B4"
B4_SMOKE, B4_SPS = 50_000, 300.0     # B4 per-run wall rate guess until the smoke runs report their own average
B4_ARMS = ["ibrl_soft", "tiger_soft", "rand_rand", "rand_qboot", "q_randboot", "e1", "lqbc"]
B4_LABEL = {"ibrl_soft": "A IBRL soft", "tiger_soft": "B TIGER soft", "rand_rand": "C 隨機＋隨機",
            "rand_qboot": "D 隨機執行＋Q boot", "q_randboot": "E Q 執行＋隨機 boot", "e1": "F E1（ours）",
            "lqbc": "G Live Q-filter BC"}
B4_EN = {"ibrl_soft": "A IBRL soft", "tiger_soft": "B TIGER+IBRL soft (no pretrain)", "rand_rand": "C random exec + random boot",
         "rand_qboot": "D random exec + Q boot", "q_randboot": "E Q exec + random boot", "e1": "F E1 (ours)",
         "lqbc": "G Live Q-filter BC"}
B4_COLOR = {"ibrl_soft": "#257de0", "tiger_soft": "#f47230", "rand_rand": "#8d8d8d", "rand_qboot": "#7b61c9",
            "q_randboot": "#00b894", "e1": "#d63031", "lqbc": "#f2a600"}
B4_TEACHERS = [("flow", "flow BC（RL 用）"), ("mlp", "純 BC 單一動作"), ("mlp_chunk", "純 BC 20 步 chunk")]
B4_NODEMO = B4 / "cutin" / "ibrl_soft_nodemo-s0"      # cut-in row 67: A IBRL soft s0 with no demos in the replay
B4_N_ROWS = len(B4_TEACHERS) + 7 * 4 + 2 + 1          # teachers, smoke, formal, cut-in teachers 65-66, no-demo 67
OUT_FIG_B5 = ROOT / "results" / "running_fig_b5.png"
B5 = ROOT / "runs" / "tmp2" / "EXP_B5"
B5_NEW = ["explore", "gauss", "noteach"]
B5_ARMS = B4_ARMS + B5_NEW
B5_LABEL = {**B4_LABEL, "explore": "H Explore（ours）", "gauss": "I 高斯對照", "noteach": "J 無老師"}
B5_EN = {**B4_EN, "explore": "H Explore (ours, shell around teacher)", "gauss": "I Gauss around teacher (control)",
         "noteach": "J no teacher (demos only)"}
B6 = ROOT / "runs" / "tmp2" / "EXP_B6"
OUT_FIG_B6 = ROOT / "results" / "running_fig_b6.png"
B6_ARMS = ["noteach", "ibrl_soft", "ibrl_hard", "lqbc", "e1", "explore"]
B6_T = ["p50", "p25"]
B6_RANGE = {"p25": (0.20, 0.30), "p50": (0.45, 0.55)}
B6_CFG = {"B": "學習器 B（γ 0.99、n3、UTD 0.5）", "C": "學習器 C（γ 0.9、n1、UTD 0.125）"}
B6_LABEL = {"noteach": "J 無老師", "ibrl_soft": "A IBRL soft", "ibrl_hard": "K IBRL hard", "lqbc": "G LQBC",
            "e1": "F E1（ours）", "explore": "H Explore（ours）"}
B6_EN = {"noteach": "no teacher", "ibrl_soft": "IBRL soft", "ibrl_hard": "IBRL hard", "lqbc": "Live Q-filter BC",
         "e1": "E1 (ours)", "explore": "Explore (ours)"}
B6_COLOR = {"noteach": "#222222", "ibrl_soft": "#257de0", "ibrl_hard": "#00b894", "lqbc": "#f2a600", "e1": "#d63031",
            "explore": "#e84393"}
B52 = ROOT / "runs" / "tmp2" / "EXP_B5_2"
B52_RUN = B52 / "ibrl_soft_mlp200-s0"
OUT_FIG_B52 = ROOT / "results" / "running_fig_b5_2.png"
B5_COLOR = {**B4_COLOR, "explore": "#e84393", "gauss": "#2a9d8f", "noteach": "#222222"}
B3 = ROOT / "runs" / "tmp2" / "EXP_B3"
B3_SMOKE, B3_SPS = 60_000, 120.0   # B3 per-run wall rate guess until a run reports its own average
B3_BC_MIN = 35                      # BC train (200k updates) + 40 checkpoint evals + 512-episode confirm, minutes
# EXP_B3 rows in queue order: (key, stage, arm, seed, folder)
B3_JOBS = [("bc", "bc", None, None, None),
           ("smoke:ibrl:0", "smoke", "ibrl", 0, "smoke/ibrl-s0"), ("smoke:q2rl:0", "smoke", "q2rl", 0, "smoke/q2rl-s0"),
           *[(f"formal:{a}:{sd}", "formal", a, sd, f"formal/{a}-s{sd}") for sd in (0, 1, 2) for a in ("ibrl", "q2rl")]]
B3_LABEL = {"ibrl": "A IBRL 對照", "q2rl": "B Q2RL 實驗"}
B3_EN = {"ibrl": "A IBRL (control)", "q2rl": "B Q2RL (experiment)"}
B3_COLOR = {"ibrl": "#257de0", "q2rl": "#f47230"}
TZ = dt.timezone(dt.timedelta(hours=8))
BUDGET = 1_000_000
MAXC = 3
WALL_SPS = 265.0      # per-run wall-clock rate with 3 runs on GPU 1 (evals included), used for queued runs
LABEL = {"ibrl_soft": "A IBRL soft", "tiger_soft": "B TIGER+IBRL soft", "ibrl_hard": "C IBRL hard",
         "tiger_hard": "D TIGER+IBRL hard", "tiger_soft_nopre": "E TIGER+IBRL soft，無預訓練",
         "ibrl_soft_bc028": "拆解：A 用 0.28 老師（chunk 開環）", "ibrl_soft_w256": "拆解：A 寬度 256",
         "ibrl_soft_utd0125": "拆解：A UTD 0.125"}
COLOR = {"ibrl_soft": "#257de0", "tiger_soft": "#f47230", "ibrl_hard": "#00b894", "tiger_hard": "#f2a600",
         "tiger_soft_nopre": "#ee7fac", "ibrl_soft_bc028": "#7b61c9", "ibrl_soft_w256": "#2a9d8f",
         "ibrl_soft_utd0125": "#8d6e63"}
# queue order (E moved up on 2026-12-14 15:50, scheduler formal2)
FORMAL = ["ibrl_soft:0", "tiger_soft:0", "ibrl_hard:0", "tiger_hard:0", "ibrl_soft:1", "tiger_soft:1",
          "tiger_soft_nopre:0", "tiger_soft_nopre:1", "tiger_soft_nopre:2",
          "ibrl_hard:1", "tiger_hard:1", "ibrl_soft:2", "tiger_soft:2", "ibrl_hard:2", "tiger_hard:2"]
# display and queue order since 2026-12-14 15:53 (scheduler formal3): ablations, then seed 1, then seed 2
ORDER = ["ibrl_soft:0", "tiger_soft:0", "ibrl_hard:0", "tiger_hard:0", "ibrl_soft:1", "tiger_soft:1",
         "tiger_soft_nopre:0", "ibrl_soft_bc028:0", "ibrl_soft_w256:0", "ibrl_soft_utd0125:0",
         "tiger_soft_nopre:1", "ibrl_hard:1", "tiger_hard:1",
         "tiger_soft_nopre:2", "ibrl_soft:2", "tiger_soft:2", "ibrl_hard:2", "tiger_hard:2"]
ARMS = ["ibrl_soft", "tiger_soft", "ibrl_hard", "tiger_hard", "tiger_soft_nopre"]
EN = {"ibrl_soft": "A IBRL soft", "tiger_soft": "B TIGER+IBRL soft", "ibrl_hard": "C IBRL hard",
      "tiger_hard": "D TIGER+IBRL hard", "tiger_soft_nopre": "E TIGER+IBRL soft, no pretrain",
      "ibrl_soft_bc028": "A, teacher 0.28 (chunk open loop)", "ibrl_soft_w256": "A, width 256",
      "ibrl_soft_utd0125": "A, UTD 0.125"}
ABLATION = ["ibrl_soft_bc028:0", "ibrl_soft_w256:0", "ibrl_soft_utd0125:0"]
# cut-in since 2026-12-14 20:30 (scheduler run_exp_b2.sh _cutin): the three ablations again at seeds 1, 2, seed-major
ABL2 = [f"{a}:{sd}" for sd in (1, 2) for a in ("ibrl_soft_bc028", "ibrl_soft_w256", "ibrl_soft_utd0125")]
ABL_SHORT = {"ibrl_soft_bc028": "A 用 0.28 老師", "ibrl_soft_w256": "A 寬度 256", "ibrl_soft_utd0125": "A UTD 0.125"}


def now() -> dt.datetime:
    return dt.datetime.now(TZ)


def alive(pattern: str) -> bool:
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


def read_run(d: Path, budget: int = BUDGET, wall_sps: float = WALL_SPS) -> dict:
    """status: done / running / failed / queued, plus progress numbers."""
    r = {"dir": d, "status": "queued", "step": 0, "sps": None, "avg_sps": None, "dep": None, "stu": None,
         "rows": [], "eta": None}
    run_p, met_p = d / "run.json", d / "metrics.jsonl"
    if not run_p.exists():
        return r
    run = json.loads(run_p.read_text())
    rows = [json.loads(x) for x in met_p.read_text().splitlines() if x.strip()] if met_p.exists() else []
    rows = [x for x in rows if x["train_env_steps"] <= budget + 12_500]
    r["rows"] = rows
    if rows:
        last = rows[-1]
        r.update(step=last["train_env_steps"], dep=last.get("eval_deployed/success"),
                 stu=last.get("eval_student/success"))
        tr = [x for x in rows if x.get("perf/sps")]
        if tr:
            r.update(sps=tr[-1]["perf/sps"], avg_sps=tr[-1].get("perf/avg_sps"))
    if run.get("status") == "completed" or (d / "truncated.json").exists():
        r["status"] = "done"
    elif (d / "stopped.json").exists():
        r["status"] = "stopped"
    elif run.get("status") == "failed":
        r["status"] = "failed"
    else:
        r["status"] = "running"
        rate = r["avg_sps"] if (r["avg_sps"] and r["step"] >= min(200_000, budget // 3)) else wall_sps
        t_last = dt.datetime.fromtimestamp(met_p.stat().st_mtime, TZ) if met_p.exists() else now()
        r["eta"] = t_last + dt.timedelta(seconds=(budget - r["step"]) / rate + 60)
    return r


def schedule(runs: dict, b3: dict) -> None:
    """ETAs with one 3-slot pool on GPU 1: running jobs keep their slots; queued cut-in jobs (B3 BC, then the two
    smoke runs) take the next free slots before queued EXP_B2 runs; EXP_B3 formal runs come after EXP_B2's queue."""
    t0 = now()
    running = [r["eta"] for r in list(runs.values()) + list(b3.values()) if r["status"] == "running" and r["eta"]]
    slots = sorted(running)[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))
    meas = [b3[k]["avg_sps"] for k in ("smoke:ibrl:0", "smoke:q2rl:0") if b3[k]["status"] == "done" and b3[k]["avg_sps"]]
    rate = float(np.mean(meas)) if meas else B3_SPS     # measured smoke speed once smoke is done
    gate = t0                                           # BC must finish before smoke; smoke before B3 formal

    def take(r, dur, not_before):
        slots.sort()                                    # earliest free slot, no earlier than the gate
        r["eta"] = max(slots[0], not_before, t0) + dur
        slots[0] = r["eta"]
        return r["eta"]

    bc = b3["bc"]
    if bc["status"] == "queued":
        gate = take(bc, dt.timedelta(minutes=B3_BC_MIN), t0)
    elif bc["status"] == "running" and bc["eta"]:
        gate = bc["eta"]
    smoke_end = gate
    for key in ("smoke:ibrl:0", "smoke:q2rl:0"):
        r = b3[key]
        if r["status"] == "queued":
            smoke_end = max(smoke_end, take(r, dt.timedelta(seconds=B3_SMOKE / rate + 400), gate))
        elif r["status"] == "running" and r["eta"]:
            smoke_end = max(smoke_end, r["eta"])
    one = dt.timedelta(seconds=BUDGET / WALL_SPS + 120)
    b2_last = t0
    for job in ORDER:
        r = runs[job]
        if r["status"] == "queued":
            take(r, one, t0)
            b2_last = max(b2_last, r["eta"] - one)
    for job in ABL2:                                    # cut-in: next free slots, before B3 formal
        r = runs[job]
        if r["status"] == "queued":
            take(r, one, t0)
            b2_last = max(b2_last, r["eta"] - one)
    for key, stage, *_ in B3_JOBS:
        r = b3[key]
        if stage == "formal" and r["status"] == "queued":
            take(r, dt.timedelta(seconds=BUDGET / rate + 600), max(smoke_end, b2_last))


def mean_sd(group: list, key: str):
    """Mean and sample SD over the runs in `group` at each eval step (runs share the eval-step grid).
    Steps reached by only some runs use those runs; SD is NaN where fewer than 2 runs have the step."""
    vals: dict = {}
    for r in group:
        for x in r["rows"]:
            v = x.get(key)
            if v is not None:
                vals.setdefault(x["train_env_steps"], []).append(float(v))
    st = np.array(sorted(vals))
    mu = np.array([np.mean(vals[k]) for k in st])
    sd = np.array([np.std(vals[k], ddof=1) if len(vals[k]) > 1 else np.nan for k in st])
    return st, mu, sd


def plot(runs: dict) -> None:
    """One line per method = mean over its seeds, shaded band = ± sample SD (never one line per seed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bc = {}
    bce = B2 / "bc" / "bc_eval.json"
    if bce.exists():
        b = json.loads(bce.read_text())
        bc = {"step": b["step_mode"]["success_at_end"], "chunk": b["chunk_mode"]["success_at_end"]}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    groups = ((0, {a: [runs[j] for j in FORMAL if j.split(":")[0] == a] for a in ARMS}, "Formal runs"),
              (1, {"ibrl_soft": [runs[f"ibrl_soft:{sd}"] for sd in (0, 1, 2)],
                   **{j.split(":")[0]: [runs[j]] + [runs[k] for k in ABL2 if k.split(":")[0] == j.split(":")[0]]
                      for j in ABLATION}},
               "Ablations of A IBRL soft"))
    for row, arms, gname in groups:
        for col, (key, ttl) in enumerate((("eval_deployed/success", "deployed success"),
                                          ("eval_student/success", "student-alone success"))):
            ax = axes[row, col]
            for arm, group in arms.items():
                group = [r for r in group if r["rows"]]
                if not group:
                    continue
                st, mu, sd = mean_sd(group, key)
                k = sum(r["status"] == "running" for r in group)
                lab = f"{EN[arm]} (n={len(group)}" + (f", {k} running)" if k else ")")
                ax.plot(st / 1e6, mu, color=COLOR[arm], lw=2, label=lab)
                if len(group) > 1:
                    ax.fill_between(st / 1e6, mu - sd, mu + sd, color=COLOR[arm], alpha=0.18, lw=0)
            for name, ls in (("step", ":"), ("chunk", "--")):
                if name in bc:
                    ax.axhline(bc[name], color="#555555", ls=ls, lw=1,
                               label=f"BC teacher, {name} mode ({bc[name]:.2f})")
            ax.set_title(f"{gname}: {ttl}", fontsize=10)
            ax.set_ylim(-0.02, 1.04)
            ax.set_xlim(0, 1.0)
            ax.set_ylabel("Success rate")
            ax.grid(alpha=0.25, lw=0.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if row == 1:
                ax.set_xlabel("Environment training interactions (millions)")
        axes[row, 0].legend(fontsize=7.5, loc="lower right", frameon=True, framealpha=0.9)
    n_done = sum(r["status"] == "done" for r in runs.values())
    fig.suptitle(f"EXP_B2 StackCube | Mean ± sample SD over seeds | {n_done} of {len(runs)} runs complete | "
                 f"updated {now():%Y-%m-%d %H:%M}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=110)
    plt.close(fig)


def b3_runs() -> dict:
    """EXP_B3 rows: BC stage (from bc_eval.json / status / train.log) and the 8 runs (smoke budget 60k, formal 1M)."""
    status = (B3 / "status").read_text() if (B3 / "status").exists() else ""
    out = {}
    for key, stage, arm, seed, folder in B3_JOBS:
        if stage == "bc":
            r = {"status": "queued", "step": 0, "budget": 0, "sps": None, "avg_sps": None, "dep": None, "stu": None,
                 "rows": [], "eta": None, "note": ""}
            ev = B3 / "bc" / "bc_eval.json"
            if ev.exists():
                e = json.loads(ev.read_text())
                r.update(status="done" if e.get("pass") else "failed", dep=e.get("success"),
                         note=f"epoch {e.get('selected_epoch')}，{e.get('success', 0):.3f}"
                              + ("" if e.get("pass") else "，未過"))
            elif "BC train START" in status:
                r["status"] = "running"
                logp = B3 / "bc" / "train.log"
                ep = 0
                if logp.exists():
                    for line in logp.read_text().splitlines():
                        if line.startswith("{") and '"epoch"' in line:
                            ep = json.loads(line)["epoch"]
                phase = "選 checkpoint" if "selection START" in status else f"epoch {ep}/2000"
                r["note"] = phase
                started = [ln for ln in status.splitlines() if "BC train START" in ln][-1][:19]
                t_s = dt.datetime.strptime(started, "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ)
                r["eta"] = t_s + dt.timedelta(minutes=B3_BC_MIN)
            out[key] = r
            continue
        budget = B3_SMOKE if stage == "smoke" else BUDGET
        r = read_run(B3 / folder, budget, B3_SPS)
        r["budget"], r["note"] = budget, ""
        if r["status"] == "stopped":
            r["note"] = f"使用者暫停於 {fmt_k(json.loads((B3 / folder / 'stopped.json').read_text())['step'])}"
        if r["status"] == "running" and arm == "q2rl" and not r["rows"]:
            r["note"] = "rollout＋Q-Est"
        out[key] = r
    if "SMOKE PASS" in status:
        out["smoke:ibrl:0"]["note"] = out["smoke:q2rl:0"]["note"] = "smoke 過"
    elif "SMOKE CHECK FAIL" in status:
        out["smoke:ibrl:0"]["note"] = out["smoke:q2rl:0"]["note"] = "smoke 沒過"
    return out


def b3_plot(b3: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bce = B3 / "bc" / "bc_eval.json"
    bc = json.loads(bce.read_text()).get("success") if bce.exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (key, ttl) in zip(axes, (("eval_deployed/success", "deployed (gated) success"),
                                     ("eval_student/success", "RL policy alone (mode)"))):
        for arm in ("ibrl", "q2rl"):
            group = [b3[f"formal:{arm}:{sd}"] for sd in (0, 1, 2)]
            group = [r for r in group if r["rows"]]
            if not group:
                continue
            st, mu, sd = mean_sd(group, key)
            k = sum(r["status"] == "running" for r in group)
            ax.plot(st / 1e6, mu, color=B3_COLOR[arm], lw=2,
                    label=f"{B3_EN[arm]} (n={len(group)}" + (f", {k} running)" if k else ")"))
            if len(group) > 1:
                ax.fill_between(st / 1e6, mu - sd, mu + sd, color=B3_COLOR[arm], alpha=0.18, lw=0)
        if bc is not None:
            ax.axhline(bc, color="#555555", ls=":", lw=1, label=f"BC-RNN-GMM teacher ({bc:.2f})")
        ax.set_title(f"EXP_B3 formal: {ttl}", fontsize=10)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Environment interactions (millions)")
        ax.set_ylabel("Success rate")
        ax.grid(alpha=0.25, lw=0.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        if not ax.lines:
            ax.text(0.5, 0.5, "queued (no formal data yet)", ha="center", va="center", transform=ax.transAxes,
                    color="#777777")
    if axes[0].lines:
        axes[0].legend(fontsize=8, loc="lower right", frameon=True, framealpha=0.9)
    n_done = sum(b3[f"formal:{a}:{sd}"]["status"] == "done" for a in ("ibrl", "q2rl") for sd in (0, 1, 2))
    fig.suptitle(f"EXP_B3 StackCube Q2RL vs IBRL | Mean ± sample SD | {n_done} of 6 runs complete | "
                 f"updated {now():%Y-%m-%d %H:%M}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG_B3, dpi=110)
    plt.close(fig)


def _eta(r) -> str:
    if r["status"] in ("done", "failed") or r["eta"] is None:
        return "—"
    return f"~{r['eta']:%H:%M}" if r["eta"].date() == now().date() else f"~{r['eta']:%m-%d %H:%M}"


def _b3_row(no, r, stage, arm, seed, icon, f2) -> str:
    """One compact table row (short labels so it stays on one line); `icon` is the full status cell."""
    if stage == "bc":
        return f"| {no} | B3 | BC 老師 GMM | — | {icon} | — | — | — | — | {f2(r['dep'])} | — | {_eta(r)} | {r['note']} |"
    step = min(r["step"], r["budget"])
    sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
    avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
    name = "B3 smoke" if stage == "smoke" else "B3 正式"
    return (f"| {no} | {name} | {B3_LABEL[arm]} | {seed} | {icon} | {fmt_k(step)}/{fmt_k(r['budget'])} | "
            f"{100 * step / r['budget']:.0f}% | {sps} | {avg} | {f2(r['dep'])} | {f2(r['stu'])} | {_eta(r)} | {r['note']} |")


WORD = {"done": "完成", "running": "跑步中", "failed": "失敗", "queued": "排隊", "stopped": "暫停"}


def cutin_status(r: dict, mark: str) -> str:
    """Status cell of a cut-in job: queued -> `mark` + 排隊 (🔴 in the cut-in section, ⚠️ in its own table);
    running -> 🔄 跑步中; done -> ✅; failed -> ❌."""
    if r["status"] == "done":
        return "✅ 完成"
    if r["status"] == "failed":
        return "❌ 失敗"
    if r["status"] == "running":
        return "🔄 跑步中"                                # running: always the blue icon
    return f"{mark} {WORD[r['status']]}"


HEAD13 = ["| # | 實驗 | 方法 | seed | 狀態 | 已跑 / 目標 | 進度 | 當前 SPS | 平均 SPS | 最新部署成功率 | 學生成功率 | 預計完成 | 備註 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
ICON = {"done": "✅ 完成", "running": "🔄 跑步中", "failed": "❌ 失敗", "queued": "⏳ 排隊", "stopped": "⚠️ 暫停"}
F2 = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731


CUTIN = ["bc", "smoke:ibrl:0", "smoke:q2rl:0"]   # current cut-in jobs (keys of B3_JOBS); [] = none


def _abl_row(no, r, arm, seed, icon, note) -> str:
    step = min(r["step"], BUDGET)
    sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
    avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
    return (f"| {no} | B2 拆解 | {ABL_SHORT[arm]} | {seed} | {icon} | {fmt_k(step)}/{fmt_k(BUDGET)} | "
            f"{100 * step / BUDGET:.0f}% | {sps} | {avg} | {F2(r['dep'])} | {F2(r['stu'])} | {_eta(r)} | {note} |")


def abl_lines(runs: dict, first_no: int) -> list:
    """EXP_B2 ablation re-runs (seeds 1, 2): all cut-in jobs, so ⚠️ while queued and notes start with 插隊；."""
    lines = ["## EXP_B2 拆解補跑：三個拆解實驗的 seed 1、2（插隊實驗；和 A IBRL soft 的 3 個 seed 比）", ""] + HEAD13
    for i, job in enumerate(ABL2):
        arm, sd = job.split(":")
        lines.append(_abl_row(first_no + i, runs[job], arm, sd, cutin_status(runs[job], "⚠️"), "插隊；"))
    return lines + ["", "- 設定和 seed 0 的拆解一樣：0.28 老師 = BC chunk 開環；寬度 256（原本 1024）；UTD 0.125（每 8 步更新一次，原本 0.5）。",
                    "- 排程：`runs/tmp2/EXP_B2/status`（CUTIN）；圖在上面 EXP_B2 的下排，現在是各 seed 的平均 ± SD。", ""]


def cutin_lines(b3: dict, b3_first_no: int, runs: dict | None = None, abl_first_no: int = 0, b4_first_no: int = 0,
                b4: dict | None = None) -> list:
    """插隊實驗 section, always present. Lists unfinished cut-in jobs in red; the same jobs also stay, in normal colour,
    in their own experiment's table with the same # (both rows come from the same data, so they are in sync)."""
    lines = ["## 🔴 插隊實驗（優先於所有排隊中的 run；不會停掉正在跑的 run）", "",
             "有空位時，插隊實驗先開始，排隊中的 run 等它拿到位子後再繼續。這裡的列和下面各實驗表格裡同編號的列是同一個 run（同步）。", ""]
    no = {j[0]: b3_first_no + k for k, j in enumerate(B3_JOBS)}
    todo = [j for j in B3_JOBS if j[0] in CUTIN and b3[j[0]]["status"] != "done"]
    abl = [(abl_first_no + i, j) for i, j in enumerate(ABL2) if runs and runs[j]["status"] != "done"]
    b4t = [(b4_first_no + i, lab, b4_cutin_teacher(n)) for i, (n, lab) in enumerate(B4_CUTIN)] if b4_first_no else []
    b4t = [x for x in b4t if x[2]["status"] != "done"]
    nd = b4["cutin:nodemo"] if b4 and b4["cutin:nodemo"]["status"] != "done" else None
    if not todo and not abl and not b4t and not nd:
        return lines + ["目前沒有插隊實驗。", ""]
    lines += HEAD13
    for n, lab, t in b4t:
        lines.append(_b4_teacher_row(n, t, lab, cutin_status(t, "🔴"), t["note"] or "只看成功率，RL 不用"))
    if nd:
        lines.append(_nodemo_row(b4_first_no + len(B4_CUTIN), nd, cutin_status(nd, "🔴"),
                                 "和 B4 A 同設定（100 條 demo 的 0.35 老師），只是 replay 不放 demo"))
    for key, stage, arm, seed, _ in todo:
        r = b3[key]
        lines.append(_b3_row(no[key], r, stage, arm, seed, cutin_status(r, "🔴"), F2))
    for n, job in abl:
        arm, sd = job.split(":")
        lines.append(_abl_row(n, runs[job], arm, sd, cutin_status(runs[job], "🔴"), "B2 拆解補跑"))
    return lines + ["", "- 插隊旗標 `runs/tmp2/PRIORITY_WAITING` 存在時，排隊中的 run（含 EXP_B3 正式 run）都不會開始。", ""]


def b3_lines(b3: dict, first_no: int) -> list:
    lines = ["## EXP_B3：Q2RL vs IBRL（StackCube）⚠️ 使用者暫停（2026-12-15 10:34）", ""] + HEAD13
    for i, (key, stage, arm, seed, _) in enumerate(B3_JOBS):
        r = b3[key]
        icon = cutin_status(r, "⚠️") if key in CUTIN else ICON[r["status"]]   # ⚠️ replaces the icon (no red here)
        note = "插隊；" + r["note"] if key in CUTIN else r["note"]
        lines.append(_b3_row(first_no + i, {**r, "note": note}, stage, arm, seed, icon, F2))
    lines += ["", "- 對照組 A = IBRL，實驗組 B = Q2RL，各 3 個 seed（0、1、2），每個正式 run 1M 步；smoke 是 seed 0 各 60K 步。",
              "- 排隊中的 B3 run 用 smoke 實測的平均 SPS 推算完成時間；20:30 起 B3 正式 run 也會讓插隊實驗先跑。",
              "- ⚠️ 2026-12-15 10:34 使用者暫停 EXP_B3（為了先跑 EXP_B4）：q2rl s1、ibrl s2、q2rl s2 用 PID 停掉；沒有續跑用的 checkpoint，之後要跑得從頭開始。",
              "- 狀態檔：`runs/tmp2/EXP_B3/status`；計畫：`roadmap/EXP_B3_q2rl_vs_ibrl.md`。", "",
              "![running B3](running_fig_b3.png)", ""]
    return lines


GPU0_UUID = "GPU-e210c744-ce0f-b76f-fb00-ef838c014d81"
GPU1_UUID = "GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
CPU_LIMIT = 55.0   # AGENTS.md section 1: our programs together use at most 55% of the CPU


def resources() -> list:
    """Markdown lines: GPU 0 / GPU 1 / CPU use, mine vs total, and the lab-rule checks."""
    import os
    import psutil
    me = os.getuid()
    sh = lambda *c: subprocess.run(list(c), capture_output=True, text=True).stdout.strip()  # noqa: E731
    gpus = {}
    for line in sh("nvidia-smi", "--query-gpu=uuid,utilization.gpu,memory.used,memory.total",
                   "--format=csv,noheader,nounits").splitlines():
        u, util, used, tot = [x.strip() for x in line.split(",")]
        gpus[u] = {"util": util, "used": int(used), "total": int(tot), "mine": [], "others": []}
    for line in sh("nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                   "--format=csv,noheader,nounits").splitlines():
        pid, u, mem = [x.strip() for x in line.split(",")]
        try:
            proc = psutil.Process(int(pid))
            owner, uid = proc.username(), proc.uids().real
        except Exception:
            owner, uid = "?", -1
        if u in gpus:
            gpus[u]["mine" if uid == me else "others"].append((int(pid), owner, int(mem)))
    # CPU over a 3 s window: whole machine and the sum over my processes (in % of all cores)
    mine = [p for p in psutil.process_iter(["uids"]) if p.info["uids"] and p.info["uids"].real == me]
    for p in mine:
        try:
            p.cpu_percent(None)
        except Exception:
            pass
    total = psutil.cpu_percent(interval=3.0)
    my_cpu = 0.0
    for p in mine:
        try:
            my_cpu += p.cpu_percent(None)
        except Exception:
            pass
    my_cpu /= psutil.cpu_count()
    g0, g1 = gpus.get(GPU0_UUID, {}), gpus.get(GPU1_UUID, {})

    def gline(name, g):
        if not g:
            return f"| {name} | ? | ? | ? | ? |"
        mm = sum(m for _, _, m in g["mine"])
        oth = ", ".join(f"{o} pid {p} ({m} MiB)" for p, o, m in g["others"]) or "無"
        return (f"| {name} | {g['util']}% | {g['used']:,} / {g['total']:,} MiB | 我 {len(g['mine'])} 個程式、{mm:,} MiB | "
                f"{oth} |")
    ok = lambda c: "✅" if c else "❌"  # noqa: E731
    c_g0 = bool(g0) and not g0["mine"]
    c_both = not (g0.get("mine") and g1.get("mine"))
    c_cpu = my_cpu <= CPU_LIMIT
    c_g1 = bool(g1) and not g1["others"]
    lines = ["## 資源使用和實驗室守則檢查", "",
             "| 資源 | 使用率 | 記憶體（全部） | 我用的 | 別人的程式 |", "|---|---|---|---|---|",
             gline("GPU 0（學長的）", g0), gline("GPU 1（我們的）", g1),
             f"| CPU（{psutil.cpu_count()} 核） | 全機 {total:.0f}% | — | 我 {my_cpu:.1f}%（上限 {CPU_LIMIT:.0f}%） | — |", "",
             f"- {ok(c_g0)} GPU 0 上沒有我的程式",
             f"- {ok(c_both)} 沒有同時用 GPU 0 和 GPU 1",
             f"- {ok(c_cpu)} 我的 CPU 用量 {my_cpu:.1f}% ≤ {CPU_LIMIT:.0f}%",
             f"- {ok(c_g1)} GPU 1 沒有別人的程式（有的話我們的 run 可能被擠到或 OOM）",
             f"- **結論：{'沒有違反實驗室守則' if (c_g0 and c_both and c_cpu) else '有違反，需要立刻處理'}**", ""]
    return lines


def fmt_k(x) -> str:
    return f"{x / 1e3:,.0f}K"


# ---------------------------------------------------------------------------------------------- EXP_B4
B4_CUTIN = [(75, "flow BC（75 條 demo）"), (135, "flow BC（135 條 demo）")]   # cut-in rows 65, 66 (look only)


def b4_teacher(kind: str, sub: str = "teacher_d100", status_file: str = "status", tag: str = "", root: Path = B4) -> dict:
    d = root / sub / kind                                  # 100-demo teachers (the 50-demo try is in teacher/)
    tag = tag or kind
    r = {"status": "queued", "note": "", "dep": None, "eta": None}
    status = (root / status_file).read_text() if (root / status_file).exists() else ""
    status = status[status.rfind("CHAIN START"):] if "CHAIN START" in status else status   # current chain only
    ev = d / "ckpt_eval.json"
    if ev.exists():
        e = json.loads(ev.read_text())
        last = e.get("last", {})
        if e.get("pass"):
            r.update(status="done", dep=e.get("chosen_confirm"))
            same = e.get("chosen") == last.get("name")
            r["note"] = (f"最後 ckpt {last.get('success', 0):.2f}" + ("，在範圍內" if same else
                         f"，不在範圍 → 改用 {e['chosen'].replace('ckpt_s', '').replace('.pt', '')} 步"))
        else:
            r.update(status="failed", dep=last.get("success"), note=f"沒有 ckpt 在 0.30–0.50（最後 {last.get('success', 0):.2f}）")
    elif f"teacher select START {tag}" in status:
        r.update(status="running", note="挑選 checkpoint 中")
    elif f"teacher train START {tag}" in status:
        r["status"] = "running"
        logp = d / "train.log"
        step = 0
        if logp.exists():
            lines = [x for x in logp.read_text().splitlines() if x.startswith("{")]
            if lines:
                last = json.loads(lines[-1])
                step = last["step"]
                if step > 1000 and not (d / "train_done.json").exists():
                    t_log = dt.datetime.fromtimestamp(logp.stat().st_mtime, TZ)
                    r["eta"] = t_log + dt.timedelta(seconds=(100_000 - step) * last["elapsed_s"] / step + 600)
        r["note"] = "訓練完成，等挑選" if (d / "train_done.json").exists() else f"訓練 {step // 1000}K/100K 步"
    return r


def b4_cutin_teacher(n: int) -> dict:
    """Cut-in flow teacher from n demos: look only, so a selection outside 0.30-0.50 still counts as done."""
    r = b4_teacher("flow", f"teacher_d{n}", "cutin_status", f"d{n}")
    ev = B4 / f"teacher_d{n}" / "flow" / "ckpt_eval.json"
    if ev.exists():
        e = json.loads(ev.read_text())
        ck = {k: v.get("success_at_end") for k, v in e.get("checkpoints", {}).items()}
        best = max(ck, key=ck.get) if ck else None
        last = e.get("last", {})
        r.update(status="done", dep=e.get("chosen_confirm") if e.get("pass") else last.get("success"))
        r["note"] = (f"最後 {last.get('success', 0):.2f}；最高 {ck[best]:.2f}（{int(best[6:12]) // 1000}K 步）" if best else "")
        ok = e.get("pass") and 0.30 <= (e.get("chosen_confirm") or 0.0) <= 0.50   # 512-episode confirm counts
        r["note"] += "；有 ckpt 在 0.30–0.50" if ok else "；沒有 ckpt 在 0.30–0.50（512 回合確認）"
    return r


def _b4_teacher_row(no, t, lab, icon, note) -> str:
    return (f"| {no} | B4 老師 | {lab} | — | {icon} | — | — | — | — | {F2(t['dep'])} | — | {_eta(t)} | {note} |")


def b4_runs() -> dict:
    out = {}
    for a in B4_ARMS:
        r = read_run(B4 / "smoke" / f"{a}-s0", B4_SMOKE, B4_SPS)
        r["budget"] = B4_SMOKE
        out[f"smoke:{a}:0"] = r
    meas = [out[f"smoke:{a}:0"]["avg_sps"] for a in B4_ARMS
            if out[f"smoke:{a}:0"]["status"] == "done" and out[f"smoke:{a}:0"]["avg_sps"]]
    rate = float(np.mean(meas)) if meas else B4_SPS
    for sd in (0, 1, 2):
        for a in B4_ARMS:
            r = read_run(B4 / "formal" / f"{a}-s{sd}", BUDGET, rate)
            r["budget"] = BUDGET
            if r["status"] == "queued" and (B4 / "PAUSED").exists():
                r.update(status="stopped", note="使用者暫停（14:18），還沒開始")
            out[f"formal:{a}:{sd}"] = r
    out["_rate"] = rate
    r = read_run(B4_NODEMO, BUDGET, rate)
    r["budget"] = BUDGET
    out["cutin:nodemo"] = r
    return out


def b4_schedule(b4: dict, teachers: dict, other_running: list) -> None:
    """ETAs on the shared 3 slots: teachers -> smoke -> formal (seed-major)."""
    t0 = now()
    slots = sorted([e for e in other_running if e] + [r["eta"] for k, r in b4.items()
                                                      if k != "_rate" and r["status"] == "running" and r["eta"]])[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))
    gate = t0
    ft = teachers["flow"]
    if ft["status"] in ("queued", "running"):           # flow teacher training (+ 10 min selection) gates the RL runs
        gate = ft["eta"] or t0 + dt.timedelta(minutes=60)
    rate = b4["_rate"]

    def take(r, dur, not_before):
        slots.sort()
        r["eta"] = max(slots[0], not_before) + dur
        slots[0] = r["eta"]
        return r["eta"]
    smoke_end = gate
    for a in B4_ARMS:
        r = b4[f"smoke:{a}:0"]
        if r["status"] == "queued":
            smoke_end = max(smoke_end, take(r, dt.timedelta(seconds=B4_SMOKE / rate + 240), gate))
        elif r["status"] == "running" and r["eta"]:
            smoke_end = max(smoke_end, r["eta"])
    for sd in (0, 1, 2):
        for a in B4_ARMS:
            r = b4[f"formal:{a}:{sd}"]
            if r["status"] == "queued":
                take(r, dt.timedelta(seconds=BUDGET / rate + 600), smoke_end)


def _b4_row(no, r, stage, arm, seed) -> str:
    step = min(r["step"], r["budget"])
    sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
    avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
    name = "B4 smoke" if stage == "smoke" else "B4 正式"
    return (f"| {no} | {name} | {B4_LABEL[arm]} | {seed} | {ICON[r['status']]} | {fmt_k(step)}/{fmt_k(r['budget'])} | "
            f"{100 * step / r['budget']:.0f}% | {sps} | {avg} | {F2(r['dep'])} | {F2(r['stu'])} | {_eta(r)} | {r.get('note', '') if r['status'] == 'stopped' else ''} |")


def _nodemo_row(no, r, icon, note) -> str:
    step = min(r["step"], r["budget"])
    sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
    avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
    return (f"| {no} | B4 插隊 | A IBRL soft，replay 不放 demo | 0 | {icon} | {fmt_k(step)}/{fmt_k(r['budget'])} | "
            f"{100 * step / r['budget']:.0f}% | {sps} | {avg} | {F2(r['dep'])} | {F2(r['stu'])} | {_eta(r)} | {note} |")


def b4_lines(b4: dict, teachers: dict, first_no: int) -> list:
    teachers = {**teachers, **{f"d{n}": b4_cutin_teacher(n) for n, _ in B4_CUTIN}}
    pz = "　⚠️ 排程暫停（2026-12-15 14:18）：正在跑的 D、E、G s0 跑完就停" if (B4 / "PAUSED").exists() else ""
    lines = ["## EXP_B4：弱老師（30–50%，100 條 demo，老師和 replay 都用）下 7 種方法（StackCube，每個 run 1M 步；主要指標＝學生成功率）" + pz, "",
             "| # | 實驗 | 方法 | seed | 狀態 | 已跑 / 目標 | 進度 | 當前 SPS | 平均 SPS | 最新部署成功率 | 學生成功率 | 預計完成 | 備註 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    no = first_no
    for kind, lab in B4_TEACHERS:
        t = teachers[kind]
        lines.append(_b4_teacher_row(no, t, lab, ICON[t["status"]], t["note"]))
        no += 1
    for a in B4_ARMS:
        lines.append(_b4_row(no, b4[f"smoke:{a}:0"], "smoke", a, 0))
        no += 1
    for sd in (0, 1, 2):
        for a in B4_ARMS:
            lines.append(_b4_row(no, b4[f"formal:{a}:{sd}"], "formal", a, sd))
            no += 1
    for n, lab in B4_CUTIN:                              # cut-in rows: same # and data as in the cut-in section
        t = teachers[f"d{n}"]
        lines.append(_b4_teacher_row(no, t, lab, cutin_status(t, "⚠️"), "插隊；" + (t["note"] or "只看成功率，RL 不用")))
        no += 1
    lines.append(_nodemo_row(no, b4["cutin:nodemo"], cutin_status(b4["cutin:nodemo"], "⚠️"), "插隊；replay 不放 demo"))
    return lines + ["", "- 老師列的「最新部署成功率」欄＝老師一次取一個動作（step mode）的成功率；挑選規則：最後一個 checkpoint 在 0.30–0.50 就用，不在就往前挑（每 2.5K 步存一個）。50 條 demo 的第一次嘗試全部低於 0.30（flow 最高 0.21），已改成 100 條。",
                    f"- 排隊中的 run 用 {b4['_rate']:.0f} SPS 推算（smoke 跑完後改用實測）。A–E 的部署＝照該組規則混老師；F、G 部署只用學生（＝學生成功率）。",
                    "- 狀態檔：`runs/tmp2/EXP_B4/status`；計畫：`roadmap/EXP_B4_weak_teacher.md`；W&B group `EXP_B4`。", "",
                    "![running B4](running_fig_b4.png)", ""]


def b4_plot(b4: dict, teachers: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (key, ttl) in zip(axes, (("eval_student/success", "student alone (main metric)"),
                                     ("eval_deployed/success", "deployed (A-E: arm's own mixing rule)"))):
        for a in B4_ARMS:
            group = [b4[f"formal:{a}:{sd}"] for sd in (0, 1, 2)]
            group = [r for r in group if any(x.get(key) is not None for x in r["rows"])]
            if not group:
                continue
            st, mu, sd_ = mean_sd(group, key)
            k = sum(r["status"] == "running" for r in group)
            ax.plot(st / 1e6, mu, color=B4_COLOR[a], lw=2,
                    label=f"{B4_EN[a]} (n={len(group)}" + (f", {k} running)" if k else ")"))
            if len(group) > 1:
                ax.fill_between(st / 1e6, mu - sd_, mu + sd_, color=B4_COLOR[a], alpha=0.15, lw=0)
        nd = b4.get("cutin:nodemo")
        if nd and any(x.get(key) is not None for x in nd["rows"]):
            st, mu, _ = mean_sd([nd], key)
            ax.plot(st / 1e6, mu, color=B4_COLOR["ibrl_soft"], lw=2, ls="--",
                    label="A IBRL soft, NO demos in replay (cut-in, n=1" + (", running)" if nd["status"] == "running" else ")"))
        t = teachers.get("flow", {})
        if t.get("status") == "done" and t.get("dep") is not None:
            ax.axhline(t["dep"], color="#555555", ls=":", lw=1, label=f"flow teacher, step mode ({t['dep']:.2f})")
        ax.set_title(f"EXP_B4 formal: {ttl}", fontsize=10)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Environment interactions (millions)")
        ax.set_ylabel("Success rate")
        ax.grid(alpha=0.25, lw=0.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        if not ax.lines:
            ax.text(0.5, 0.5, "no formal data yet", ha="center", va="center", transform=ax.transAxes, color="#777777")
    if axes[0].lines:
        axes[0].legend(fontsize=7.5, loc="lower right", frameon=True, framealpha=0.9)
    n_done = sum(b4[f"formal:{a}:{sd}"]["status"] == "done" for a in B4_ARMS for sd in (0, 1, 2))
    fig.suptitle(f"EXP_B4 StackCube, weak teacher, 100 demos | Mean ± sample SD | {n_done} of 21 runs complete | "
                 f"updated {now():%Y-%m-%d %H:%M}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG_B4, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- EXP_B5
def b5_runs(rate0: float) -> dict:
    out = {}
    for a in B5_NEW:
        r = read_run(B5 / "smoke" / f"{a}-s0", B4_SMOKE, rate0)
        r["budget"] = B4_SMOKE
        out[f"smoke:{a}:0"] = r
    for sd in (0, 1, 2):
        for a in B5_ARMS:
            r = read_run(B5 / "formal" / f"{a}-s{sd}", BUDGET, rate0)
            r["budget"] = BUDGET
            if r["status"] == "queued" and (B5 / "PAUSED").exists():
                r.update(status="stopped", note="使用者暫停（16:49，讓位給 EXP_B6）")
            out[f"formal:{a}:{sd}"] = r
    meas = [r["avg_sps"] for k, r in out.items() if r["status"] == "done" and r["avg_sps"] and k.startswith("formal")]
    out["_rate"] = float(np.mean(meas)) if meas else rate0
    return out


def b5_schedule(b5: dict, teacher: dict, busy_etas: list) -> None:
    """ETAs on the shared 3 slots (after the runs already on GPU 1): teacher check -> smoke -> formal (seed-major)."""
    t0 = now()
    slots = sorted([e for e in busy_etas if e] + [r["eta"] for k, r in b5.items()
                                                  if k != "_rate" and r["status"] == "running" and r["eta"]])[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))
    rate = b5["_rate"]

    def take(r, dur, not_before):
        slots.sort()
        r["eta"] = max(slots[0], not_before) + dur
        slots[0] = r["eta"]
        return r["eta"]
    gate = t0
    if teacher["status"] in ("queued", "running"):
        gate = take(teacher, dt.timedelta(minutes=6), t0)
    smoke_end = gate
    for a in B5_NEW:
        r = b5[f"smoke:{a}:0"]
        if r["status"] == "queued":
            smoke_end = max(smoke_end, take(r, dt.timedelta(seconds=B4_SMOKE / rate + 240), gate))
        elif r["status"] == "running" and r["eta"]:
            smoke_end = max(smoke_end, r["eta"])
    for sd in (0, 1, 2):
        for a in B5_ARMS:
            r = b5[f"formal:{a}:{sd}"]
            if r["status"] == "queued":
                take(r, dt.timedelta(seconds=BUDGET / rate + 600), smoke_end)


def _b5_row(no, r, stage, arm, seed) -> str:
    step = min(r["step"], r["budget"])
    sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
    avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
    name = "B5 smoke" if stage == "smoke" else "B5 正式"
    return (f"| {no} | {name} | {B5_LABEL[arm]} | {seed} | {ICON[r['status']]} | {fmt_k(step)}/{fmt_k(r['budget'])} | "
            f"{100 * step / r['budget']:.0f}% | {sps} | {avg} | {F2(r['dep'])} | {F2(r['stu'])} | {_eta(r)} | "
            f"{r.get('note', '') if r['status'] == 'stopped' else ''} |")


def b5_lines(b5: dict, teacher: dict, first_no: int) -> list:
    pz = "　⚠️ 排程暫停（2026-12-15 16:49，讓位給 EXP_B6）" if (B5 / "PAUSED").exists() else ""
    lines = ["## EXP_B5：很爛的老師（約 0.1，50 條 demo）＋ Explore（StackCube，每個 run 1M 步；主要指標＝學生成功率）" + pz, ""] + HEAD13
    no = first_no
    t = teacher
    note = t["note"].replace("沒有 ckpt 在 0.30–0.50", "不在 0.05–0.15") if t["note"] else "沿用 B4 50 條 demo 的 flow 最後一個 ckpt，重新量成功率"
    lines.append(f"| {no} | B5 老師 | flow BC（50 條 demo） | — | {ICON[t['status']]} | — | — | — | — | {F2(t['dep'])} | — | "
                 f"{_eta(t)} | {note} |")
    no += 1
    for a in B5_NEW:
        lines.append(_b5_row(no, b5[f"smoke:{a}:0"], "smoke", a, 0))
        no += 1
    for sd in (0, 1, 2):
        for a in B5_ARMS:
            lines.append(_b5_row(no, b5[f"formal:{a}:{sd}"], "formal", a, sd))
            no += 1
    return lines + ["", "- A–G 和 EXP_B4 同規則；H Explore＝A 但老師那一步執行 a_T＋δ（xyz 距離 0.05–0.2、和老師方向夾角 ≤ 30°、夾爪照老師）；"
                    "I＝A 但 a_T 加平均距離相同的高斯噪音；J＝學生自己執行，完全不用老師（replay 只有 50 條 demo）。",
                    f"- smoke 只跑新的 H、I、J（A–G 在 B4 已經 smoke 過）。排隊中的 run 用 {b5['_rate']:.0f} SPS 推算。",
                    "- 狀態檔：`runs/tmp2/EXP_B5/status`；計畫：`roadmap/EXP_B5_explore.md`；W&B group `EXP_B5`。", "",
                    "![running B5](running_fig_b5.png)", ""]


def b5_plot(b5: dict, teacher: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (key, ttl) in zip(axes, (("eval_student/success", "student alone (main metric)"),
                                     ("eval_deployed/success", "deployed (A-E, H, I: arm's own mixing rule)"))):
        for a in B5_ARMS:
            group = [b5[f"formal:{a}:{sd}"] for sd in (0, 1, 2)]
            group = [r for r in group if any(x.get(key) is not None for x in r["rows"])]
            if not group:
                continue
            st, mu, sd_ = mean_sd(group, key)
            k = sum(r["status"] == "running" for r in group)
            ax.plot(st / 1e6, mu, color=B5_COLOR[a], lw=2, ls="--" if a in ("gauss", "noteach") else "-",
                    label=f"{B5_EN[a]} (n={len(group)}" + (f", {k} running)" if k else ")"))
            if len(group) > 1:
                ax.fill_between(st / 1e6, mu - sd_, mu + sd_, color=B5_COLOR[a], alpha=0.15, lw=0)
        if teacher.get("status") == "done" and teacher.get("dep") is not None:
            ax.axhline(teacher["dep"], color="#555555", ls=":", lw=1, label=f"flow teacher, step mode ({teacher['dep']:.2f})")
        ax.set_title(f"EXP_B5 formal: {ttl}", fontsize=10)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Environment interactions (millions)")
        ax.set_ylabel("Success rate")
        ax.grid(alpha=0.25, lw=0.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        if not ax.lines:
            ax.text(0.5, 0.5, "no formal data yet", ha="center", va="center", transform=ax.transAxes, color="#777777")
    if axes[0].lines:
        axes[0].legend(fontsize=7, loc="lower right", frameon=True, framealpha=0.9)
    n_done = sum(b5[f"formal:{a}:{sd}"]["status"] == "done" for a in B5_ARMS for sd in (0, 1, 2))
    fig.suptitle(f"EXP_B5 StackCube, very weak teacher, 50 demos | Mean ± sample SD | {n_done} of {3 * len(B5_ARMS)} "
                 f"runs complete | updated {now():%Y-%m-%d %H:%M}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG_B5, dpi=110)
    plt.close(fig)


def running_lines(tables: list, cut: list) -> list:
    """🔄 實驗中: a copy of every row that is running now, taken from the experiment tables below (same #, same
    text, so it stays in sync); a running cut-in job missing from those tables is taken from the cut-in section."""
    rows: dict = {}
    for src in (cut, tables):                            # experiment-table rows overwrite cut-in rows (same #)
        for ln in src:
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if ln.startswith("| ") and len(cells) >= 5 and cells[0].isdigit() and cells[4].startswith("🔄"):
                rows[int(cells[0])] = ln
    head = [f"## 🔄 實驗中（現在正在跑的 run：{len(rows)} 個；GPU 1 最多 {MAXC} 個 ManiSkill run）", ""]
    if not rows:
        return head + ["目前沒有正在跑的 run。", ""]
    return head + HEAD13 + [rows[k] for k in sorted(rows)] + [
        "", "- 這些列是從下面各實驗表格同步複製的（同一個 #、同一份資料）；跑完就會離開這一區。", ""]


# ---------------------------------------------------------------------------------------------- EXP_B5-2
def b52_run() -> dict:
    r = read_run(B52_RUN, BUDGET)
    r["budget"] = BUDGET
    ev = B52 / "teacher" / "ckpt_eval.json"
    r["teacher"] = json.loads(ev.read_text()).get("chosen_confirm") if ev.exists() else None
    st = (B52 / "status").read_text() if (B52 / "status").exists() else ""
    if r["status"] == "queued" and "teacher select START" in st and r["teacher"] is None:
        r["note"] = "重新量 MLP 老師中"
    return r


def _b52_row(no, r, icon, cut: bool) -> str:
    step = min(r["step"], r["budget"])
    sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
    avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
    t = f"MLP 老師 {r['teacher']:.2f}" if r["teacher"] is not None else (r.get("note") or "MLP 老師 0.46（舊的量法）")
    note = ("" if cut else "插隊；") + t + "，200 條 demo，寬 256"
    return (f"| {no} | B5-2 插隊 | A IBRL soft，MLP BC 老師 | 0 | {icon} | {fmt_k(step)}/{fmt_k(r['budget'])} | "
            f"{100 * step / r['budget']:.0f}% | {sps} | {avg} | {F2(r['dep'])} | {F2(r['stu'])} | {_eta(r)} | {note} |")


def b52_lines(r: dict, no: int) -> list:
    return ["## EXP_B5-2：老師換成 MLP BC，IBRL 會變慢嗎？（StackCube，200 條 demo，寬度 256）", ""] + HEAD13 + [
        _b52_row(no, r, cutin_status(r, "⚠️"), False), "",
        "- 和 EXP_B2 拆解「寬度 256」（flow 老師 0.62、200 條 demo、3 個 seed）同一個學習器、同一份 demo，只把老師換成舊的 IBRL 配方 MLP BC（`bc_demos200.pt`，3×1024、dropout 0.5，以前量到 0.46）。",
        "- 圖上一起畫：B2 寬度 256（flow 0.62，n=3）、B4 A（flow 0.35、100 條 demo，n=1）、B4 插隊（replay 不放 demo，n=1）。", "",
        "![running B5-2](running_fig_b5_2.png)", ""]


def b52_plot(r: dict, b4: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w256 = [read_run(B2 / "ablation" / f"ibrl_soft_w256-s{sd}") for sd in (0, 1, 2)]
    series = [(w256, "flow BC 0.62, 200 demos (EXP_B2 width 256)", "#257de0", "-"),
              ([r], "MLP BC (IBRL recipe), 200 demos (cut-in)", "#d63031", "-"),
              ([b4["formal:ibrl_soft:0"]], "flow BC 0.35, 100 demos (EXP_B4 A)", "#7b61c9", "-"),
              ([b4["cutin:nodemo"]], "flow BC 0.35, NO demos in replay (EXP_B4 cut-in)", "#8d8d8d", "--")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (key, ttl) in zip(axes, (("eval_student/success", "student alone (main metric)"),
                                     ("eval_deployed/success", "deployed (IBRL soft mixing)"))):
        for group, lab, col, ls in series:
            group = [g for g in group if any(x.get(key) is not None for x in g["rows"])]
            if not group:
                continue
            st, mu, sd_ = mean_sd(group, key)
            k = sum(g["status"] == "running" for g in group)
            ax.plot(st / 1e6, mu, color=col, lw=2, ls=ls, label=f"{lab} (n={len(group)}" + (f", {k} running)" if k else ")"))
            if len(group) > 1:
                ax.fill_between(st / 1e6, mu - sd_, mu + sd_, color=col, alpha=0.15, lw=0)
        ax.axhline(0.62, color="#257de0", ls=":", lw=1, label="flow teacher 0.62")
        if r["teacher"] is not None:
            ax.axhline(r["teacher"], color="#d63031", ls=":", lw=1, label=f"MLP teacher {r['teacher']:.2f}")
        ax.set_title(f"EXP_B5-2: {ttl}", fontsize=10)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Environment interactions (millions)")
        ax.set_ylabel("Success rate")
        ax.grid(alpha=0.25, lw=0.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].legend(fontsize=7, loc="lower right", frameon=True, framealpha=0.9)
    fig.suptitle(f"EXP_B5-2 StackCube, IBRL soft, flow vs MLP BC teacher | Mean ± sample SD | "
                 f"{int(r['status'] == 'done')} of 1 cut-in runs complete | updated {now():%Y-%m-%d %H:%M}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG_B52, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- EXP_B6
def _b6_status_text() -> str:
    return (B6 / "status").read_text() if (B6 / "status").exists() else ""


def b6_teachers() -> dict:
    st = _b6_status_text()
    out = {}
    tr = {"status": "queued", "dep": None, "eta": None, "note": ""}
    d = B6 / "teacher" / "train"
    if (d / "train_done.json").exists():
        tr.update(status="done", note="訓練完成（100K 步，每 1K 存一個）")
    elif "teacher train START" in st:
        tr["status"] = "running"
        logp = d / "train.log"
        step = 0
        if logp.exists():
            ls = [x for x in logp.read_text().splitlines() if x.startswith("{")]
            if ls:
                last = json.loads(ls[-1])
                step = last["step"]
                if step > 1000:
                    t_log = dt.datetime.fromtimestamp(logp.stat().st_mtime, TZ)
                    tr["eta"] = t_log + dt.timedelta(seconds=(100_000 - step) * last["elapsed_s"] / step)
        tr["note"] = f"訓練 {step // 1000}K/100K 步"
    out["train"] = tr
    for t in B6_T:
        r = {"status": "queued", "dep": None, "eta": None, "note": f"範圍 {B6_RANGE[t][0]:.2f}–{B6_RANGE[t][1]:.2f}"}
        ev = B6 / "teacher" / t / "ckpt_eval.json"
        if ev.exists():
            e = json.loads(ev.read_text())
            if e.get("pass"):
                r.update(status="done", dep=e.get("chosen_confirm"),
                         note=f"選 {int(e['chosen'][6:12]) // 1000}K 步；chunk mode {e.get('chunk_mode', {}).get('success_at_end', 0):.2f}")
            else:
                r.update(status="failed", note=f"沒有 ckpt 在 {B6_RANGE[t][0]:.2f}–{B6_RANGE[t][1]:.2f}")
        elif f"teacher select START {t}" in st:
            r.update(status="running", note="挑選 checkpoint 中")
        out[t] = r
    mx = {"status": "queued", "dep": None, "eta": None, "note": "老師混進其他動作後還剩多少成功率"}
    parts = []
    for t in B6_T:
        f = B6 / "teacher" / f"mix_{t}.json"
        if f.exists():
            pt = json.loads(f.read_text())["patterns"]
            parts.append(f"{t}：單獨 {pt['alone']['success_at_end']:.2f}／每步一半亂動 {pt['step_rand50']['success_at_end']:.2f}"
                         f"／每段一半 {pt['seg10_rand50']['success_at_end']:.2f}")
    if len(parts) == len(B6_T):
        mx.update(status="done", note="；".join(parts))
    elif "mixing test START" in st:
        mx.update(status="running", note="；".join(parts) or "量測中")
    out["mix"] = mx
    return out


def b6_runs() -> dict:
    out = {}
    for arm in ("ibrl_soft", "e1"):
        for cfg in ("B", "C"):
            r = read_run(B6 / "pilot" / cfg / f"{arm}-p50-s0", BUDGET)
            r["budget"] = BUDGET
            out[f"pilot:{arm}:{cfg}"] = r
    for sd in (0, 1, 2):
        for t in B6_T:
            for a in B6_ARMS:
                r = read_run(B6 / "formal" / f"{a}-{t}-s{sd}", BUDGET)
                r["budget"] = BUDGET
                out[f"formal:{a}:{t}:{sd}"] = r
    cf = B6 / "chosen_cfg"
    out["_cfg"] = cf.read_text().strip() if cf.exists() else None
    return out


def b6_schedule(b6: dict, te: dict, busy_etas: list) -> None:
    t0 = now()
    slots = sorted([e for e in busy_etas if e] + [r["eta"] for k, r in b6.items()
                                                  if not k.startswith("_") and r["status"] == "running" and r["eta"]])[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))

    def take(r, dur, not_before):
        slots.sort()
        r["eta"] = max(slots[0], not_before) + dur
        slots[0] = r["eta"]
        return r["eta"]
    gate = t0
    tr = te["train"]
    if tr["status"] == "queued":
        gate = take(tr, dt.timedelta(minutes=50), t0)
    elif tr["status"] == "running":
        gate = tr["eta"] or t0 + dt.timedelta(minutes=50)
    for k in B6_T:
        if te[k]["status"] in ("queued", "running"):
            gate = te[k]["eta"] = gate + dt.timedelta(minutes=12)
    if te["mix"]["status"] in ("queued", "running"):
        gate = te["mix"]["eta"] = gate + dt.timedelta(minutes=4)
    pend = gate
    for k in ("pilot:ibrl_soft:B", "pilot:ibrl_soft:C", "pilot:e1:B", "pilot:e1:C"):
        r = b6[k]
        if r["status"] == "queued":
            pend = max(pend, take(r, dt.timedelta(seconds=BUDGET / 400 + 600), gate))
        elif r["status"] == "running" and r["eta"]:
            pend = max(pend, r["eta"])
    for sd in (0, 1, 2):
        for t in B6_T:
            for a in B6_ARMS:
                r = b6[f"formal:{a}:{t}:{sd}"]
                if r["status"] == "queued":
                    take(r, dt.timedelta(seconds=BUDGET / 400 + 600), pend)


def _b6_row(no, r, name, method, seed, note="") -> str:
    step = min(r["step"], r["budget"])
    sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
    avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
    return (f"| {no} | {name} | {method} | {seed} | {ICON[r['status']]} | {fmt_k(step)}/{fmt_k(r['budget'])} | "
            f"{100 * step / r['budget']:.0f}% | {sps} | {avg} | {F2(r['dep'])} | {F2(r['stu'])} | {_eta(r)} | {note} |")


def b6_lines(b6: dict, te: dict, first_no: int) -> list:
    lines = ["## EXP_B6：學生沒有 demo，只能查詢爛老師（25%、50%）（StackCube；主要指標＝學生成功率）", ""] + HEAD13
    no = first_no
    for key, lab in (("train", "flow BC 訓練（200 條 demo）"), ("p25", "老師 p25 快照"), ("p50", "老師 p50 快照"),
                     ("mix", "老師混合量測")):
        t = te[key]
        lines.append(f"| {no} | B6 老師 | {lab} | — | {ICON[t['status']]} | — | — | — | — | {F2(t['dep'])} | — | "
                     f"{_eta(t)} | {t['note']} |")
        no += 1
    cfg = b6["_cfg"]
    for arm in ("ibrl_soft", "e1"):
        for c in ("B", "C"):
            note = B6_CFG[c] + ("，✅ 選用" if cfg == c else "")
            lines.append(_b6_row(no, b6[f"pilot:{arm}:{c}"], "B6 試驗", B6_LABEL[arm] + " p50", 0, note))
            no += 1
    for sd in (0, 1, 2):
        for t in B6_T:
            for a in B6_ARMS:
                r = b6[f"formal:{a}:{t}:{sd}"]
                linked = (B6 / "formal" / f"{a}-{t}-s{sd}").is_symlink()
                lines.append(_b6_row(no, r, "B6 正式", f"{B6_LABEL[a]} {t}", sd, "沿用試驗 run" if linked else ""))
                no += 1
    return lines + ["", "- 學生的 replay 一開始是空的，沒有 demo、沒有預訓練；200 條 demo 只拿來訓練老師（一個 flow BC，取成功率約 25%、50% 的快照）。",
                    f"- 先用 p50 老師試兩種學習器（試驗列），學生 AUC 高的那一種用在正式 run（目前：{B6_CFG.get(cfg, '還沒決定')}）。都學不到 0.10 就停下回報。",
                    "- 正式：6 組 × 2 個老師 × 3 個 seed，每個 1M 步，seed-major（seed → 老師 p50、p25 → 組）。",
                    "- 狀態檔：`runs/tmp2/EXP_B6/status`；計畫：`roadmap/EXP_B6_no_demo.md`；W&B group `EXP_B6`。", "",
                    "![running B6](running_fig_b6.png)", ""]


def b6_plot(b6: dict, te: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    key = "eval_student/success"
    ax = axes[0]
    for arm in ("ibrl_soft", "e1"):
        for c, ls in (("B", "-"), ("C", "--")):
            r = b6[f"pilot:{arm}:{c}"]
            if any(x.get(key) is not None for x in r["rows"]):
                st, mu, _ = mean_sd([r], key)
                ax.plot(st / 1e6, mu, color=B6_COLOR[arm], ls=ls, lw=2,
                        label=f"{B6_EN[arm]}, learner {c} (n=1" + (", running)" if r["status"] == "running" else ")"))
    ax.set_title("EXP_B6 pilot (teacher p50, seed 0): student alone", fontsize=10)
    for ax, t in zip(axes[1:], B6_T):
        for a in B6_ARMS:
            group = [b6[f"formal:{a}:{t}:{sd}"] for sd in (0, 1, 2)]
            group = [r for r in group if any(x.get(key) is not None for x in r["rows"])]
            if not group:
                continue
            st, mu, sd_ = mean_sd(group, key)
            k = sum(r["status"] == "running" for r in group)
            ax.plot(st / 1e6, mu, color=B6_COLOR[a], lw=2, label=f"{B6_EN[a]} (n={len(group)}" + (f", {k} running)" if k else ")"))
            if len(group) > 1:
                ax.fill_between(st / 1e6, mu - sd_, mu + sd_, color=B6_COLOR[a], alpha=0.15, lw=0)
        ax.set_title(f"EXP_B6 formal, teacher {t}: student alone (main metric)", fontsize=10)
    for i, ax in enumerate(axes):
        tk = "p50" if i < 2 else "p25"
        if te[tk]["dep"] is not None:
            ax.axhline(te[tk]["dep"], color="#555555", ls=":", lw=1, label=f"teacher {tk}, step mode ({te[tk]['dep']:.2f})")
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Environment interactions (millions)")
        ax.set_ylabel("Success rate")
        ax.grid(alpha=0.25, lw=0.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        if ax.lines:
            ax.legend(fontsize=7, loc="upper left", frameon=True, framealpha=0.9)
        else:
            ax.text(0.5, 0.5, "no data yet", ha="center", va="center", transform=ax.transAxes, color="#777777")
    n_done = sum(b6[f"formal:{a}:{t}:{sd}"]["status"] == "done" for a in B6_ARMS for t in B6_T for sd in (0, 1, 2))
    fig.suptitle(f"EXP_B6 StackCube, no demos for the student | Mean ± sample SD | {n_done} of 36 runs complete | "
                 f"updated {now():%Y-%m-%d %H:%M}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG_B6, dpi=110)
    plt.close(fig)


def update() -> bool:
    runs = {}
    for job in FORMAL:
        arm, s = job.split(":")
        runs[job] = read_run(B2 / "formal" / f"{arm}-s{s}")
    for job in ABLATION + ABL2:
        arm, s = job.split(":")
        runs[job] = read_run(B2 / "ablation" / f"{arm}-s{s}")
    b3 = b3_runs()
    schedule(runs, b3)
    teachers = {k: b4_teacher(k) for k, _ in B4_TEACHERS}
    b4 = b4_runs()
    other = [r["eta"] for r in list(runs.values()) + list(b3.values()) if r["status"] == "running"]
    b4_schedule(b4, teachers, other)
    b4_plot(b4, teachers)
    b3_plot(b3)
    b4_first = len(ORDER) + len(B3_JOBS) + len(ABL2) + 1
    b5_first = b4_first + B4_N_ROWS
    b5_teacher = b4_teacher("flow", "teacher", "status", "flow", root=B5)
    b5 = b5_runs(b4["_rate"])
    busy_etas = [r["eta"] for k, r in b4.items() if k != "_rate" and r["status"] == "running"]
    b5_schedule(b5, b5_teacher, busy_etas)
    b5_plot(b5, b5_teacher)
    b52 = b52_run()
    b52_no = b5_first + 1 + len(B5_NEW) + 3 * len(B5_ARMS)          # row 102
    b52_plot(b52, b4)
    b6_first = b52_no + 1                                           # row 103
    b6_te = b6_teachers()
    b6 = b6_runs()
    b6_schedule(b6, b6_te, [r["eta"] for k, r in b5.items() if k != "_rate" and r["status"] == "running"])
    b6_plot(b6, b6_te)
    # order: cut-in jobs, then the experiment that is running / queued, then the resource check,
    # then the paused experiments (tables and figures), last the finished EXP_B2 pointer
    cut = cutin_lines(b3, len(ORDER) + 1, runs, len(ORDER) + len(B3_JOBS) + 1, b4_first + len(B4_TEACHERS) + 7 * 4, b4)
    active = b6_lines(b6, b6_te, b6_first)
    finished_b52 = b52_lines(b52, b52_no)
    if b52["status"] != "done":                                     # cut-in section row (same # and data)
        add = _b52_row(b52_no, b52, cutin_status(b52, "🔴"), True)
        if "目前沒有插隊實驗。" in cut:
            i = cut.index("目前沒有插隊實驗。")
            cut = cut[:i] + HEAD13 + [add] + cut[i + 1:]
        else:
            j = max(k for k, ln in enumerate(cut) if ln.startswith("| "))
            cut = cut[:j + 1] + [add] + cut[j + 1:]
    paused = b5_lines(b5, b5_teacher, b5_first) + b4_lines(b4, teachers, b4_first) + b3_lines(b3, len(ORDER) + 1)
    lines = [f"# 正在跑的實驗（running）", "",
             f"**上次更新：{now():%Y-%m-%d %H:%M:%S}（台北）**　自動每 10 分鐘更新；說「renew running」會立刻更新。", "",
             *cut, *running_lines(active + paused + finished_b52, cut),
             "# ⏳ 待跑的實驗（這一組還有 run 在排隊或在跑；剛跑完的也在這裡）", "", *active, *resources(),
             "", "# ⚠️ 已暫停的實驗", "", *paused,
             "# ✅ 已跑完的實驗", "", *finished_b52,
             "## EXP_B2：✅ 已完成（1–18 列和拆解補跑 28–33 列），結果移到 [`results/README.md`](README.md#exp_b2tigeribrl-對-ibrl)、[`EXP_B2/summary.md`](EXP_B2/summary.md)", ""]
    OUT_MD.write_text("\n".join(lines))
    return any(r["status"] in ("running", "queued") for r in list(runs.values()) + list(b3.values()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0, help="refresh every N seconds while an EXP_B2/B3 chain is alive")
    args = ap.parse_args()
    update()
    while args.loop:
        time.sleep(args.loop)
        update()
        if not (alive("scripts/run_exp_b2.sh _") or alive("scripts/run_exp_b3.sh _") or alive("scripts/run_exp_b4.sh _")
                or alive("scripts/run_exp_b5.sh _") or alive("scripts/run_exp_b6.sh _")):
            break


if __name__ == "__main__":
    main()
