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
import re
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
    if (B6 / "PAUSED").exists():
        for k, r in out.items():
            if r["status"] == "queued":
                r.update(status="stopped", note="使用者暫停（23:36，只跑 EXP_B7）")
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
    pz = "　⚠️ 使用者暫停（2026-12-15 23:36，只跑 EXP_B7）" if (B6 / "PAUSED").exists() else ""
    lines = [f"## EXP_B6：學生沒有 demo，只能查詢爛老師（25%、50%）（StackCube；主要指標＝學生成功率）{pz}", ""] + HEAD13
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
                    "- 狀態檔：`runs/tmp2/EXP_B6/status`；計畫：`roadmap/EXP_B6_no_demo.md`；W&B group `EXP_B6`。",
                    *(["- ⚠️ 2026-12-15 23:36 使用者暫停（只跑 EXP_B7）：正在跑的 e1 p25 s0、explore p25 s0 用 PID 停掉（各約 25%），"
                       "資料夾改名 `*.stopped-233601`，之後從頭跑。續跑：`bash scripts/run_exp_b6.sh queue`（會跳過已完成的 run）。"]
                      if (B6 / "PAUSED").exists() else []), "",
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


# ---------------------------------------------------------------------------------------------- EXP_B7
B7 = ROOT / "runs" / "tmp2" / "EXP_B7"
OUT_STORAGE = ROOT / "results" / "running_storage.md"   # paused experiments (user 2026-12-15 23:36: keep them out of running.md)
OUT_FIG_B7 = ROOT / "results" / "running_fig_b7.png"
B7_ARMS = ["ibrl_soft", "e1", "lqbc"]
B7_FIRST = 147                       # EXP_B6 uses rows 103-146
B7_LABEL = {"ibrl_soft": "A IBRL soft", "e1": "F E1（ours）", "lqbc": "G LQBC", "noteach": "J 純 TD3"}
B7_EN = {"ibrl_soft": "IBRL soft", "e1": "E1 (ours)", "lqbc": "Live Q-filter BC", "noteach": "TD3 + demos, no teacher"}
B7_COLOR = {"ibrl_soft": "#257de0", "e1": "#d63031", "lqbc": "#f2a600", "noteach": "#222222"}


B7_TEACHER_NS = ["25", "10", "50"]       # rows 147-149 (order they were made)
B7_NS = ["10", "25", "50"]               # user 2026-12-15 23:50: N = 10, 25, 50 (no 40), seeds 0, 1, 2
B7_EXTRA_N = "20"                        # user 2026-12-15 23:55: extra N = 20, seeds 0-2, after row 176
B7_SEEDS = ["0", "1", "2"]
B7_X5 = "25_x5"                          # user 2026-12-16 00:00: cut-in, 25 demos, exp5-like learner, rows 187-195
B7_X5_LABEL = "γ 0.9, n-step 1, UTD 0.125, lr 3e-4"
B7_PLOT_NS = ["10", "20", "25", "50", B7_X5]
B7_MIN = {"ibrl_soft": 46, "e1": 36, "lqbc": 36, "noteach": 34}   # measured wall minutes per 1M-step run, 3 runs in parallel
B7_X5_MIN = 14                                     # exp5 learner (UTD 0.125): measured ~2000 SPS at 3 in parallel
B7_SELECT_MIN = 5                                  # teacher select (GPU, 22 snapshots x 128 + 512 episodes)
B7_TRAIN_MIN = 26                                  # MLP BC teacher, 40K steps on the CPU


def b7_plan() -> list:
    """Fixed plan, also the launch order: teachers 147-149 (cut-in jobs), the runs seed-major (seed -> N -> arm,
    normal jobs), then the extra N = 20 (teacher cut-in, then seeds 0-2): [("teacher", n) | ("run", arm, n, seed)]."""
    plan = [("teacher", n) for n in B7_TEACHER_NS]
    for s in B7_SEEDS:
        for n in B7_NS:
            plan += [("run", a, n, s) for a in B7_ARMS]
    plan.append(("teacher", B7_EXTRA_N))
    for s in B7_SEEDS:
        plan += [("run", a, B7_EXTRA_N, s) for a in B7_ARMS]
    for s in B7_SEEDS:                                   # cut-in jobs (own chain, `run_exp_b7.sh x5`)
        plan += [("run", a, B7_X5, s) for a in B7_ARMS]
    plan += [("run", "noteach", "25", s) for s in B7_SEEDS]   # cut-in, after x5 (`run_exp_b7.sh td3`), rows 196-198
    return plan


def _b7_cut(item) -> bool:   # cut-in: the teachers, and seed 0 of the exp5-learner and TD3 groups (00:06 reorder)
    return item[0] == "teacher" or ((item[2] == B7_X5 or item[1] == "noteach") and item[3] == "0")


def b7_launch_order(st: str) -> list:
    """Plan items in the order the last job-list chain starts them (user 2026-12-16 00:06: seed 0 first)."""
    m = [x for x in re.findall(r"CHAIN START \(jobs\): (.*?), arms", st) if "ext:" not in x]
    out = []
    for j in (m[-1].split() if m else []):
        if j.startswith(("!", "ext:", "smoke", "td3x5:")):                 # EXP_B7-2 jobs (own table)
            continue
        if j.startswith("T"):
            out.append(("teacher", j[1:]))
        elif j.startswith("x5:"):
            _, n, sd = j.split(":")
            out += [("run", a, f"{n}_x5", sd) for a in B7_ARMS]
        elif j.startswith("td3:"):
            _, n, sd = j.split(":")
            out.append(("run", "noteach", n, sd))
        elif ":" in j:
            n, sd = j.split(":")
            out += [("run", a, n, sd) for a in B7_ARMS]
    return out


def b7_schedule(b7: dict) -> None:
    """ETAs: one 3-slot pool on GPU 1 (only B7 runs now). One chain starts jobs one at a time in its launch order
    (>= 45 s apart); a teacher select takes a slot for B7_SELECT_MIN; an N's runs start after its teacher."""
    t0 = now()
    running = [r["eta"] for k, r in b7.items() if k.startswith("r:") and r["status"] == "running" and r["eta"]]
    slots = sorted(running)[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))
    st = (B7 / "status").read_text() if (B7 / "status").exists() else ""
    m = re.findall(r"^(\S+ \S+) CHAIN START \(jobs\): (?!.*ext:)", st, re.M)
    chain_t = dt.datetime.strptime(m[-1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ) if m else t0
    prev = t0 - dt.timedelta(minutes=1)
    ready = {n: t0 for n in B7_TEACHER_NS + [B7_EXTRA_N] if b7[f"t:{n}"]["status"] == "done"}
    for item in b7_launch_order(st):
        if item[0] == "teacher":
            n = item[1]
            t = b7[f"t:{n}"]
            if t["status"] == "done":
                continue
            trained = (B7 / "teacher" / f"d{n}" / "snapshots" / "step0040000.pt").exists()
            nb = max(prev, t0 if trained else chain_t + dt.timedelta(minutes=B7_TRAIN_MIN))
            if f"teacher select START mlp d{n} " in st:
                t["eta"] = t0 + dt.timedelta(minutes=B7_SELECT_MIN)
            else:
                slots.sort()
                start = max(slots[0], nb)
                t["eta"] = start + dt.timedelta(minutes=B7_SELECT_MIN)
                slots[0] = t["eta"]
                prev = start
            ready[n] = t["eta"]
            continue
        _, a, n, s_ = item
        r = b7.get(f"r:{a}:{n}:{s_}")
        if r is None or r["status"] != "queued":
            continue
        slots.sort()
        start = max(slots[0], prev + dt.timedelta(seconds=45), ready.get(n.split("_")[0], t0))
        r["eta"] = start + dt.timedelta(minutes=B7_X5_MIN if n == B7_X5 else B7_MIN[a])
        slots[0] = r["eta"]
        prev = start


def b7_teacher(n: str) -> dict:
    st = (B7 / "status").read_text() if (B7 / "status").exists() else ""
    r = {"status": "queued", "dep": None, "stu": None, "eta": None, "note": ""}
    ev = B7 / "teacher" / f"d{n}" / "ckpt_eval.json"
    if ev.exists():
        e = json.loads(ev.read_text())
        if e.get("pass"):
            r.update(status="done", dep=e.get("chosen_confirm"),
                     note=f"最好的快照 {e['chosen'].replace('ckpt_s', '').replace('.pt', '')} 步，"
                          f"success_once {e['step_mode']['success_once']:.2f}")
        else:
            r.update(status="failed", note="所有快照都是 0 成功")
    elif f"teacher select START mlp d{n} " in st:
        r.update(status="running", note="GPU 挑最好的快照")
    elif (B7 / "teacher" / f"d{n}" / "snapshots" / "step0040000.pt").exists() and \
            (got := re.search(rf"pick: N = (\d+) for seed \d+ \(first teacher >= [\d.]+ among [\d ]*\b{n}\b", st)):
        r.update(status="done", note=f"沒挑快照（已選 N = {got.group(1)}）")
    elif (B7 / "teacher" / f"d{n}" / "snapshots" / "step0040000.pt").exists():
        r.update(note="CPU 訓練完，等 GPU 挑快照")
    elif f"teacher train START mlp d{n} " in st:
        snaps = len(list((B7 / "teacher" / f"d{n}" / "snapshots").glob("step*.pt")))
        r.update(status="running", note=f"CPU 訓練中（{snaps} / 22 個快照）")
    return r


def b7_data() -> dict:
    out = {"_plan": b7_plan()}
    for item in out["_plan"]:
        if item[0] == "teacher":
            out[f"t:{item[1]}"] = b7_teacher(item[1])
        else:
            _, a, n, s = item
            r = read_run(B7 / f"d{n}" / f"{a}-s{s}", BUDGET)
            r["budget"] = BUDGET
            out[f"r:{a}:{n}:{s}"] = r
    for n in B72_TD3 + [B72_TD3_50]:                      # EXP_B7-2 cut-in TD3 runs (1M): plotted with B7
        for s in B7_SEEDS:
            r = read_run(B7 / f"d{n}" / f"noteach-s{s}", BUDGET)
            r["budget"] = BUDGET
            out[f"r:noteach:{n}:{s}"] = r
    return out


def _b7_rows(b7: dict, mark: str) -> list:
    """(#, row) for every planned B7 job; mark = 🔴 (cut-in section) or ⚠️ (own table) for queued jobs."""
    rows = []
    for i, item in enumerate(b7["_plan"]):
        no = B7_FIRST + i
        if item[0] == "teacher":
            t = b7[f"t:{item[1]}"]
            dep = "—" if t["dep"] is None else f"{t['dep']:.3f}"
            rows.append((no, t, f"| {no} | B7 老師 | MLP BC（{item[1]} 條 demo） | — | {cutin_status(t, mark)} | — | — | — | — | "
                             f"{dep} | — | {_eta(t)} | 插隊；{t['note'] or '最好的快照'} |"))
        else:
            _, a, n, s = item
            r = b7[f"r:{a}:{n}:{s}"]
            step = min(r["step"], BUDGET)
            sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
            avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
            if a == "noteach":                                                                 # cut-in if seed 0
                st_ = cutin_status(r, mark) if s == "0" else ICON[r["status"]]
                rows.append((no, r, f"| {no} | B7 25 demo | {B7_LABEL[a]} | {s} | {st_} | "
                                    f"{fmt_k(step)}/{fmt_k(BUDGET)} | {100 * step / BUDGET:.0f}% | {sps} | {avg} | — | "
                                    f"{F2(r['stu'])} | {_eta(r)} | {'插隊；' if s == '0' else ''}demo 在 replay、不用老師 |"))
                continue
            if n == B7_X5:                                                                             # cut-in
                st_ = cutin_status(r, mark) if s == "0" else ICON[r["status"]]
                rows.append((no, r, f"| {no} | B7 25 demo exp5 參數 | {B7_LABEL[a]} | {s} | {st_} | "
                                    f"{fmt_k(step)}/{fmt_k(BUDGET)} | {100 * step / BUDGET:.0f}% | {sps} | {avg} | — | "
                                    f"{F2(r['stu'])} | {_eta(r)} | {'插隊；' if s == '0' else ''}γ0.9 n1 UTD0.125 lr3e-4 |"))
                continue
            rows.append((no, r, f"| {no} | B7 {n} demo | {B7_LABEL[a]} | {s} | {ICON[r['status']]} | "     # normal run
                                f"{fmt_k(step)}/{fmt_k(BUDGET)} | {100 * step / BUDGET:.0f}% | {sps} | {avg} | — | "
                                f"{F2(r['stu'])} | {_eta(r)} | {n} 條 demo：老師＋replay |"))
    return rows


def b7_cutin_rows(b7: dict) -> list:   # cut-in jobs: the teachers and the exp5-learner runs
    return [row for (no, r, row), it in zip(_b7_rows(b7, "🔴"), b7["_plan"]) if _b7_cut(it) and r["status"] != "done"]


def b7_lines(b7: dict) -> list:
    if not b7["_plan"]:
        return []
    lines = ["## EXP_B7：很少的 demo（同一批 demo 訓練 MLP 老師、也放進 replay）（StackCube；主要指標＝學生成功率）", ""] + HEAD13
    lines += [row for _, _, row in _b7_rows(b7, "⚠️")]
    return lines + ["", "- 排程（00:06 起，使用者要求 seed 0 優先）：seed 0 全部先跑（exp5 參數 → 純 TD3 → N = 50 → N = 20），再 seed 1、seed 2（每個 seed：exp5 參數 → 純 TD3 → N = 10、25、50、20）。",
                    "- 插隊：老師（訓練＋挑快照），以及 exp5 參數和純 TD3 的 seed 0；其他是一般排程。",
                    "- 組別：A IBRL soft（對照）、F E1（ours）、G LQBC（ours）；同一批 N 條 demo 訓練 MLP BC 老師、也放進 replay；每個 run 1M 步。",
                    "- 學習器：γ 0.99、n-step 3、UTD 0.5、lr 1e-4、256 envs；187–195 是插隊的 exp5 參數版本（N = 25，γ 0.9、n-step 1、UTD 0.125、lr 3e-4）。",
                    "- 狀態檔：`runs/tmp2/EXP_B7/status`；計畫：`roadmap/EXP_B7_few_demo.md`；W&B group `EXP_B7`。", "",
                    "![running B7](running_fig_b7.png)", ""] + b7_setting_lines()


B7_SETTINGS = [  # (dir, title, learner, teacher success, arms, rows)
    ("d10", "設定 1：N = 10 demo", "學習器 B（γ 0.99、n-step 3、UTD 0.5、lr 1e-4）", "0.002", "A IBRL soft、F E1、G LQBC", "147–176 中的 N = 10 列"),
    ("d20", "設定 2：N = 20 demo", "學習器 B（γ 0.99、n-step 3、UTD 0.5、lr 1e-4）", "0.004", "A IBRL soft、F E1、G LQBC", "177–186"),
    ("d25", "設定 3：N = 25 demo", "學習器 B（γ 0.99、n-step 3、UTD 0.5、lr 1e-4）", "0.004", "A IBRL soft、F E1、G LQBC、J 純 TD3（demo 在 replay、無老師）", "147–176 中的 N = 25 列、196–198"),
    ("d50", "設定 4：N = 50 demo", "學習器 B（γ 0.99、n-step 3、UTD 0.5、lr 1e-4）", "0.059", "A IBRL soft、F E1、G LQBC", "147–176 中的 N = 50 列"),
    ("d25_x5", "設定 5：N = 25 demo，exp5 參數", "exp5 學習器（γ 0.9、n-step 1、UTD 0.125、lr 3e-4）", "0.004", "A IBRL soft、F E1、G LQBC", "187–195"),
]


def b7_setting_lines() -> list:
    """One section per B7 setting, each with its own large figure from results/EXP_B7/."""
    lines = ["### EXP_B7 五個設定（每個設定一張大圖：左＝學生成功率，右＝老師執行比例；3 seeds，Mean ± sample SD）", "",
             "| 設定 | demo N | 學習器 | 老師成功率 | 組別 |", "|---|---|---|---|---|"]
    for i, (d, title, learner, teach, arms, _) in enumerate(B7_SETTINGS, 1):
        lines.append(f"| {i} | {d[1:].split('_')[0]} | {learner} | {teach} | {arms} |")
    lines.append("")
    for d, title, learner, teach, arms, rows in B7_SETTINGS:
        lines += [f"#### {title}", "",
                  f"- 學習器：{learner}；256 envs；每個 run 1M 步。",
                  f"- 老師：同一批 demo 訓練的 MLP BC，成功率 {teach}；demo 也放進學生 replay。",
                  f"- 組別：{arms}；表格列：{rows}。", "",
                  f"![B7 {d}](EXP_B7/fig_{d}.png)", ""]
    return lines


# ---------------------------------------------------------------------------------------------- EXP_B7-2
# user 2026-12-16 08:40: cut-in plain TD3 (noteach, 1M) for settings 2 (N = 20) and 5 (N = 25, exp5 learner), seeds
# 0-2; then normal runs extend to 2M: settings 2 and 5 (IBRL, E1, LQBC first, then their TD3) and setting 3 (N = 25).
# An extension copies the 1M run to runs/tmp2/EXP_B7/2m/ and resumes its last checkpoint (908.8K) to 2M with
# 2M-row replay / label buffers. Row 199 is a short resume smoke test (cut-in).
B72_FIRST = 199
B72_ROOT = B7 / "2m"
B72_SMOKE = B7 / "2m_smoke" / "d25_x5" / "lqbc-s0"
B72_SMOKE_STEPS = 935_000
B72_STEPS = 2_000_000
B72_TD3 = ["20", B7_X5]
B72_DIRS = ["20", "25", B7_X5]
B72_TD3_50 = "50"                                     # user 2026-12-16 08:50: cut-in TD3 for N = 50 too (1M), rows 242-244
B72_FROM = 908_800                                    # last 1M-run checkpoint (episode end before 1M)
B72_X5_MIN = 16                                       # exp5 learner, measured 14-17 min per 1M at 3 in parallel
OUT_FIG_B72 = ROOT / "results" / "running_fig_b7_2m.png"


def b72_plan() -> list:
    """Launch order (= row order): smoke, TD3 cut-ins seed-major, then the extensions seed-major in two groups."""
    plan = [("smoke", "lqbc", B7_X5, "0")]
    for s in B7_SEEDS:
        plan += [("td3", "noteach", n, s) for n in B72_TD3]
    for s in B7_SEEDS:
        plan += [("ext", a, n, s) for n in B72_TD3 for a in B7_ARMS]
    for s in B7_SEEDS:
        plan += [("ext", "noteach", n, s) for n in B72_TD3] + [("ext", a, "25", s) for a in B7_ARMS + ["noteach"]]
    plan += [("td3", "noteach", B72_TD3_50, s) for s in B7_SEEDS]
    return plan


def _b72_job(item) -> str:
    kind, a, n, s = item
    if kind == "smoke":
        return "!smoke"
    if kind == "td3":
        return f"!td3x5:25:{s}" if n == B7_X5 else f"!td3:{n}:{s}"
    return f"ext:d{n}:{a}:{s}"


def b72_launch() -> list:
    """Launch order (08:50 reorder): cut-ins first, seed-major (smoke; seed 0: N = 20, exp5, N = 50; seed 1; seed 2),
    then the extensions in plan order."""
    plan = b72_plan()
    cut = [plan[0]] + [("td3", "noteach", n, s) for s in B7_SEEDS for n in B72_TD3 + [B72_TD3_50]]
    return cut + [it for it in plan if it[0] == "ext"]


def b72_jobs() -> str:
    """The job list for `run_exp_b7.sh jobs` (launch order)."""
    return " ".join(_b72_job(it) for it in b72_launch())


def b72_data() -> dict:
    out = {"_plan": b72_plan()}
    for kind, a, n, s in out["_plan"]:
        if kind == "smoke":
            r = read_run(B72_SMOKE, B72_SMOKE_STEPS)
            r["budget"] = B72_SMOKE_STEPS
        elif kind == "td3":
            r = read_run(B7 / f"d{n}" / f"{a}-s{s}", BUDGET)
            r["budget"] = BUDGET
        else:
            r = read_run(B72_ROOT / f"d{n}" / f"{a}-s{s}", B72_STEPS)
            r["budget"] = B72_STEPS
        out[f"{kind}:{a}:{n}:{s}"] = r
    return out


def b72_schedule(d: dict) -> None:
    """ETAs: 3 slots on GPU 1 (only B7-2 now); one chain starts jobs in plan order, >= 45 s apart; an extension of a
    TD3 run waits for that run to finish."""
    t0 = now()
    keys = [f"{k}:{a}:{n}:{s}" for k, a, n, s in d["_plan"]]
    slots = sorted(d[k]["eta"] for k in keys if d[k]["status"] == "running" and d[k]["eta"])[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))
    prev = t0 - dt.timedelta(minutes=1)
    for kind, a, n, s in b72_launch():
        key = f"{kind}:{a}:{n}:{s}"
        r = d[key]
        if r["status"] != "queued":
            continue
        if kind == "smoke":
            dur = 3
        else:
            base = B72_X5_MIN if n == B7_X5 else B7_MIN[a]
            dur = base if kind == "td3" else base * (B72_STEPS - B72_FROM) / 1e6
        src = d.get(f"td3:{a}:{n}:{s}") if kind == "ext" and a == "noteach" and n in B72_TD3 else None
        nb = src["eta"] if src is not None and src["status"] != "done" and src["eta"] else t0
        slots.sort()
        start = max(slots[0], prev + dt.timedelta(seconds=45), nb)
        r["eta"] = start + dt.timedelta(minutes=dur)
        slots[0] = r["eta"]
        prev = start


def _b72_rows(d: dict, mark: str) -> list:
    rows = []
    for i, (kind, a, n, s) in enumerate(d["_plan"]):
        no = B72_FIRST + i
        r = d[f"{kind}:{a}:{n}:{s}"]
        step = min(r["step"], r["budget"])
        sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
        avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
        nm = "25 demo exp5" if n == B7_X5 else f"{n} demo"
        if kind == "smoke":
            name, st_, note = "B7-2 smoke", cutin_status(r, mark), "插隊；1M 的 ckpt 續跑到 935K（測續跑）"
        elif kind == "td3":
            name, st_, note = f"B7-2 {nm}", cutin_status(r, mark), "插隊；demo 在 replay、不用老師"
        else:
            name, st_, note = f"B7-2 {nm} 2M", ICON[r["status"]], "908.8K 續跑到 2M；replay 2M"
        prog = f"{fmt_k(step)}/{fmt_k(r['budget'])}" if r["budget"] < B72_STEPS else f"{step / 1e6:.2f}M/2M"
        rows.append((no, r, f"| {no} | {name} | {B7_LABEL[a]} | {s} | {st_} | {prog} | {100 * step / r['budget']:.0f}% | "
                            f"{sps} | {avg} | — | {F2(r['stu'])} | {_eta(r)} | {note} |"))
    return rows


def b72_cutin_rows(d: dict) -> list:
    return [row for (no, r, row), it in zip(_b72_rows(d, "🔴"), d["_plan"]) if it[0] != "ext" and r["status"] != "done"]


def b72_lines(d: dict) -> list:
    n_done = sum(d[f"{k}:{a}:{n}:{s}"]["status"] == "done" for k, a, n, s in d["_plan"])
    lines = [f"## EXP_B7-2：純 TD3 補跑（設定 2、5）＋延長到 2M（設定 2、3、5）（{n_done} / {len(d['_plan'])} 完成）", ""] + HEAD13
    lines += [row for _, _, row in _b72_rows(d, "⚠️")]
    return lines + ["",
                    "- 插隊（199–205、242–244）：199 續跑 smoke（2 分鐘）；純 TD3（demo 在 replay、無老師），設定 2（20 demo）、設定 5（25 demo、exp5 參數）和設定 4（50 demo，242–244），seed 0、1、2，各 1M；08:50 起插隊按 seed 排（seed 0 → 1 → 2）。",
                    "- 一般排程（206–241，seed-major）：先把設定 2、5 的 IBRL、E1、LQBC 延長到 2M（206–223），再延長設定 2、5 的純 TD3 和設定 3（25 demo）的四組（224–241）。",
                    "- 延長的做法：把 1M 的 run 複製到 `runs/tmp2/EXP_B7/2m/`，從最後的 checkpoint（908.8K，1M 前最後一個 episode 結束點）續跑到 2M；"
                    "replay 和 label buffer 放大到 2M 列，demo 不會被擠掉。原本的 1M run 和 W&B run 不動；新的 W&B group `EXP_B7_2M`。",
                    "- 圖：每條線是 3 個 seed 的平均；還沒延長的 seed 用它的 1M 資料（所以 1M 之後的 n 可能比較少）。", "",
                    "![running B7-2](running_fig_b7_2m.png)", ""]


def b72_plot(d: dict) -> None:
    """Columns: N = 20, N = 25, N = 25 exp5 learner; x to 2M. A seed's curve is its 2M copy when that exists, else
    its 1M run. Top: student-alone success; bottom: teacher-executed fraction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(B72_DIRS), figsize=(6.4 * len(B72_DIRS), 8.4), squeeze=False)
    exts = {(a, n, s): d[f"ext:{a}:{n}:{s}"] for k, a, n, s in d["_plan"] if k == "ext"}
    for j, n in enumerate(B72_DIRS):
        for a in B7_ARMS + ["noteach"]:
            group = []
            for s in B7_SEEDS:
                e = exts.get((a, n, s))
                if e is None:
                    continue
                r = e if e["rows"] else read_run(B7 / f"d{n}" / f"{a}-s{s}", BUDGET)
                if r["rows"]:
                    group.append(r)
            if not group:
                continue
            steps = sorted({x["train_env_steps"] for r in group for x in r["rows"]})
            k = sum(r["status"] == "running" for r in group)
            for i, key in enumerate(("eval_student/success", "exec/teacher_frac")):
                Y = np.full((len(group), len(steps)), np.nan)
                for gi, r in enumerate(group):
                    for x in r["rows"]:
                        if x.get(key) is not None:
                            Y[gi, steps.index(x["train_env_steps"])] = x[key]
                cnt = np.sum(~np.isnan(Y), 0)
                ok = cnt > 0
                if not ok.any():
                    continue
                st = np.array(steps, dtype=float)[ok] / 1e6
                with np.errstate(all="ignore"):
                    mu = np.nanmean(Y[:, ok], 0)
                    sd_ = np.nanstd(Y[:, ok], 0, ddof=1)
                ax = axes[i][j]
                ax.plot(st, mu, color=B7_COLOR[a], lw=2, label=f"{B7_EN[a]} (n={len(group)}" + (f", {k} running)" if k else ")"))
                band = cnt[ok] >= 2
                ax.fill_between(st, np.where(band, mu - sd_, np.nan), np.where(band, mu + sd_, np.nan),
                                color=B7_COLOR[a], alpha=0.15, lw=0)
        ev = B7 / "teacher" / f"d{n.split('_')[0]}" / "bc_eval.json"
        tp = B7 / "teacher" / f"d{n.split('_')[0]}" / "ckpt_eval.json"
        if tp.exists() and json.loads(tp.read_text()).get("chosen_confirm") is not None:
            tv = json.loads(tp.read_text())["chosen_confirm"]
            axes[0][j].axhline(tv, color="#666666", ls=":", lw=1, label=f"MLP BC teacher alone {tv:.3f}")
        nm = f"25 demos, exp5 learner ({B7_X5_LABEL})" if n == B7_X5 else f"{n} demos (teacher + replay)"
        axes[0][j].set_title(f"{nm}: student alone success", fontsize=9)
        axes[1][j].set_title(f"{nm}: teacher-executed fraction", fontsize=9)
        axes[0][j].set_ylim(-0.02, 1.02)
        axes[1][j].set_ylim(-0.02, 0.62)
        for i in (0, 1):
            ax = axes[i][j]
            ax.axvline(1.0, color="#999999", lw=0.8, ls="--")
            ax.set_xlabel("Train env steps (M)")
            ax.set_xlim(0, 2.0)
            ax.grid(alpha=0.25, lw=0.5)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8, loc="best", frameon=False)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    n_ext = sum(r["status"] == "done" for r in exts.values())
    fig.suptitle(f"EXP_B7-2 StackCube, extended to 2M | Mean ± sample SD | {n_ext} of {len(exts)} 2M runs complete", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG_B72, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- EXP_B8
# user 2026-12-16 14:15 (after the meeting): EXP_B7 settings 1-4 with SAC instead of TD3, n-step 1, gamma 0.99,
# UTD 0.5, 2M steps; arms IBRL soft, E1, LQBC, plain SAC; B7 teachers and demos reused; seeds 0-2. B7 paused.
B8 = ROOT / "runs" / "tmp2" / "EXP_B8"
OUT_FIG_B8 = ROOT / "results" / "running_fig_b8.png"
B8_FIRST = 245                                   # EXP_B7-2 uses rows 199-244
B8_ARMS = ["ibrl_soft", "e1", "lqbc", "noteach"]
B8_NS = ["20", "25", "50", "10"]                 # launch order within a seed
B8_PLOT_NS = ["10", "20", "25", "50"]
B8_STEPS = 2_000_000
B8_SMOKE = 30_000
B8_LABEL = {**B7_LABEL, "noteach": "J 純 SAC"}
B8_EN = {"ibrl_soft": "IBRL soft (SAC)", "e1": "E1 (ours, SAC)", "lqbc": "Live Q-filter BC (SAC)",
         "noteach": "SAC + demos, no teacher"}
B8_MIN_PRIOR = {a: 2 * 1.15 * m for a, m in B7_MIN.items()}   # TD3 1M minutes x 2M x SAC overhead (until measured)


def b8_plan() -> list:
    plan = [("smoke", a, "25", "0") for a in B8_ARMS] + [("resume", "lqbc", "25", "0")]
    for s in B7_SEEDS:
        plan += [("run", a, n, s) for n in B8_NS for a in B8_ARMS]
    return plan


def b8_data() -> dict:
    out = {"_plan": b8_plan()}
    for kind, a, n, s in out["_plan"]:
        if kind == "run":
            r = read_run(B8 / f"d{n}" / f"{a}-s{s}", B8_STEPS)
            r["budget"] = B8_STEPS
        else:
            d = B8 / "smoke" / f"d{n}" / f"{a}-s{s}"
            budget = 45_000 if kind == "resume" else B8_SMOKE
            r = read_run(d, budget)
            r["budget"] = budget
            st = (B8 / "status").read_text() if (B8 / "status").exists() else ""
            if kind == "resume":
                run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
                if not run.get("resumes"):
                    r = {**r, "status": "queued", "step": 0, "eta": None, "rows": []}
                elif run.get("status") == "completed" and run.get("train_env_steps", 0) < 45_000:
                    r["status"] = "running"
            elif r["status"] == "done" and "SMOKE FAILED" in st:
                r["status"] = "failed"
            if (B8 / "smoke" / "PASSED").exists() and r["status"] != "failed":
                r["status"] = "done"
        out[f"{kind}:{a}:{n}:{s}"] = r
    return out


def b8_minutes(d: dict, a: str) -> float:
    """Wall minutes of one 2M run of arm a at 3 in parallel: measured from finished formal runs, else from the
    running ones' average SPS, else the TD3-based prior."""
    done = [k for k in d if k.startswith(f"run:{a}:") and d[k]["status"] == "done"]
    mins = []
    for k in done:
        run = json.loads((d[k]["dir"] / "run.json").read_text())
        if run.get("elapsed_seconds"):
            mins.append(run["elapsed_seconds"] / 60)
    if mins:
        return float(np.mean(mins))
    sps = [d[k]["avg_sps"] for k in d if k.startswith(f"run:{a}:") and d[k]["status"] == "running"
           and d[k]["avg_sps"] and d[k]["step"] >= 200_000]
    return B8_STEPS / float(np.mean(sps)) / 60 if sps else B8_MIN_PRIOR[a]


def b8_schedule(d: dict) -> None:
    t0 = now()
    keys = [f"{k}:{a}:{n}:{s}" for k, a, n, s in d["_plan"]]
    busy_etas = [d[k]["eta"] for k in keys if d[k]["status"] == "running" and d[k]["eta"]]
    slots = sorted(busy_etas + [x for x in _b7_running_etas() if x])[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))
    prev = t0 - dt.timedelta(minutes=1)
    smoke_end = t0
    for key, (kind, a, n, s) in zip(keys, d["_plan"]):
        r = d[key]
        if r["status"] != "queued":
            if kind != "run" and r["eta"]:
                smoke_end = max(smoke_end, r["eta"])
            continue
        dur = 4 if kind == "smoke" else 3 if kind == "resume" else b8_minutes(d, a)
        slots.sort()
        nb = smoke_end if kind != "smoke" else t0
        start = max(slots[0], prev + dt.timedelta(seconds=45), nb)
        r["eta"] = start + dt.timedelta(minutes=dur)
        slots[0] = r["eta"]
        prev = start
        if kind != "run":
            smoke_end = max(smoke_end, r["eta"])


def _b7_running_etas() -> list:
    """ETAs of EXP_B7 / B7-2 runs still running after the pause (they take GPU-1 slots)."""
    out = []
    for d in list(B7.glob("d*/*-s[0-9]")) + list((B7 / "2m").glob("d*/*-s[0-9]")):
        budget = B72_STEPS if "/2m/" in str(d) else BUDGET
        r = read_run(d, budget)
        if r["status"] == "running" and alive(str(d)):
            out.append(r["eta"])
    return out


def _b8_rows(d: dict, mark: str) -> list:
    rows = []
    for i, (kind, a, n, s) in enumerate(d["_plan"]):
        no = B8_FIRST + i
        r = d[f"{kind}:{a}:{n}:{s}"]
        step = min(r["step"], r["budget"])
        sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
        avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
        if kind == "run":
            name, st_, note, prog = f"B8 {n} demo", ICON[r["status"]], "SAC n1；老師＋replay", f"{step / 1e6:.2f}M/2M"
        else:
            name, st_ = ("B8 smoke" if kind == "smoke" else "B8 續跑測試"), cutin_status(r, mark)
            note = "插隊；30K 步" if kind == "smoke" else "插隊；25.6K→45K"
            prog = f"{fmt_k(step)}/{fmt_k(r['budget'])}"
        rows.append((no, r, f"| {no} | {name} | {B8_LABEL[a]} | {s} | {st_} | {prog} | {100 * step / r['budget']:.0f}% | "
                            f"{sps} | {avg} | — | {F2(r['stu'])} | {_eta(r)} | {note} |"))
    return rows


def b8_cutin_rows(d: dict) -> list:
    return [row for (no, r, row), it in zip(_b8_rows(d, "🔴"), d["_plan"]) if it[0] != "run" and r["status"] != "done"]


def b8_lines(d: dict) -> list:
    runs = [d[f"{k}:{a}:{n}:{s}"] for k, a, n, s in d["_plan"] if k == "run"]
    n_done = sum(r["status"] == "done" for r in runs)
    lines = [f"## EXP_B8：B7 的設定 1–4 改用 SAC（n-step 1）（StackCube；{n_done} / {len(runs)} 完成）", ""] + HEAD13
    lines += [row for _, _, row in _b8_rows(d, "⚠️")]
    return lines + ["",
                    "- 改動（使用者 2026-12-16 14:15，和教授討論後）：TD3 → SAC；n-step 3 → 1；γ 0.99、UTD 0.5 不變；每個 run 2M 步；replay 2M（demo 不會被擠掉）；LQBC 的 label buffer 1M（B7 預設；2M 會讓第三個 run 記憶體不夠，252 列 14:46 OOM 後重排）。",
                    "- 其他和 EXP_B7 設定 1–4 一樣：N = 10、20、25、50 條 demo，用 B7 同一個 MLP BC 老師（成功率 0.002、0.004、0.004、0.059），同一批 demo 也放進 replay；lr 1e-4、寬 256、batch 256、256 envs。",
                    "- 組別：A IBRL soft、F E1（ours）、G LQBC（ours）、J 純 SAC（demo 在 replay、無老師）；學習器都是 SAC。",
                    "- 245–249 插隊：smoke（4 組 × 30K 步）＋續跑測試；過了才自動開始正式 run。250–297 一般排程，seed-major（seed 0 → 1 → 2；每個 seed：N = 20、25、50、10）。",
                    "- SAC：tanh-Gaussian actor、α 自動調（起始 1、目標熵 −動作維度）；評估用 tanh(μ)（學生、無噪音）。計畫：`roadmap/EXP_B8_sac.md`；狀態檔：`runs/tmp2/EXP_B8/status`；W&B group `EXP_B8`。",
                    "", "![running B8](running_fig_b8.png)", ""]


def b8_plot(d: dict) -> None:
    """One column per N: top student-alone success, bottom teacher-executed fraction; x to 2M."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(B8_PLOT_NS), figsize=(5.6 * len(B8_PLOT_NS), 8.4), squeeze=False)
    n_done = n_all = 0
    for j, n in enumerate(B8_PLOT_NS):
        for a in B8_ARMS:
            group = [d[f"run:{a}:{n}:{s}"] for s in B7_SEEDS]
            n_all += len(group)
            n_done += sum(r["status"] == "done" for r in group)
            have = [r for r in group if r["rows"]]
            if not have:
                continue
            steps = sorted({x["train_env_steps"] for r in have for x in r["rows"]})
            k = sum(r["status"] == "running" for r in have)
            for i, key in enumerate(("eval_student/success", "exec/teacher_frac")):
                Y = np.full((len(have), len(steps)), np.nan)
                for gi, r in enumerate(have):
                    for x in r["rows"]:
                        if x.get(key) is not None:
                            Y[gi, steps.index(x["train_env_steps"])] = x[key]
                cnt = np.sum(~np.isnan(Y), 0)
                ok = cnt > 0
                if not ok.any():
                    continue
                st = np.array(steps, dtype=float)[ok] / 1e6
                with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore")
                    mu = np.nanmean(Y[:, ok], 0)
                    sd_ = np.nanstd(Y[:, ok], 0, ddof=1)
                ax = axes[i][j]
                ax.plot(st, mu, color=B7_COLOR[a], lw=2, label=f"{B8_EN[a]} (n={len(have)}" + (f", {k} running)" if k else ")"))
                band = cnt[ok] >= 2
                ax.fill_between(st, np.where(band, mu - sd_, np.nan), np.where(band, mu + sd_, np.nan),
                                color=B7_COLOR[a], alpha=0.15, lw=0)
        tp = B7 / "teacher" / f"d{n}" / "ckpt_eval.json"
        if tp.exists():
            tv = json.loads(tp.read_text()).get("chosen_confirm")
            if tv is not None:
                axes[0][j].axhline(tv, color="#666666", ls=":", lw=1, label=f"MLP BC teacher alone {tv:.3f}")
        axes[0][j].set_title(f"{n} demos (teacher + replay), SAC: student alone success", fontsize=9)
        axes[1][j].set_title(f"{n} demos (teacher + replay), SAC: teacher-executed fraction", fontsize=9)
        axes[0][j].set_ylim(-0.02, 1.02)
        axes[1][j].set_ylim(-0.02, 0.62)
        for i in (0, 1):
            ax = axes[i][j]
            ax.set_xlabel("Train env steps (M)")
            ax.set_xlim(0, 2.0)
            ax.grid(alpha=0.25, lw=0.5)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8, loc="best", frameon=False)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    fig.suptitle(f"EXP_B8 StackCube, few demos, SAC (n-step 1, γ 0.99, UTD 0.5) | Mean ± sample SD | "
                 f"{n_done} of {n_all} runs complete", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG_B8, dpi=110)
    plt.close(fig)


def b7_plot(b7: dict) -> None:
    """One column per N (10, 25, 50). Top: student-alone success; bottom: fraction of steps the teacher executes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = B7_PLOT_NS
    fig, axes = plt.subplots(2, len(ns), figsize=(5.6 * len(ns), 8.4), squeeze=False)
    n_done = n_all = 0
    for j, n in enumerate(ns):
        for a in B7_ARMS + ["noteach"]:
            group = [b7[k] for k in b7 if k.startswith(f"r:{a}:{n}:")]
            if not group:
                continue
            n_all += len(group)
            n_done += sum(r["status"] == "done" for r in group)
            have = [r for r in group if r["rows"]]
            if not have:
                continue
            L = min(len(r["rows"]) for r in have)
            st = np.array([x["train_env_steps"] for x in have[0]["rows"][:L]], dtype=float)
            k = sum(r["status"] == "running" for r in have)
            for i, key in enumerate(("eval_student/success", "exec/teacher_frac")):
                Y = np.array([[np.nan if x.get(key) is None else x[key] for x in r["rows"][:L]] for r in have], dtype=float)
                if np.all(np.isnan(Y)):
                    continue
                mu = np.nanmean(Y, 0)
                axes[i][j].plot(st / 1e6, mu, color=B7_COLOR[a], lw=2,
                                label=f"{B7_EN[a]} (n={len(have)}" + (f", {k} running)" if k else ")"))
                if len(have) >= 2:
                    sd_ = np.nanstd(Y, 0, ddof=1)
                    axes[i][j].fill_between(st / 1e6, mu - sd_, mu + sd_, color=B7_COLOR[a], alpha=0.15, lw=0)
        t = b7[f"t:{n.split('_')[0]}"]
        if t["dep"] is not None:
            axes[0][j].axhline(t["dep"], color="#666666", ls=":", lw=1, label=f"MLP BC teacher alone {t['dep']:.3f}")
        nm = f"25 demos, exp5 learner ({B7_X5_LABEL})" if n == B7_X5 else f"{n} demos (teacher + replay)"
        axes[0][j].set_title(f"{nm}: student alone success", fontsize=9)
        axes[1][j].set_title(f"{nm}: teacher-executed fraction", fontsize=9)
        axes[0][j].set_ylim(-0.02, 1.02)
        axes[1][j].set_ylim(-0.02, 0.62)
        for i in (0, 1):
            ax = axes[i][j]
            ax.set_xlabel("Train env steps (M)")
            ax.set_xlim(0, 1.0)
            ax.grid(alpha=0.25, lw=0.5)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8, loc="best", frameon=False)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    fig.suptitle(f"EXP_B7 StackCube, few demos | Mean ± sample SD | {n_done} of {n_all} runs complete", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG_B7, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- EXP_M1 / M1-b / M2 (D4RL)
M1 = ROOT / "runs" / "tmp2" / "EXP_M1"
M2 = ROOT / "runs" / "tmp2" / "EXP_M2"
OUT_FIG_M1 = ROOT / "results" / "running_fig_m1.png"
OUT_FIG_M2 = ROOT / "results" / "running_fig_m2.png"
M1_FIRST = 298                                   # EXP_B8 uses rows 245-297; M1 298-336, M1-b 337-343, M2 344-371
M1_ARMS = ["sac", "lqbc", "soft_lqbc", "e1", "jsrl", "tgrl"]
M1_SETS = [("antmaze-umaze", "n100"), ("antmaze-umaze", "n300")]   # = EXP_M1_SETTINGS of the chain (maze, teacher)
M1_STEPS = {"antmaze-umaze": 2_000_000, "antmaze-medium": 3_000_000, "pen": 1_000_000, "door": 1_000_000}
M1_SEEDS = ["0", "1", "2"]
M1_SMOKE = 30_000
M1_SPS_PRIOR = 520.0
M2_ARMS = ["sac", "const_bc", "lqbc", "soft_lqbc", "e1", "jsrl", "tgrl"]
M2_SETS = [("pen", "n5")]                        # = EXP_M2_SETTINGS of the chain
M1_LABEL = {"sac": "SAC", "lqbc": "LQBC", "soft_lqbc": "soft LQBC", "e1": "E1", "jsrl": "JSRL", "tgrl": "TGRL",
            "const_bc": "SAC+定權 BC"}
M1_EN = {"sac": "SAC (no teacher)", "lqbc": "LQBC (ours)", "soft_lqbc": "soft LQBC (ours)", "e1": "E1 (ours)",
         "jsrl": "JSRL", "tgrl": "TGRL", "const_bc": "SAC + const BC w0.33 (no Q-filter)"}
M1_COLOR = {"sac": "#7f7f7f", "lqbc": "#2ca02c", "soft_lqbc": "#17becf", "e1": "#d62728", "jsrl": "#9467bd",
            "tgrl": "#ff7f0e", "const_bc": "#8c564b"}
M1_SHORT = {"antmaze-umaze": "U", "antmaze-medium": "M", "pen": "Pen", "door": "Door"}
MX = {
    "M1": dict(root=M1, fig=OUT_FIG_M1, sets=M1_SETS, arms=M1_ARMS + ["const_bc"], tdir="maze",
               title="EXP_M1 D4RL AntMaze-UMaze (+ M1-b const BC), SAC learner"),
    "M2": dict(root=M2, fig=OUT_FIG_M2, sets=M2_SETS, arms=M2_ARMS, tdir="adroit",
               title="EXP_M2 D4RL Adroit Pen (sparse), SAC learner"),
}


def m1_sac_set(m: str, sets=M1_SETS) -> str:
    """Plain SAC ignores the teacher: one run per seed and task, under the first setting of that task (shared)."""
    return next(t for mm, t in sets if mm == m)


def m1_plan(x: str = "M1") -> list:
    """(kind, arm, setting, seed); kind = smoke folder name or "run". Row order = plan order (never reorder)."""
    if x == "M2":
        m0, t0 = M2_SETS[0]
        plan = [("smoke", a, f"{m0}-{t0}", "0") for a in M2_ARMS]
        for s in M1_SEEDS:
            plan += [("run", a, f"{m}-{t}", s) for m, t in M2_SETS for a in M2_ARMS
                     if a != "sac" or t == m1_sac_set(m, M2_SETS)]
        return plan
    m0, t0 = M1_SETS[0]
    plan = [("smoke", a, f"{m0}-{t0}", "0") for a in M1_ARMS]
    for s in M1_SEEDS:
        plan += [("run", a, f"{m}-{t}", s) for m, t in M1_SETS for a in M1_ARMS if a != "sac" or t == m1_sac_set(m)]
    plan += [("smoke_constbc", "const_bc", f"{m0}-{t0}", "0")]                      # EXP_M1-b (2026-12-19)
    plan += [("run", "const_bc", f"{m}-{t}", s) for s in M1_SEEDS for m, t in M1_SETS]
    return plan


def m1_read(d: Path, budget: int) -> dict:
    r = read_run(d, budget, wall_sps=M1_SPS_PRIOR)
    r["budget"] = budget
    ev = [x for x in r["rows"] if "eval/success_rate" in x]
    r["evals"] = ev
    r["stu"] = ev[-1]["eval/success_rate"] if ev else None
    return r


def m1_data(x: str = "M1") -> dict:
    root = MX[x]["root"]
    out = {"_plan": m1_plan(x), "_x": x}
    st = (root / "status").read_text() if (root / "status").exists() else ""
    for kind, a, m, s in out["_plan"]:
        if kind == "run":
            r = m1_read(root / m / f"{a}-s{s}", M1_STEPS[m.rsplit("-", 1)[0]])
        else:
            r = m1_read(root / kind / f"{a}-s{s}", M1_SMOKE)
            if r["status"] == "done" and "SMOKE FAILED" in st:
                r["status"] = "failed"
        out[f"{kind}:{a}:{m}:{s}"] = r
    return out


def m1_schedule(*ds: dict) -> None:
    """One shared 3-slot pool: queued runs of the given experiments start in this order (M1-b first, then M2)."""
    t0 = now()
    items = [(d, f"{k}:{a}:{m}:{s}", (k, a, m, s)) for d in ds for k, a, m, s in d["_plan"]]
    sps = [d[k]["avg_sps"] for d, k, _ in items if k.startswith("run:") and d[k]["avg_sps"] and d[k]["step"] >= 200_000]
    rate = float(np.mean(sps)) if sps else M1_SPS_PRIOR
    slots = sorted(d[k]["eta"] for d, k, _ in items if d[k]["status"] == "running" and d[k]["eta"])[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))
    prev = t0 - dt.timedelta(minutes=1)
    smoke_end = {}
    for d, key, (kind, a, m, s) in items:
        r = d[key]
        x = d["_x"]
        if r["status"] != "queued":
            if kind != "run" and r["eta"]:
                smoke_end[x] = max(smoke_end.get(x, t0), r["eta"])
            continue
        dur = 3 if kind != "run" else M1_STEPS[m.rsplit("-", 1)[0]] / rate / 60
        slots.sort()
        start = max(slots[0], prev + dt.timedelta(seconds=45), smoke_end.get(x, t0) if kind == "run" else t0)
        r["eta"] = start + dt.timedelta(minutes=dur)
        slots[0] = r["eta"]
        prev = start
        if kind != "run":
            smoke_end[x] = max(smoke_end.get(x, t0), r["eta"])


def m1_teacher(m: str, t: str, x: str = "M1"):
    p = ROOT / "teachers" / MX[x]["tdir"] / f"{m}_{t}.json"
    return json.loads(p.read_text()) if p.exists() else None


def m1_rows(d: dict, first: int) -> list:
    x = d["_x"]
    out = []
    for i, (kind, a, m, s) in enumerate(d["_plan"]):
        no = first + i
        r = d[f"{kind}:{a}:{m}:{s}"]
        step = min(r["step"], r["budget"])
        sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
        avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
        mz, tg = m.rsplit("-", 1)
        tag = f"{x}-b" if a == "const_bc" and x == "M1" else x
        name = f"{tag} smoke" if kind != "run" else f"{tag} {M1_SHORT[mz]} {tg}"
        prog = f"{fmt_k(step)}/{fmt_k(r['budget'])}" if kind != "run" else f"{step / 1e6:.2f}M/{r['budget'] / 1e6:.0f}M"
        if kind != "run":
            note = f"30K 步，{M1_SHORT[mz]} {tg}"
        elif a == "sac":
            note = "無老師" + ("；兩組共用" if x == "M1" else "")
        elif a == "const_bc":
            note = "無 Q-filter；w 0.33"
        else:
            note = "0 demo；BC 老師"
        out.append(f"| {no} | {name} | {M1_LABEL[a]} | {s} | {ICON[r['status']]} | {prog} | "
                   f"{100 * step / r['budget']:.0f}% | {sps} | {avg} | — | {F2(r['stu'])} | {_eta(r)} | {note} |")
    return out


def _m_count(d: dict, pred=lambda a: True) -> tuple:
    runs = [d[f"{k}:{a}:{m}:{s}"] for k, a, m, s in d["_plan"] if k == "run" and pred(a)]
    return sum(r["status"] == "done" for r in runs), len(runs)


def m1_lines(d: dict) -> list:
    n_done, n_all = _m_count(d)
    b_done, b_all = _m_count(d, lambda a: a == "const_bc")
    lines = [f"## EXP_M1：AntMaze（D4RL）上的 exp_001 比較 + M1-b 定權 BC（{n_done} / {n_all} 完成；M1-b {b_done} / {b_all}）", ""]
    lines += HEAD13 + m1_rows(d, M1_FIRST)
    tl = []
    for m, tg in M1_SETS:
        t = m1_teacher(m, tg)
        tl.append(f"{m} {tg} " + ("（未選）" if t is None else f"= {t['episodes']} 條 D4RL 軌跡、{t['step'] // 1000}K 步，成功率 {t['confirm_end']:.2f}（256 局）"))
    b0 = M1_FIRST + 6 + 33
    return lines + ["",
                    "- 任務：D4RL AntMaze-UMaze（gymnasium-robotics、MuJoCo、CPU 32 envs，horizon 700），sparse；主要指標 success_at_end（最後一步在終點）；每個 run 2M 步。",
                    "- 學生 0 demo；MLP BC 老師（少量 D4RL 軌跡）：" + "；".join(tl) + "。純 SAC 不用老師，每個 seed 只跑一次，兩組共用。",
                    "- 方法：SAC、LQBC、soft LQBC（T 0.3）、E1（ours）、JSRL、TGRL；SAC 設定同 exp6/exp_001，但 UTD 0.5、評估 64 局。",
                    f"- {M1_FIRST}–{M1_FIRST + len(M1_ARMS) - 1} smoke（6 組 × 30K 步）；過了才開始正式 run，seed-major（seed → 老師 → 方法）。PointMaze 太簡單（純 SAC 100K 步就 100%）；AntMaze-Medium 的 BC 老師 140K 步仍 0%，都沒有列入。",
                    f"- **M1-b（{b0}–{b0 + 6}，2026-12-19 加）**：SAC + 定權 BC（每個 state 權重都是 0.33＝soft LQBC 在 M1 的平均 BC 權重，沒有 Q-filter），兩個老師 × 3 seeds；問 soft LQBC 強是因為 Q-filter 還是只是 BC 正則化。",
                    "- 計畫：`roadmap/EXP_M1_maze.md`；狀態檔：`runs/tmp2/EXP_M1/status`；W&B group `EXP_M1-<maze>`。",
                    "", "![running M1](running_fig_m1.png)", ""]


def m2_lines(d: dict, first: int) -> list:
    n_done, n_all = _m_count(d)
    t = m1_teacher(*M2_SETS[0], x="M2")
    tt = "（未選）" if t is None else f"{t['episodes']} 條人類 demo、{t['step'] // 1000}K 步，成功率 {t['confirm_end']:.2f}（256 局；什麼都不做 = {t.get('zero_action_end', 0):.2f}）"
    return [f"## EXP_M2：Adroit Pen（D4RL，sparse）上的同一組比較（{n_done} / {n_all} 完成）", ""] + HEAD13 + m1_rows(d, first) + [
        "",
        "- 任務：D4RL Adroit Pen（`AdroitHandPenSparse-v1`，24 維手，把筆轉到隨機目標方向；horizon 200，CPU 32 envs）；主要指標 success_at_end；每個 run 1M 步。",
        f"- 學生 0 demo；MLP BC 老師 pen n5 = {tt}。",
        "- 方法：SAC、SAC+定權 BC（w 0.33）、LQBC、soft LQBC（T 0.3）、E1、JSRL、TGRL；設定同 EXP_M1（UTD 0.5、評估 64 局），先不調參。",
        f"- {first}–{first + len(M2_ARMS) - 1} smoke（7 組 × 30K 步）；等 M1-b 六個 run 都開始後才排，和 M1 共用 GPU 1 的 3 個位置；正式 run seed-major。",
        "- 計畫：`roadmap/EXP_M2_adroit.md`；狀態檔：`runs/tmp2/EXP_M2/status`；W&B group `EXP_M2-pen-n5`。",
        "", "![running M2](running_fig_m2.png)", ""]


def m1_plot(d: dict) -> None:
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = MX[d["_x"]]
    sets = c["sets"]
    fig, axes = plt.subplots(1, len(sets), figsize=(6.4 * len(sets) if len(sets) > 1 else 7.6, 4.6), squeeze=False)
    n_done = n_all = 0
    for j, (mz, tg) in enumerate(sets):
        ax = axes[0][j]
        m = f"{mz}-{tg}"
        for a in c["arms"]:
            src = f"{mz}-{m1_sac_set(mz, sets)}" if a == "sac" else m
            group = [d.get(f"run:{a}:{src}:{s}") for s in M1_SEEDS]
            if any(g is None for g in group):
                continue
            if src == m:
                n_all += len(group)
                n_done += sum(r["status"] == "done" for r in group)
            have = [r for r in group if r["evals"]]
            if not have:
                continue
            steps = sorted({x["train_env_steps"] for r in have for x in r["evals"]})
            Y = np.full((len(have), len(steps)), np.nan)
            for gi, r in enumerate(have):
                for x in r["evals"]:
                    Y[gi, steps.index(x["train_env_steps"])] = x["eval/success_rate"]
            cnt = np.sum(~np.isnan(Y), 0)
            st = np.array(steps, dtype=float) / 1e6
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mu = np.nanmean(Y, 0)
                sd_ = np.nanstd(Y, 0, ddof=1)
            k = sum(r["status"] == "running" for r in have)
            ax.plot(st, mu, color=M1_COLOR[a], lw=2, label=f"{M1_EN[a]} (n={len(have)}" + (f", {k} running)" if k else ")"))
            band = cnt >= 2
            ax.fill_between(st, np.where(band, mu - sd_, np.nan), np.where(band, mu + sd_, np.nan),
                            color=M1_COLOR[a], alpha=0.15, lw=0)
        t = m1_teacher(mz, tg, d["_x"])
        if t is not None:
            ax.axhline(t["confirm_end"], color="#666666", ls=":", lw=1, label=f"BC teacher alone {t['confirm_end']:.2f}")
        ax.set_title(f"{mz}, BC teacher {tg}: success at end (zero demos)", fontsize=10)
        ax.set_xlabel("Train env steps (M)")
        ax.set_xlim(0, M1_STEPS[mz] / 1e6)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25, lw=0.5)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc="best", frameon=False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle(f"{c['title']} | Mean ± sample SD | {n_done} of {n_all} runs complete", fontsize=12)
    fig.tight_layout()
    fig.savefig(c["fig"], dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- EXP_J1 (StackCube)
J1 = ROOT / "runs" / "tmp2" / "EXP_J1"
OUT_FIG_J1 = ROOT / "results" / "running_fig_j1.png"
J1_FIRST = 372                                   # EXP_M2 ends at row 371
J1_ARMS = ["roll_soft", "qhand"]
J1_TAGS = ["n50", "n75"]
J1_SEEDS = ["1", "2"]
J1_REFS = [("jsrl", "n75"), ("soft_lqbc", "n50")]
J1_STEPS, J1_SMOKE, J1_SPS_PRIOR = 3_000_000, 60_000, 2400.0
J1_LABEL = {"roll_soft": "A 前綴+soft", "qhand": "B′ Q交棒", "jsrl": "JSRL", "soft_lqbc": "soft LQBC"}


def j1_plan() -> list:
    plan = [("smoke", a, "n50", "1") for a in J1_ARMS]
    plan += [("run", a, t, s) for s in J1_SEEDS for t in J1_TAGS for a in J1_ARMS]
    plan += [("ref", a, t, s) for s in J1_SEEDS for a, t in J1_REFS]
    return plan


def j1_data() -> dict:
    out = {"_plan": j1_plan()}
    st = (J1 / "status").read_text() if (J1 / "status").exists() else ""
    for kind, a, t, s in out["_plan"]:
        d = J1 / "smoke" / f"{a}-s{s}" if kind == "smoke" else J1 / t / f"{a}-s{s}"
        r = read_run(d, J1_SMOKE if kind == "smoke" else J1_STEPS, wall_sps=J1_SPS_PRIOR)
        r["budget"] = J1_SMOKE if kind == "smoke" else J1_STEPS
        ev = [x for x in r["rows"] if "eval/success_rate" in x]
        r["stu"] = ev[-1]["eval/success_rate"] if ev else None
        r["tf"] = ev[-1].get("exec/teacher_fraction") if ev else None
        if kind == "smoke" and r["status"] == "done" and "SMOKE FAILED" in st:
            r["status"] = "failed"
        out[f"{kind}:{a}:{t}:{s}"] = r
    return out


def j1_schedule(d: dict) -> None:
    t0 = now()
    keys = [f"{k}:{a}:{t}:{s}" for k, a, t, s in d["_plan"]]
    sps = [d[k]["avg_sps"] for k in keys if not k.startswith("smoke") and d[k]["avg_sps"] and d[k]["step"] >= 200_000]
    rate = float(np.mean(sps)) if sps else J1_SPS_PRIOR
    slots = sorted(d[k]["eta"] for k in keys if d[k]["status"] == "running" and d[k]["eta"])[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))
    prev = t0 - dt.timedelta(minutes=1)
    for key in keys:
        r = d[key]
        if r["status"] != "queued":
            continue
        dur = 2 if key.startswith("smoke") else J1_STEPS / rate / 60
        slots.sort()
        start = max(slots[0], prev + dt.timedelta(seconds=50))
        r["eta"] = start + dt.timedelta(minutes=dur)
        slots[0] = r["eta"]
        prev = start


def j1_lines(d: dict) -> list:
    runs = [d[f"{k}:{a}:{t}:{s}"] for k, a, t, s in d["_plan"] if k != "smoke"]
    n_done = sum(r["status"] == "done" for r in runs)
    lines = [f"## EXP_J1：老師前綴 + Q 過濾 BC（方法 A、B′）對 JSRL，StackCube（exp_001 設定）（{n_done} / {len(runs)} 完成）", ""] + HEAD13
    for i, (kind, a, t, s) in enumerate(d["_plan"]):
        r = d[f"{kind}:{a}:{t}:{s}"]
        step = min(r["step"], r["budget"])
        sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
        avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
        name = "J1 smoke" if kind == "smoke" else (f"J1 對照 {t}" if kind == "ref" else f"J1 {t}")
        prog = f"{fmt_k(step)}/{fmt_k(r['budget'])}" if kind == "smoke" else f"{step / 1e6:.2f}M/{r['budget'] / 1e6:.0f}M"
        tf = "" if r["tf"] is None else f"老師執行 {r['tf']:.2f}"
        note = (f"60K 步，{t}" if kind == "smoke" else ("同機器對照" if kind == "ref" else "0 demo；BC 老師")) + (f"；{tf}" if tf else "")
        lines.append(f"| {J1_FIRST + i} | {name} | {J1_LABEL[a]} | {s} | {ICON[r['status']]} | {prog} | "
                     f"{100 * step / r['budget']:.0f}% | {sps} | {avg} | — | {F2(r['stu'])} | {_eta(r)} | {note} |")
    return lines + ["",
                    "- 設定同 exp_001：StackCube-v1 sparse、0 demo、SAC、256 GPU envs、3M 步；老師 n50（6.6%）、n75（15.0%）；seeds 1、2。",
                    "- **A**（`roll_soft`）：JSRL 前綴課程 + soft LQBC。**B′**（`qhand`）：老師從頭執行，兩個 critic 都認為學生較好時才交棒（之後不再切回）；20% lane 全程學生；BC 權重 σ(min_i ΔQ_i / 0.3)。兩者老師的 transition 都進 replay。",
                    f"- {J1_FIRST}–{J1_FIRST + 1} smoke（60K 步）；之後正式 run seed-major；最後 4 個是同機器對照（JSRL n75、soft LQBC n50），用來畫圖。",
                    "- 圖：實線＝本機 run；虛線＝exp_001 repo 裡的曲線（其他機器、seeds 0–3）。計畫：`roadmap/EXP_J1_rollin_lqbc.md`；狀態檔：`runs/tmp2/EXP_J1/status`。",
                    "", "![running J1](running_fig_j1.png)", ""]


def j1_plot(d: dict) -> None:
    import exp_j1_results as j1r
    j1r.figure(j1r.load(), OUT_FIG_J1, live=True)


# ---------------------------------------------------------------------------------- exp_final_3a_ii + exp_final_3b
FIN = ROOT / "runs" / "tmp2" / "exp_final"
FIN3A, FIN3B = ROOT / "runs" / "tmp2" / "exp_final_3a_ii", ROOT / "runs" / "tmp2" / "exp_final_3b"
OUT_FIG_F3A, OUT_FIG_F3B = ROOT / "results" / "running_fig_final_3a.png", ROOT / "results" / "running_fig_final_3b.png"
FIN_FIRST = 386                                  # EXP_J1 ends at row 385
FIN_SMOKE, FIN_SPS_PRIOR = 60_000, 1500.0
FIN_SEEDS = ["0", "1", "2"]
FIN_LAMS = ["0.1", "0.3", "1", "3", "10"]
FIN_LABEL = {"soft_lqbc": "soft LQBC", "const_bc": "RL+BC", "lqbc": "hard LQBC", "jsrl": "JSRL",
             "soft_shuffle": "soft 打亂", "teacher": "SAC dense"}
FIN_A = {"stack": ["rl14", "rl47"], "peg": ["peg_rl22", "peg_rl46"]}
FIN_B = {"stack": ["n75", "n200"], "peg": ["peg_bc25", "peg_bc50"]}
FIN_NEW = {"rl47": ("stack", 6_000_000, "目標 0.47"), "peg_rl46": ("peg", 10_000_000, "目標 0.46")}


def fin_task(t: str) -> str:
    return "peg" if t.startswith("peg_") else "stack"


def fin_steps(t: str) -> int:
    return 4_000_000 if fin_task(t) == "peg" else 3_000_000


def fin_seed_jobs(k: str, s: str) -> list:
    out = [f"3a:{a}:{t}:1:{s}" for t in FIN_A[k] for a in ("soft_lqbc", "const_bc", "lqbc", "jsrl")]
    return out + [f"3b:{a}:{t}:{l}:{s}" for t in FIN_B[k] for l in FIN_LAMS for a in ("soft_lqbc", "const_bc")]


def fin_main_jobs() -> list:   # same order as scripts/run_exp_final.sh queue_jobs (12-19 23:05: StackCube first)
    out = []
    for k in ("stack", "peg"):
        out += [j for s in FIN_SEEDS for j in fin_seed_jobs(k, s)]
        for s in FIN_SEEDS:
            out += [f"3b:soft_shuffle:{t}:1:{s}" for t in FIN_B[k]]
            out += [f"3a:jsrl:{t}:1:{s}" for t in FIN_B[k] if not (t == "n75" and s != "0")]
    return out


def fin_smoke(k: str) -> list:
    at, bt = FIN_A[k][0], FIN_B[k][0]
    return [f"3a:{a}:{at}:1:0" for a in ("soft_lqbc", "const_bc", "lqbc", "jsrl")] + \
        [f"3b:soft_lqbc:{bt}:10:0", f"3b:const_bc:{bt}:10:0", f"3b:soft_shuffle:{bt}:1:0"]


def fin_plan() -> list:
    """(kind, job) in table order: 3a_ii table (new teachers, smoke, runs), then 3b table (smoke, runs)."""
    jobs = fin_main_jobs()
    a = [("teacher", f"3a:teacher:{t}:-:-") for t in FIN_NEW]
    a += [("smoke", j) for k in ("stack", "peg") for j in fin_smoke(k) if j.startswith("3a")]
    a += [("run", j) for j in jobs if j.startswith("3a")]
    b = [("smoke", j) for k in ("stack", "peg") for j in fin_smoke(k) if j.startswith("3b")]
    return a + b + [("run", j) for j in jobs if j.startswith("3b")]


def _fin_dir(kind: str, job: str) -> Path:
    e, a, t, l, s = job.split(":")
    if kind == "smoke":
        return FIN / ("smoke" if fin_task(t) == "stack" else "smoke_peg") / job.replace(":", "_")
    return FIN3A / t / f"{a}-s{s}" if e == "3a" else FIN3B / t / f"{a}-l{l}-s{s}"


def fin_teacher(tag: str) -> dict:
    _, cap, note = FIN_NEW[tag]
    d = FIN / f"{tag}_teacher" / "run"
    r = read_run(d, cap, wall_sps=FIN_SPS_PRIOR)
    r["budget"], r["note"] = cap, note
    ev = [x for x in r["rows"] if "eval/success_rate" in x]
    r["stu"] = ev[-1]["eval/success_rate"] if ev else None
    snaps = list((d / "snapshots").glob("*.pt")) if (d / "snapshots").exists() else []
    if snaps:
        r["note"] += f"；{len(snaps)} 個快照"
    if (FIN / f"{tag}.READY").exists():
        r["status"] = "done"
        chk = FIN / f"{tag}_teacher" / "check" / "teacher_check.json"
        if chk.exists() and json.loads(chk.read_text())["teachers"]:
            r["note"] += f"；選中 512 集 {json.loads(chk.read_text())['teachers'][0]['success_at_end']:.3f}"
    elif (FIN / f"{tag}.FAILED").exists():
        r["status"] = "failed"
    elif r["status"] == "done":
        r["status"] = "running"          # run finished, picking the snapshot
    return r


def fin_data() -> dict:
    out = {"_plan": fin_plan()}
    st = (FIN / "status").read_text() if (FIN / "status").exists() else ""
    for kind, job in out["_plan"]:
        if kind == "teacher":
            out[job] = fin_teacher(job.split(":")[2])
            continue
        t = job.split(":")[2]
        budget = FIN_SMOKE if kind == "smoke" else fin_steps(t)
        r = read_run(_fin_dir(kind, job), budget, wall_sps=FIN_SPS_PRIOR)
        r["budget"] = budget
        ev = [x for x in r["rows"] if "eval/success_rate" in x]
        r["stu"] = ev[-1]["eval/success_rate"] if ev else None
        r["bcw"] = ev[-1].get("bc/soft_weight_mean") if ev else None
        if kind == "smoke" and r["status"] == "done" and f"SMOKE {fin_task(t)} FAILED" in st:
            r["status"] = "failed"
        out[f"{kind}|{job}"] = r
    return out


def _fin_key(kind: str, job: str) -> str:
    return job if kind == "teacher" else f"{kind}|{job}"


def fin_schedule(d: dict, slots0: list | None = None) -> None:
    t0 = now()
    order = [("smoke", j) for k in ("stack", "peg") for j in fin_smoke(k)] + [("run", j) for j in fin_main_jobs()]
    keys = [_fin_key(k, j) for k, j in order]
    rate = {}
    for task in ("stack", "peg"):
        sps = [d[k]["avg_sps"] for k in keys if k.startswith("run") and fin_task(k.split(":")[2]) == task
               and d[k]["avg_sps"] and d[k]["step"] >= 200_000]
        rate[task] = float(np.mean(sps)) if sps else (FIN_SPS_PRIOR if task == "stack" else 1000.0)
    allk = keys + [f"3a:teacher:{t}:-:-" for t in FIN_NEW]
    slots = sorted(d[k]["eta"] for k in allk if d[k]["status"] == "running" and d[k]["eta"])[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))
    if slots0:                                       # cut-in runs (exp_final_3b_qnorm) take the slots first
        slots = list(slots0)
    prev = t0 - dt.timedelta(minutes=1)
    for key in keys:
        r = d[key]
        if r["status"] != "queued":
            continue
        t = key.split(":")[2]
        dur = 2 if key.startswith("smoke") else fin_steps(t) / rate[fin_task(t)] / 60
        slots.sort()
        start = max(slots[0], prev + dt.timedelta(seconds=50))
        r["eta"] = start + dt.timedelta(minutes=dur)
        slots[0] = r["eta"]
        prev = start


def fin_lines(d: dict) -> list:
    out = []
    for e, title, fig in [("3a", "exp_final_3a_ii：爛 RL 老師 vs 好 RL 老師（StackCube 3M + PegInsertionSide 4M）", "running_fig_final_3a.png"),
                          ("3b", "exp_final_3b：soft LQBC vs RL+BC（不加 Q-filter）的 λ₂ 掃描（StackCube 3M + PegInsertionSide 4M）",
                           "running_fig_final_3b.png")]:
        items = [(i, k, j) for i, (k, j) in enumerate(d["_plan"]) if j.startswith(e)]
        runs = [d[_fin_key(k, j)] for _, k, j in items if k == "run"]
        n_done = sum(r["status"] == "done" for r in runs)
        lines = [f"## {title}（{n_done} / {len(runs)} 完成）", ""] + HEAD13
        for i, kind, job in items:
            r = d[_fin_key(kind, job)]
            _, a, t, l, s = job.split(":")
            step = min(r["step"], r["budget"])
            sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
            avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
            if kind == "teacher":
                name, seed, prog = f"3a 新老師 {t}", "42", f"{step / 1e6:.2f}M/≤{r['budget'] / 1e6:.0f}M"
                note = r["note"]
            elif kind == "smoke":
                name, seed, prog = f"{e} smoke", s, f"{fmt_k(step)}/{fmt_k(r['budget'])}"
                note = f"60K 步，{t}" + ("" if e == "3a" else f"，λ₂ {l}")
            else:
                name = f"{e} {t}" + ("" if e == "3a" else f" λ{l}")
                seed, prog = s, f"{step / 1e6:.2f}M/{r['budget'] / 1e6:.0f}M"
                note = ("選配：2×2 的 BC 側" if t in FIN_B["stack"] + FIN_B["peg"] else "RL 老師") if e == "3a" else (
                    "選配：shuffled 對照" if a == "soft_shuffle" else "BC 老師")
                if kind == "run" and t in FIN_NEW and not (FIN / f"{t}.READY").exists():
                    note += "；等新老師"
            w = r.get("bcw")
            if w is not None and a != "jsrl" and kind != "teacher":
                note += f"；σ權重 {w:.2f}"
            lines.append(f"| {FIN_FIRST + i} | {name} | {FIN_LABEL.get(a, a)} | {seed} | {ICON[r['status']]} | {prog} | "
                         f"{100 * step / r['budget']:.0f}% | {sps} | {avg} | — | {F2(r['stu'])} | {_eta(r)} | {note} |")
        if e == "3a":
            lines += ["", "- StackCube（3M 步）：RL-14 = `stackcube_18pct.pt`（本機 0.145）；RL-47 = 本機新做的 SAC dense 快照（原本的 `stackcube_40pct.pt` 本機只有 0.162）。",
                      "- PegInsertionSide（4M 步）：Peg RL-22 = `peg_td3_25pct.pt`；Peg RL-46 = 本機新做的 SAC dense 快照。組別：soft LQBC（ours）、RL+BC（w 0.33）、hard LQBC、JSRL。",
                      "- 順序：StackCube seed 0 → Peg seed 0 → seed 1 → seed 2 → 選配。計畫：`roadmap/exp_final_3a_ii.md`；狀態檔：`runs/tmp2/exp_final/status`。新老師那一列的「學生成功率」是老師訓練中的評估。"]
        else:
            lines += ["", "- StackCube：BC n75（本機 0.123）、n200（本機 0.441）；PegInsertionSide：Peg BC-25、BC-50。λ₂ ∈ {0.1, 0.3, 1, 3, 10}；RL+BC 權重固定 0.33；選配 shuffled 對照在 λ₂ = 1。",
                      "- 計畫：`roadmap/exp_final_3b.md`；兩個實驗、兩個任務同一條 chain。"]
        out += lines + ["", f"![running {e} StackCube]({fig})", "", f"![running {e} Peg]({fig.replace('.png', '_peg.png')})", ""]
    return out


def fin_plot() -> None:
    import exp_final_results as fr
    for task, suf in (("stack", ""), ("peg", "_peg")):
        fr.set_task(task)
        d3b = fr.load_3b()
        fr.figure_3a(fr.load_3a(), OUT_FIG_F3A.with_name(f"running_fig_final_3a{suf}.png"), live=True)
        fr.figure_3b(d3b, OUT_FIG_F3B.with_name(f"running_fig_final_3b{suf}.png"), live=True)

# exp_final_3b_qnorm (roadmap/exp_final_3b_qnorm.md): cut-in, StackCube n75, const_bc + Q normalisation (lambda2 1, 10)
# and plain const_bc (lambda2 30, 100), seeds 0-2 seed-major; scripts/run_exp_final_qnorm.sh. Rows 592-605.
QN = ROOT / "runs" / "tmp2" / "exp_final_3b_qnorm"
OUT_FIG_QN = ROOT / "results" / "running_fig_final_3b_qnorm.png"
QN_FIRST = 592                                   # exp_final ends at row 591
QN_SMOKE = ["qnorm:10:0", "plain:100:0"]
QN_JOBS = [f"{v}:{l}:{s}" for s in ("0", "1", "2") for v, l in (("qnorm", "1"), ("qnorm", "10"), ("plain", "30"), ("plain", "100"))]
QN_STEPS, QN_SMOKE_STEPS, QN_SPS_PRIOR = 3_000_000, 60_000, 1150.0
QN_NAME = {"qnorm": "RL+BC Q正規化", "plain": "RL+BC", "softqn": "soft Q正規化"}
# phase 2 (user 12-21): soft_lqbc + Q-norm, lambda2 1/3/10; rows 606 (smoke) and 607-615; status2, smoke2
QN2_SMOKE = ["softqn:10:0"]
QN2_JOBS = [f"softqn:{l}:{s}" for s in ("0", "1", "2") for l in ("1", "3", "10")]
QN_ALL_JOBS = QN_JOBS + QN2_JOBS


def _qn_dir(kind: str, j: str) -> Path:
    v, l, s = j.split(":")
    if kind.startswith("smoke"):
        return QN / kind / j.replace(":", "_")
    return QN / "n75" / (f"soft_lqbc_qnorm-l{l}-s{s}" if v == "softqn" else f"const_bc_{v}-l{l}-s{s}")


def qn_data() -> dict:
    out = {}
    for kind, jobs in (("smoke", QN_SMOKE), ("run", QN_JOBS), ("smoke2", QN2_SMOKE), ("run", QN2_JOBS)):
        for j in jobs:
            d = _qn_dir(kind, j)
            budget = QN_SMOKE_STEPS if kind.startswith("smoke") else QN_STEPS
            r = read_run(d, budget, wall_sps=QN_SPS_PRIOR)
            r["budget"] = budget
            ev = [x for x in r["rows"] if "eval/success_rate" in x]
            tr = [x for x in r["rows"] if "train/q_mean" in x]
            r["stu"] = ev[-1]["eval/success_rate"] if ev else None
            r["q"] = tr[-1]["train/q_mean"] if tr else None
            out[f"{kind}|{j}"] = r
    for kind, sm, stf in (("smoke", QN_SMOKE, "status"), ("smoke2", QN2_SMOKE, "status2")):
        st = (QN / stf).read_text() if (QN / stf).exists() else ""
        if "SMOKE FAILED" in st:
            for j in sm:
                if out[f"{kind}|{j}"]["status"] == "done":
                    out[f"{kind}|{j}"]["status"] = "failed"
    return out


def qn_schedule(d: dict, busy_etas: list) -> list:
    """ETAs of the queued cut-in runs (they take the next free slots before any exp_final run); returns the 3 slot
    end times after them, for fin_schedule."""
    t0 = now()
    mine = sorted(r["eta"] for r in d.values() if r["status"] == "running" and r["eta"])
    slots = sorted(mine + [e for e in busy_etas if e])[:MAXC]
    slots += [t0] * max(0, MAXC - len(slots))
    sps = [r["avg_sps"] for k, r in d.items() if k.startswith("run") and r["avg_sps"] and r["step"] >= 200_000]
    rate = float(np.mean(sps)) if sps else QN_SPS_PRIOR
    smoke_left = [k for k in d if k.startswith("smoke") and d[k]["status"] == "queued"]
    if smoke_left:                                   # both smokes in one slot, one after the other
        slots.sort()
        start = slots[0]
        for k in smoke_left:
            d[k]["eta"] = start + dt.timedelta(minutes=3)
            start = d[k]["eta"]
        slots[0] = start
    for j in QN_ALL_JOBS:
        r = d[f"run|{j}"]
        if r["status"] != "queued":
            continue
        slots.sort()
        r["eta"] = slots[0] + dt.timedelta(seconds=QN_STEPS / rate + 120)
        slots[0] = r["eta"]
    return sorted(slots)


def _qn_row(no, kind, j, r, icon, note) -> str:
    v, l, s = j.split(":")
    step = min(r["step"], r["budget"])
    sps = "—" if r["sps"] is None or r["status"] != "running" else f"{r['sps']:.0f}"
    avg = "—" if r["avg_sps"] is None else f"{r['avg_sps']:.0f}"
    name = "3b-Qn smoke" if kind.startswith("smoke") else f"3b-Qn n75 λ{l}"
    prog = f"{fmt_k(step)}/{fmt_k(r['budget'])}" if kind.startswith("smoke") else f"{step / 1e6:.2f}M/{r['budget'] / 1e6:.0f}M"
    if r["q"] is not None:
        note += f"；Q {r['q']:.0f}"
    return (f"| {no} | {name} | {QN_NAME[v]} | {s} | {icon} | {prog} | {100 * step / r['budget']:.0f}% | {sps} | {avg} | "
            f"— | {F2(r['stu'])} | {_eta(r)} | {note} |")


def _qn_items() -> list:
    return ([("smoke", j) for j in QN_SMOKE] + [("run", j) for j in QN_JOBS]
            + [("smoke2", j) for j in QN2_SMOKE] + [("run", j) for j in QN2_JOBS])


def qn_cutin_rows(d: dict) -> list:   # unfinished cut-in jobs, same # and data as in the qnorm table
    return [_qn_row(QN_FIRST + i, k, j, d[f"{k}|{j}"], cutin_status(d[f"{k}|{j}"], "🔴"), "60K 步" if k.startswith("smoke") else "BC 老師 n75")
            for i, (k, j) in enumerate(_qn_items()) if d[f"{k}|{j}"]["status"] not in ("done",)]


def qn_lines(d: dict) -> list:
    n_done = sum(d[f"run|{j}"]["status"] == "done" for j in QN_ALL_JOBS)
    lines = [f"## exp_final_3b_qnorm：Q 正規化對照 + λ 加大 + soft Q 正規化（StackCube n75 3M，插隊）（{n_done} / {len(QN_ALL_JOBS)} 完成）", ""] + HEAD13
    for i, (k, j) in enumerate(_qn_items()):
        r = d[f"{k}|{j}"]
        lines.append(_qn_row(QN_FIRST + i, k, j, r, cutin_status(r, "⚠️"), "插隊；" + ("60K 步" if k.startswith("smoke") else "BC 老師 n75")))
    lines += ["", "- RL+BC Q正規化 = const_bc（權重 0.33），actor 的 RL 項除以 max(mean|Q|, 1)（TD3+BC 的做法），λ₂ 1、10；"
              "RL+BC = 原本的 const_bc，λ₂ 30、100（補 exp_final_3b 的 0.1–10）。備註的 Q = 最新的 train/q_mean。",
              "- 第二階段（606–615，12-21 加）：soft Q正規化 = soft LQBC（Q-filter）+ 同樣的 Q 正規化，λ₂ 1、3、10。",
              "- 計畫：`roadmap/exp_final_3b_qnorm.md`；狀態檔：`runs/tmp2/exp_final_3b_qnorm/status`、`status2`。", "",
              "![running 3b qnorm](running_fig_final_3b_qnorm.png)", ""]
    return lines


def qn_plot(d: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def curve(dirs):
        evs = []
        for dd in dirs:
            met = dd / "metrics.jsonl"
            if not met.exists():
                continue
            rows = [json.loads(x) for x in met.read_text().splitlines() if x.strip()]
            ev = [(x["train_env_steps"], x["eval/success_rate"]) for x in rows if "eval/success_rate" in x]
            qs = [(x["train_env_steps"], x["train/q_mean"]) for x in rows if "train/q_mean" in x]
            if ev:
                evs.append((ev, qs))
        return evs

    groups = [("const_bc λ₂ 1 (exp_final_3b)", [FIN3B / "n75" / f"const_bc-l1-s{s}" for s in FIN_SEEDS], "#9aa0a6", "--"),
              ("const_bc λ₂ 10 (exp_final_3b)", [FIN3B / "n75" / f"const_bc-l10-s{s}" for s in FIN_SEEDS], "#3c4043", "--"),
              ("const_bc + Q-norm λ₂ 1", [QN / "n75" / f"const_bc_qnorm-l1-s{s}" for s in FIN_SEEDS], "#4dabf7", "-"),
              ("const_bc + Q-norm λ₂ 10", [QN / "n75" / f"const_bc_qnorm-l10-s{s}" for s in FIN_SEEDS], "#1864ab", "-"),
              ("const_bc λ₂ 30", [QN / "n75" / f"const_bc_plain-l30-s{s}" for s in FIN_SEEDS], "#f59f00", "-"),
              ("const_bc λ₂ 100", [QN / "n75" / f"const_bc_plain-l100-s{s}" for s in FIN_SEEDS], "#c92a2a", "-"),
              ("soft_lqbc + Q-norm λ₂ 1", [QN / "n75" / f"soft_lqbc_qnorm-l1-s{s}" for s in FIN_SEEDS], "#b197fc", ":"),
              ("soft_lqbc + Q-norm λ₂ 3", [QN / "n75" / f"soft_lqbc_qnorm-l3-s{s}" for s in FIN_SEEDS], "#7950f2", ":"),
              ("soft_lqbc + Q-norm λ₂ 10", [QN / "n75" / f"soft_lqbc_qnorm-l10-s{s}" for s in FIN_SEEDS], "#5f3dc4", ":")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for lab, dirs, col, ls in groups:
        cs = curve(dirs)
        if not cs:
            continue
        running = sum(1 for dd in dirs if (dd / "run.json").exists() and json.loads((dd / "run.json").read_text()).get("status") != "completed")
        for ax, idx in ((axes[0], 0), (axes[1], 1)):
            series = [c[idx] for c in cs if c[idx]]
            if not series:
                continue
            grid = sorted({x for sr in series for x, _ in sr})
            vals = []
            for g in grid:
                vs = [dict(sr)[g] for sr in series if g in dict(sr)]
                vals.append((g, float(np.mean(vs)), float(np.std(vs, ddof=1)) if len(vs) >= 2 else None))
            xs = [g / 1e6 for g, _, _ in vals]
            ax.plot(xs, [m for _, m, _ in vals], color=col, ls=ls, lw=2,
                    label=f"{lab} (n={len(series)}{f', {running} running' if running else ''})")
            band = [(x, m, sd) for x, (_, m, sd) in zip(xs, vals) if sd is not None]
            if band:
                ax.fill_between([b[0] for b in band], [b[1] - b[2] for b in band], [b[1] + b[2] for b in band], color=col, alpha=0.12)
    axes[0].axhline(0.123, color="#2f9e44", ls=":", lw=1.5, label="BC teacher n75 (0.123)")
    axes[0].set(xlabel="env steps (M)", ylabel="eval success", ylim=(-0.02, 1.02), title="Success")
    axes[1].set(xlabel="env steps (M)", ylabel="train/q_mean", title="Q value (why the BC share shrinks)")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    n_done = sum(d[f"run|{j}"]["status"] == "done" for j in QN_ALL_JOBS)
    fig.suptitle(f"exp_final_3b_qnorm StackCube n75 | Mean ± sample SD | {n_done} of {len(QN_ALL_JOBS)} runs complete")
    fig.tight_layout()
    fig.savefig(OUT_FIG_QN, dpi=110)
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
    b7 = b7_data()
    b7_schedule(b7)
    b7_plot(b7)
    b72 = b72_data()
    b72_schedule(b72)
    b72_plot(b72)
    b8 = b8_data()
    b8_schedule(b8)
    b8_plot(b8)
    m1 = m1_data()
    m2 = m1_data("M2")
    m1_schedule(m1, m2)
    m1_plot(m1)
    fin = fin_data()
    qn = qn_data()
    fin_run_etas = [r["eta"] for k, r in fin.items() if k != "_plan" and r["status"] == "running" and r["eta"]]
    fin_schedule(fin, qn_schedule(qn, fin_run_etas))
    fin_plot()
    qn_plot(qn)
    m2_first = M1_FIRST + len(m1["_plan"])                          # row 344
    if any(m2[f"{k}:{a}:{m}:{s}"]["status"] != "queued" for k, a, m, s in m2["_plan"]) or (M2 / "status").exists():
        m1_plot(m2)
    b7_paused = (B7 / "PAUSED").exists()                            # user 2026-12-16 14:15: B7 paused for B8
    # order: cut-in jobs, then the experiment that is running / queued, then the resource check,
    # then the paused experiments (tables and figures), last the finished EXP_B2 pointer
    cut = cutin_lines(b3, len(ORDER) + 1, runs, len(ORDER) + len(B3_JOBS) + 1, b4_first + len(B4_TEACHERS) + 7 * 4, b4)
    b6_paused = (B6 / "PAUSED").exists()
    b7_all = b72_lines(b72) + b7_lines(b7)
    active = qn_lines(qn) + fin_lines(fin) + ([] if b7_paused else b7_all) + ([] if b6_paused else b6_lines(b6, b6_te, b6_first))
    finished_b52 = b52_lines(b52, b52_no)
    if b52["status"] != "done":                                     # cut-in section row (same # and data)
        add = _b52_row(b52_no, b52, cutin_status(b52, "🔴"), True)
        if "目前沒有插隊實驗。" in cut:
            i = cut.index("目前沒有插隊實驗。")
            cut = cut[:i] + HEAD13 + [add] + cut[i + 1:]
        else:
            j = max(k for k, ln in enumerate(cut) if ln.startswith("| "))
            cut = cut[:j + 1] + [add] + cut[j + 1:]
    b7_cut = ([] if b7_paused else b7_cutin_rows(b7) + b72_cutin_rows(b72)) + b8_cutin_rows(b8) + qn_cutin_rows(qn)
    if b7_cut:                                                      # cut-in section rows (same # and data)
        if "目前沒有插隊實驗。" in cut:
            i = cut.index("目前沒有插隊實驗。")
            cut = cut[:i] + HEAD13 + b7_cut + cut[i + 1:]
        else:
            j = max(k for k, ln in enumerate(cut) if ln.startswith("| "))
            cut = cut[:j + 1] + b7_cut + cut[j + 1:]
    paused = ((b7_all if b7_paused else []) + (b6_lines(b6, b6_te, b6_first) if b6_paused else []) + b5_lines(b5, b5_teacher, b5_first)
              + b4_lines(b4, teachers, b4_first) + b3_lines(b3, len(ORDER) + 1))
    if b52["status"] == "done":                                     # finished: one-line pointer only
        finished_b52 = ["## EXP_B5-2：✅ 已完成（第 102 列），結果在 [`EXP_B5/mlp_teacher/summary.md`](EXP_B5/mlp_teacher/summary.md)", ""]
    lines = [f"# 正在跑的實驗（running）", "",
             f"**上次更新：{now():%Y-%m-%d %H:%M:%S}（台北）**　自動每 10 分鐘更新；說「renew running」會立刻更新。", "",
             *cut, *running_lines(active + paused + finished_b52, cut),
             "# ⏳ 待跑的實驗（這一組還有 run 在排隊或在跑；剛跑完的也在這裡）", "", *active, *resources(),
             "", "# ⚠️ 已暫停的實驗", "",
             f"EXP_B3、B4、B5、B6{'、B7（含 B7-2）' if b7_paused else ''} 都已暫停，表格和圖移到 [`running_storage.md`](running_storage.md)（需要時再拿出來）。", "",
             "# ✅ 已跑完的實驗", "",
             "## EXP_J1：✅ 已完成（第 372–385 列，StackCube 前綴 + Q 過濾 BC），結果在 [`EXP_J1/results.md`](EXP_J1/results.md)", "",
             "## EXP_M2：✅ 已完成（第 344–371 列，Adroit Pen），結果在 [`EXP_M2/results.md`](EXP_M2/results.md)（summary 與 README 段落待寫）", "",
             "## EXP_M1（含 M1-b）：✅ 已完成（第 298–343 列，AntMaze），結果在 [`EXP_M1/results.md`](EXP_M1/results.md)（summary 與 README 段落待寫）", "",
             *b8_lines(b8), *finished_b52,
             "## EXP_B2：✅ 已完成（1–18 列和拆解補跑 28–33 列），結果移到 [`results/README.md`](README.md#exp_b2tigeribrl-對-ibrl)、[`EXP_B2/summary.md`](EXP_B2/summary.md)", ""]
    OUT_MD.write_text("\n".join(lines))
    OUT_STORAGE.write_text("\n".join([
        "# 暫停中的實驗（running storage）", "",
        f"**上次更新：{now():%Y-%m-%d %H:%M:%S}（台北）**　使用者 2026-12-15 23:36：EXP_B7 以外的實驗都先暫停，不放在 "
        "[`running.md`](running.md)；需要時再從這裡拿出來（續跑指令寫在各實驗的說明裡）。`#` 和 running.md 共用同一套編號。", "",
        *paused]))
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
                or alive("scripts/run_exp_b5.sh _") or alive("scripts/run_exp_b6.sh _") or alive("scripts/run_exp_b7.sh _")
                or alive("scripts/run_exp_b8.sh _") or alive("scripts/run_exp_m1.sh _")
                or alive("scripts/run_exp_m2.sh _") or alive("scripts/run_exp_j1.sh _")
                or alive("scripts/run_exp_final.sh _") or alive("scripts/run_exp_final_qnorm.sh _")):
            break


if __name__ == "__main__":
    main()
