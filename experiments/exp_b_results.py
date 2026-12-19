"""Results tables and figures for EXP_B4, EXP_B5 (+ B5-2) and EXP_B6. CPU only, reads runs/tmp2/EXP_B*/.

  python experiments/exp_b_results.py b4|b5|b6|b7|all

Writes results/EXP_B4/partial/, results/EXP_B5/partial/, results/EXP_B5/mlp_teacher/ (B5-2) and
results/EXP_B6/partial/: fig_<name>.png, results.md, seeds.csv, metrics.json. "partial" = not all planned
runs are done (B4/B5 paused, B6 running): titles and tables say NOT FINISHED.

Metrics (student alone = actor without noise, the main metric of B4-B6):
  AUC      mean of student success over the evals at 50K..1M (B4/B5/B6 roadmaps)
  S50/S80  first eval step where the trailing mean of 3 evals is >= 0.5 / 0.8
  last3    mean of the last 3 evals (950K, 975K, 1M; 3 x 128 episodes)
  F512     the 512-episode student eval after 1M (run.json final_eval)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import running_status as rs  # noqa: E402  (arm labels and colours, one source of truth)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "tmp2"
BUDGET = 1_000_000
CUT = BUDGET + 12_500
SEEDS = (0, 1, 2)


def teacher_sr(name: str) -> float:
    return json.loads((ROOT / "teachers" / f"{name}.json").read_text())["step_mode_success"]


def load(d: Path):
    rp, mp = d / "run.json", d / "metrics.jsonl"
    if not rp.exists() or not mp.exists():
        return None
    run = json.loads(rp.read_text())
    rows = [json.loads(x) for x in mp.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["train_env_steps"] <= CUT]
    return run, rows if rows else None


def first_reach(st, sr, x, w=3):
    for i in range(w - 1, len(sr)):
        if np.nanmean(sr[i - w + 1:i + 1]) >= x:
            return int(st[i])
    return None


def at(st, sr, step):
    ok = np.where(st <= step + 12_500)[0]
    return float(sr[ok[-1]]) if len(ok) else None


def metrics(run, rows) -> dict:
    st = np.array([r["train_env_steps"] for r in rows], dtype=float)
    sr = np.array([r.get("eval_student/success", np.nan) for r in rows], dtype=float)
    dep = np.array([r.get("eval_deployed/success", np.nan) for r in rows], dtype=float)
    tf = [r["exec/teacher_frac"] for r in rows if r.get("exec/teacher_frac") is not None]
    done = run.get("status") == "completed"
    win = (st >= 50_000 - 1) & (st <= CUT)
    fe = run.get("final_eval") or {}
    return {"status": run.get("status"), "last_step": int(st[-1]), "completed": done,
            "AUC": float(np.nanmean(sr[win])) if win.any() else None,
            "AUC_deployed": float(np.nanmean(dep[win])) if win.any() and not np.all(np.isnan(dep[win])) else None,
            "SR100K": at(st, sr, 100_000), "SR300K": at(st, sr, 300_000), "SR1M": at(st, sr, BUDGET) if done else None,
            "S50": first_reach(st, sr, 0.5), "S80": first_reach(st, sr, 0.8),
            "last3": float(np.nanmean(sr[-3:])) if done else None,
            "F512": fe.get("eval_student/success"),
            "teacher_frac_first": tf[0] if tf else None, "teacher_frac_last": tf[-1] if tf else None,
            "teacher_exec_M": run.get("teacher_exec_total", 0) / 1e6 if run.get("teacher_exec_total") is not None else None,
            "teacher_queries_M": run.get("teacher_queries_total", 0) / 1e6 if run.get("teacher_queries_total") is not None else None}


def ms(vals, p=3):
    v = [x for x in vals if x is not None]
    if not v:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.{p}f}"
    return f"{np.mean(v):.{p}f} ± {np.std(v, ddof=1):.{p}f}"


def kf(x):
    return "沒到" if x is None else f"{x / 1e3:.0f}K"


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def plot(groups, refs, out_png: Path, title: str):
    """groups: [(label, colour, [(run, rows), ...])]; one line per group = mean over seeds, ± sample SD band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, key, ttl in ((axes[0], "eval_student/success", "Student alone success (no noise)"),
                         (axes[1], "exec/teacher_frac", "Training: fraction of steps executed by the teacher")):
        for label, colour, runs in groups:
            colour, ls = colour if isinstance(colour, tuple) else (colour, "-")   # (colour, linestyle) allowed
            curves = []
            for run, rows in runs:
                st = np.array([r["train_env_steps"] for r in rows], dtype=float)
                y = np.array([np.nan if r.get(key) is None else r[key] for r in rows], dtype=float)
                if not np.all(np.isnan(y)):
                    curves.append((st, y))
            if not curves:
                continue
            L = min(len(c[0]) for c in curves)
            st, Y = curves[0][0][:L], np.stack([c[1][:L] for c in curves])
            mu = np.nanmean(Y, 0)
            running = sum(1 for run, _ in runs if run.get("status") != "completed")
            n_lab = f"n={len(curves)}" + (f", {running} running" if running else "")
            ax.plot(st / 1e6, mu, color=colour, ls=ls, lw=2, label=f"{label} ({n_lab})")
            if len(curves) >= 2:
                sd = np.nanstd(Y, 0, ddof=1)
                ax.fill_between(st / 1e6, mu - sd, mu + sd, color=colour, alpha=0.15, lw=0)
        if key.startswith("eval"):
            for name, v, ls in refs:
                ax.axhline(v, color="#666666", ls=ls, lw=1, label=f"{name} {v:.2f}")
            ax.set_ylim(-0.02, 1.02)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("Train env steps (M)")
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7.5, loc="best", frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


COLS = ("AUC", "SR100K", "SR300K", "S50", "S80", "last3", "F512", "teacher_frac_last", "teacher_exec_M", "teacher_queries_M")
HEAD = ("組", "seeds", "學生 AUC 50K–1M", "SR@100K", "SR@300K", "S50", "S80", "最後 3 次", "F512",
        "最後的老師執行比例", "老師執行（M）", "老師查詢（M）")


def table(groups_m, partial_note: str) -> list:
    """groups_m: [(label, {seed: metrics})] -> mean ± SD table and per-seed table (markdown lines)."""
    lines = [partial_note, "", "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    for label, M in groups_m:
        v = list(M.values())
        if not v:
            continue
        s50 = " / ".join(kf(m["S50"]) for m in v)
        s80 = " / ".join(kf(m["S80"]) for m in v)
        lines.append(f"| {label} | {len(v)} | {ms([m['AUC'] for m in v])} | {ms([m['SR100K'] for m in v], 2)} | "
                     f"{ms([m['SR300K'] for m in v], 2)} | {s50} | {s80} | {ms([m['last3'] for m in v])} | "
                     f"{ms([m['F512'] for m in v])} | {ms([m['teacher_frac_last'] for m in v], 2)} | "
                     f"{ms([m['teacher_exec_M'] for m in v], 3)} | {ms([m['teacher_queries_M'] for m in v], 3)} |")
    lines += ["", "每個 seed：", "", "| 組 | seed | 狀態 | 已跑 | " + " | ".join(COLS) + " |", "|" + "---|" * (len(COLS) + 4)]
    for label, M in groups_m:
        for s, m in M.items():
            cells = [kf(m[c]) if c in ("S50", "S80") else f3(m[c]) for c in COLS]
            lines.append(f"| {label} | {s} | {m['status']} | {m['last_step'] / 1e3:.0f}K | " + " | ".join(cells) + " |")
    return lines


def write(out: Path, name: str, title: str, groups, refs, header: list):
    """groups: [(key, label, colour, {seed: (run, rows)})]."""
    out.mkdir(parents=True, exist_ok=True)
    gm = [(label, {s: metrics(*rr) for s, rr in R.items()}) for _, label, _, R in groups]
    plot([(label, colour, list(R.values())) for _, label, colour, R in groups], refs, out / f"fig_{name}.png", title)
    note = "**尚未完成／NOT FINISHED**" if "NOT FINISHED" in title else ""
    lines = [f"# {name} results", ""] + header + [""] + table(gm, note) + ["", f"![{name}](fig_{name}.png)", ""]
    (out / "results.md").write_text("\n".join(lines))
    with (out / "seeds.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "seed", "status", "last_step"] + list(COLS) + ["AUC_deployed"])
        for (key, *_), (label, M) in zip(groups, gm):
            for s, m in M.items():
                w.writerow([key, s, m["status"], m["last_step"]] + [m[c] for c in COLS] + [m["AUC_deployed"]])
    (out / "metrics.json").write_text(json.dumps({k: M for (k, *_), (_, M) in zip(groups, gm)}, indent=2))
    print("\n".join(lines))


def runs_of(base: Path, pattern: str, seeds=SEEDS) -> dict:
    R = {}
    for s in seeds:
        r = load(base / pattern.format(s=s))
        if r is not None and r[1]:
            R[s] = r
    return R


def b4():
    groups = [(a, rs.B4_EN[a], rs.B4_COLOR[a], runs_of(RUNS / "EXP_B4" / "formal", f"{a}-s{{s}}")) for a in rs.B4_ARMS]
    groups.append(("ibrl_soft_nodemo", "A IBRL soft, NO demos in replay (cut-in)", "#222222",
                   runs_of(RUNS / "EXP_B4" / "cutin", "ibrl_soft_nodemo-s{s}", (0,))))
    done = sum(1 for g in groups[:-1] for r, _ in g[3].values() if r.get("status") == "completed")
    t = teacher_sr("stackcube_flowbc_demos100_p35")
    write(ROOT / "results" / "EXP_B4" / "partial", "EXP_B4",
          f"EXP_B4 StackCube, flow BC teacher {t:.2f}, 100 demos | NOT FINISHED (paused) | Mean ± sample SD | {done} of 21 runs complete",
          [g for g in groups if g[3]], [("flow BC teacher", t, ":")],
          [f"老師：`teachers/stackcube_flowbc_demos100_p35.pt`（512 回合 {t:.3f}）；replay 放 100 條 demo（插隊組不放）。"])


def b5():
    groups = [(a, rs.B5_EN[a], rs.B5_COLOR[a], runs_of(RUNS / "EXP_B5" / "formal", f"{a}-s{{s}}")) for a in rs.B5_ARMS]
    done = sum(1 for g in groups for r, _ in g[3].values() if r.get("status") == "completed")
    t = teacher_sr("stackcube_flowbc_demos50_p09")
    write(ROOT / "results" / "EXP_B5" / "partial", "EXP_B5",
          f"EXP_B5 StackCube, flow BC teacher {t:.2f}, 50 demos | NOT FINISHED (paused) | Mean ± sample SD | {done} of 30 runs complete",
          [g for g in groups if g[3]], [("flow BC teacher", t, ":")],
          [f"老師：`teachers/stackcube_flowbc_demos50_p09.pt`（512 回合 {t:.3f}）；replay 放 50 條 demo。H、I、J 只跑過 50K smoke，沒有正式 run。"])
    # B5-2: one cut-in run, MLP teacher 0.50 vs the B2 ablation "IBRL soft width 256" (flow 0.62), both 200 demos
    mlp = json.loads((RUNS / "EXP_B5_2" / "teacher" / "bc_eval.json").read_text())["step_mode"]["success_at_end"] \
        if (RUNS / "EXP_B5_2" / "teacher" / "bc_eval.json").exists() else 0.5
    g2 = [("mlp200", "IBRL soft w256, MLP BC teacher (200 demos)", "#d63031", runs_of(RUNS / "EXP_B5_2", "ibrl_soft_mlp200-s{s}", (0,))),
          ("b2_w256", "IBRL soft w256, flow BC teacher (EXP_B2 ablation)", "#257de0",
           runs_of(RUNS / "EXP_B2" / "ablation", "ibrl_soft_w256-s{s}"))]
    write(ROOT / "results" / "EXP_B5" / "mlp_teacher", "EXP_B5_2",
          "EXP_B5-2 StackCube, 200 demos in replay: MLP BC teacher vs flow BC teacher | Mean ± sample SD",
          g2, [("MLP BC teacher", mlp, "--"), ("flow BC teacher", 0.619, ":")],
          [f"MLP 老師：`runs/tmp2/maniskill-stackcube/teachers/bc_demos200.pt`（舊 IBRL 配方，本次 512 回合 {mlp:.3f}）；"
           "flow 老師 0.619（EXP_B2）。兩邊都是 IBRL soft、寬度 2×256、200 條 demo、UTD 0.5。"])


def b6():
    cfg = (RUNS / "EXP_B6" / "chosen_cfg").read_text().strip() if (RUNS / "EXP_B6" / "chosen_cfg").exists() else None
    groups = []
    for c in ("B", "C"):
        for a in ("ibrl_soft", "e1"):
            R = runs_of(RUNS / "EXP_B6" / "pilot" / c, f"{a}-p50-s{{s}}", (0,))
            if R:
                groups.append((f"pilot_{c}_{a}", f"pilot {c}: {rs.B6_EN[a]} (p50)",
                               rs.B6_COLOR[a] if c == "B" else {"ibrl_soft": "#74b9ff", "e1": "#fab1a0"}[a], R))
    for t in rs.B6_T:
        for a in rs.B6_ARMS:
            R = runs_of(RUNS / "EXP_B6" / "formal", f"{a}-{t}-s{{s}}")
            if R:
                groups.append((f"{a}_{t}", f"{rs.B6_EN[a]} ({t})", rs.B6_COLOR[a], R))
    done = sum(1 for g in groups for r, _ in g[3].values() if r.get("status") == "completed")
    p50, p25 = teacher_sr("stackcube_flowbc_demos200_b6_p54"), teacher_sr("stackcube_flowbc_demos200_b6_p29")
    mix = []
    for t in ("p50", "p25"):
        p = RUNS / "EXP_B6" / "teacher" / f"mix_{t}.json"
        if p.exists():
            mix.append((t, json.loads(p.read_text())))
    header = [f"老師（同一次 flow BC 訓練的快照，200 條 demo，學生看不到 demo）：p50 = {p50:.3f}，p25 = {p25:.3f}（512 回合）。",
              f"學習器：{'已選 ' + cfg if cfg else '試驗中（B 對 C），還沒選'}。replay 一開始是空的。", ""]
    if mix:
        pats = list(mix[0][1]["patterns"].keys()) if "patterns" in mix[0][1] else None
        if pats:
            header += ["老師混合量測（256 回合；成功 / 曾抓到 / 曾疊上）：", "",
                       "| 老師 | " + " | ".join(pats) + " |", "|---|" + "---|" * len(pats)]
            for t, d in mix:
                cells = [f"{d['patterns'][p]['success_at_end']:.2f} / {d['patterns'][p]['ever_grasped']:.2f} / "
                         f"{d['patterns'][p]['ever_on_cubeB']:.2f}" for p in pats]
                header.append(f"| {t} | " + " | ".join(cells) + " |")
    write(ROOT / "results" / "EXP_B6" / "partial", "EXP_B6",
          f"EXP_B6 StackCube, NO demos for the student | NOT FINISHED (pilot) | Mean ± sample SD | {done} of 38 runs complete",
          groups, [("teacher p50", p50, ":"), ("teacher p25", p25, "--")], header)


def b7():
    """EXP_B7: few demos; one panel-group per N (teacher and replay use the same N demos)."""
    groups, refs, header = [], [], []
    cols = {"ibrl_soft": "#257de0", "e1": "#d63031", "lqbc": "#f2a600", "noteach": "#222222"}
    en = {**rs.B6_EN, "noteach": "TD3 + demos, no teacher"}
    # d<N> = learner B; d<N>_x5 = exp5-like learner (gamma 0.9, n-step 1, UTD 0.125, lr 3e-4)
    ns = sorted({p.name[1:] for p in (RUNS / "EXP_B7").glob("d[0-9]*") if p.is_dir()},
                key=lambda k: (int(k.split("_")[0]), k), reverse=True)
    styles = ["-", "--", ":", "-."]          # one line style per N, one colour per arm
    for i, n in enumerate(ns):
        ev = RUNS / "EXP_B7" / "teacher" / f"d{n.split('_')[0]}" / "ckpt_eval.json"
        t = json.loads(ev.read_text()) if ev.exists() else {}
        if t.get("pass") and "_" not in n:
            refs.append((f"MLP BC teacher, {n} demos", t["chosen_confirm"], ":" if n == ns[0] else "--"))
            header.append(f"- {n} 條 demo 的 MLP BC 老師：最好的快照 `{t['chosen']}`，成功率 {t['chosen_confirm']:.3f}、"
                          f"success_once {t['step_mode']['success_once']:.3f}（512 回合）。")
        lab = f"{n.split('_')[0]} demos, exp5 learner" if n.endswith("_x5") else f"{n} demos"
        for a in ("ibrl_soft", "e1", "lqbc", "noteach"):
            R = runs_of(RUNS / "EXP_B7" / f"d{n}", f"{a}-s{{s}}")
            if R:
                groups.append((f"{a}_d{n}", f"{en[a]}, {lab}", (cols[a], styles[i % 4]), R))
    done = sum(1 for g in groups for r, _ in g[3].values() if r.get("status") == "completed")
    total = sum(len(g[3]) for g in groups)
    final = total >= 48 and done == total          # 16 groups x 3 seeds (EXP_B7 plan v2 + N 20 + x5 + TD3)
    out = ROOT / "results" / "EXP_B7" / ("" if final else "partial")
    tag = "" if final else " | NOT FINISHED"
    for n in ns:   # one figure per N: student success | teacher execution fraction
        gs = [(lab, col[0], list(R.values())) for key, lab, col, R in groups if key.endswith(f"_d{n}")]
        if not gs:
            continue
        t_ref = [(f"MLP BC teacher alone, {n.split('_')[0]} demos", r[1], ":") for r in refs
                 if r[0].endswith(f", {n.split('_')[0]} demos")]
        n_seeds = max(len(g[2]) for g in gs)
        plot(gs, t_ref, out / f"fig_d{n}.png",
             f"EXP_B7 StackCube, {n.split('_')[0]} demos train the MLP teacher and sit in the replay"
             f"{' | exp5 learner: γ 0.9, n-step 1, UTD 0.125, lr 3e-4' if n.endswith('_x5') else ''}{tag} | "
             f"Mean ± sample SD | seeds per arm: {n_seeds}")
    auc_vs_n(groups, refs, out / "fig_auc_vs_n.png", tag)
    write(out, "EXP_B7",
          f"EXP_B7 StackCube, few demos (MLP BC teacher + replay){tag} | Mean ± sample SD | {done} of {total} runs complete",
          groups, refs, header or ["老師還沒挑好。"])


def b8():
    """EXP_B8: EXP_B7 settings 1-4 (N = 10, 20, 25, 50; the B7 MLP BC teacher + the same demos in replay) with a
    SAC learner (n-step 1, gamma 0.99, UTD 0.5), 2M steps. AUC = mean student success over the evals at 50K-2M."""
    global BUDGET, CUT
    BUDGET, CUT = 2_000_000, 2_000_000 + 12_500
    groups, refs = [], []
    header = ["- 學習器：SAC（tanh-Gaussian actor、自動調 α、twin critic），n-step 1、γ 0.99、UTD 0.5、lr 1e-4、256 envs、"
              "replay 2M；每個 run 2M 步。下表的「AUC」是 50K–2M 的平均，「SR@1M」欄其實是 2M 時的成功率，F512 是 2M 後 512 回合。"]
    cols = {"ibrl_soft": "#257de0", "e1": "#d63031", "lqbc": "#f2a600", "noteach": "#222222"}
    en = {"ibrl_soft": "IBRL soft (SAC)", "e1": "E1 (ours, SAC)", "lqbc": "Live Q-filter BC (SAC)",
          "noteach": "SAC + demos, no teacher"}
    ns = [n for n in ("50", "25", "20", "10") if (RUNS / "EXP_B8" / f"d{n}").is_dir()]
    styles = ["-", "--", ":", "-."]
    for i, n in enumerate(ns):
        ev = RUNS / "EXP_B7" / "teacher" / f"d{n}" / "ckpt_eval.json"
        t = json.loads(ev.read_text()) if ev.exists() else {}
        if t.get("pass"):
            refs.append((f"MLP BC teacher, {n} demos", t["chosen_confirm"], ":" if n == ns[0] else "--"))
            header.append(f"- {n} 條 demo 的 MLP BC 老師（EXP_B7 的同一個檔案）：`{t['chosen']}`，成功率 {t['chosen_confirm']:.3f}。")
        for a in ("ibrl_soft", "e1", "lqbc", "noteach"):
            R = runs_of(RUNS / "EXP_B8" / f"d{n}", f"{a}-s{{s}}")
            if R:
                groups.append((f"{a}_d{n}", f"{en[a]}, {n} demos", (cols[a], styles[i % 4]), R))
    done = sum(1 for g in groups for r, _ in g[3].values() if r.get("status") == "completed")
    total = sum(len(g[3]) for g in groups)
    final = total >= 48 and done == total
    out = ROOT / "results" / "EXP_B8" / ("" if final else "partial")
    tag = "" if final else " | NOT FINISHED"
    for n in ns:
        gs = [(lab, col[0], list(R.values())) for key, lab, col, R in groups if key.endswith(f"_d{n}")]
        if not gs:
            continue
        t_ref = [(f"MLP BC teacher alone, {n} demos", r[1], ":") for r in refs if r[0].endswith(f", {n} demos")]
        plot(gs, t_ref, out / f"fig_d{n}.png",
             f"EXP_B8 StackCube SAC (n-step 1), {n} demos train the MLP teacher and sit in the replay{tag} | "
             f"Mean ± sample SD | seeds per arm: {max(len(g[2]) for g in gs)}")
    auc_vs_n(groups, refs, out / "fig_auc_vs_n.png", tag, name="EXP_B8", span="50K-2M", after="2M")
    write(out, "EXP_B8",
          f"EXP_B8 StackCube, few demos, SAC learner{tag} | Mean ± sample SD | {done} of {total} runs complete",
          groups, refs, header)


def auc_vs_n(groups, refs, png: Path, tag: str, name: str = "EXP_B7", span: str = "50K-1M", after: str = "1M"):
    """Headline figure: student AUC (50K-1M) and final success (512 episodes) against the number of demos."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    names = {"ibrl_soft": "IBRL soft", "e1": "E1 (ours)", "lqbc": "Live Q-filter BC (ours)",
             "noteach": "SAC + demos, no teacher" if name == "EXP_B8" else "TD3 + demos, no teacher"}
    cols = {"ibrl_soft": "#257de0", "e1": "#d63031", "lqbc": "#f2a600", "noteach": "#222222"}
    for ax, key, ttl in ((axes[0], "AUC", f"Student AUC (mean success over evals {span})"),
                         (axes[1], "F512", f"Student success after {after} steps (512 episodes)")):
        for a in names:
            xs, mu, sd = [], [], []
            for gkey, _, _, R in groups:
                arm, n = gkey.split("_d")
                if arm != a or "_" in n:
                    continue
                v = [metrics(*rr)[key] for rr in R.values()]
                v = [x for x in v if x is not None]
                if v:
                    xs.append(int(n)); mu.append(np.mean(v)); sd.append(np.std(v, ddof=1) if len(v) > 1 else 0)
            if xs:
                o = np.argsort(xs)
                xs, mu, sd = np.array(xs)[o], np.array(mu)[o], np.array(sd)[o]
                ax.errorbar(xs, mu, yerr=sd, color=cols[a], marker="o", lw=2, capsize=4,
                            ls="none" if a == "noteach" else "-", label=f"{names[a]} (n=3)")
        ax.set_xticks([10, 20, 25, 50])
        ax.set_xlabel("Number of demos (train the MLP BC teacher and fill the replay)")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    tl = ", ".join(f"{r[0].split(', ')[1].split()[0]}: {r[1]:.3f}" for r in sorted(refs, key=lambda r: int(r[0].split(', ')[1].split()[0])))
    axes[0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.suptitle(f"{name} StackCube{tag} | Mean ± sample SD over 3 seeds | teacher alone success by demos: {tl}", fontsize=10)
    fig.tight_layout()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("b4", b4), ("b5", b5), ("b6", b6), ("b7", b7), ("b8", b8)):
        if which in (name, "all"):
            fn()
