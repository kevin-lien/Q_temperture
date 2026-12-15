# Exp 3 Comparison — FetchSlide-v2 (32.0% Teacher, No Fixed Demos)

**Date**: 2026-12-13 (Asia/Taipei)  
**Branch / Base Commit**: `dev` (`9b99794`)  
**Artifacts Root**: `/tmp2/ronaldou/Q_temperture/artifacts/exp3-slide-medium`

## Setup
- **Environment**: `FetchSlide-v2` (sparse reward, `horizon=50`, `obs=25`, `ag=3`, `dg=3`, `act=4`, `--no-fixed-demos`).
- **Teacher**: Trained SPReD-E on `FetchSlide-v2` with `Demonstrations/Main/FetchSlide-v2.pkl` (53% demo SR, `configs/fetchslide.yaml`); selected verified **32.0%** snapshot (`step=1,300,000`, 100-ep eval: `0.320` SR, `0.306` when push needed, `0.98` moved) → `teachers/slide_medium.npz`.
- **Clean 5-Arm Comparison**: All 5 arms share the exact same `TD3` twin-critic `256×256` student, HER (`final`, 1:1), Welford normalizer starting from 0, shared S1 eval bank (`repro/eval-bank-slide.json`), seeds `0–4`, and `1,000,000` env steps (`25` runs total, `K=8` on GPU 1):
  - `E1`: EMA linear `p0=0.6` (`probe_every=5`, `ema_alpha=0.02`, `configs/exp2/serial-slide.yaml`)
  - `BC`: Live Q-filter BC `[1:1]` (`λ1 = λ2 = 1.0`, `configs/exp2/serial-slide-imitate-eq.yaml`)
  - `R50`: Random 50% (`--lazy-teacher --probability 0.5`)
  - `JSC`: JSRL-Curriculum (training returns)
  - `IS`: Soft IBRL (`T=0.2`, `--bootstrap soft`)

## Results (25/25 Completed, 5 seeds `0–4`, mean ± sample SD)

![FetchSlide-v2 5-Arm Comparison](../assets/exp3_fetchslide/fig_exp3_fetchslide_1m.png)

| Arm | Final (`1M`) | Last-5 Mean | Curve Avg | Teacher Queries | Mean Teacher Frac | Online SR (last 20%) | Per-seed Last-5 (`s0..s4`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **`BC` (Live Q-filter BC `[1:1]`)** | **`0.352 ± 0.145`** | `0.294 ± 0.053` | **`0.143 ± 0.036`** | `1,000k` | `0.000` | `0.252` | `[0.320, 0.224, 0.352, 0.256, 0.320]` |
| **`E1` (EMA linear `p0=0.6`)** | `0.312 ± 0.131` | **`0.328 ± 0.070`** | `0.126 ± 0.026` | `428k` | `0.428` | `0.303` | `[0.328, 0.272, 0.432, 0.352, 0.256]` |
| **`JSC` (JSRL-Curriculum)** | `0.304 ± 0.083` | `0.314 ± 0.097` | `0.081 ± 0.018` | **`62k`** | `0.062` | `0.223` | `[0.392, 0.192, 0.432, 0.272, 0.280]` |
| **`IS` (Soft IBRL `T=0.2`)** | `0.312 ± 0.128` | `0.298 ± 0.076` | `0.105 ± 0.031` | `1,000k` | `0.423` | **`0.316`** | `[0.336, 0.216, 0.408, 0.280, 0.248]` |
| **`R50` (Random 50%)** | `0.264 ± 0.054` | `0.258 ± 0.033` | `0.114 ± 0.021` | `500k` | `0.500` | `0.282` | `[0.232, 0.272, 0.272, 0.296, 0.216]` |

## Key Takeaways
1. **`BC` (`Live Q-filter BC [1:1]`) leads in learning speed (Curve Avg `0.143`) and endpoint (`0.352`)** with `0%` teacher execution, rising noticeably earlier than all execution-based methods (`~300k–600k`) before all top methods converge around `~0.30–0.35` by `1M`.
2. **`E1` leads in smoothed endpoint (`Last-5 = 0.328`) and beats Soft IBRL (`IS`) on both `Curve Avg` (`+2.1 pp`) and `Last-5` (`+3.0 pp`)** while using **57% fewer teacher queries** (`428k` vs `1,000k`).
3. **`JSC` (JSRL-Curriculum) is remarkably query-efficient**: reaches `Last-5 = 0.314` (2nd place) using only **`62k` teacher queries** (16× fewer than `BC`/`IS`, 7× fewer than `E1`), though its slow start gives the lowest curve average (`0.081`).
4. **`R50` (Random 50%) trails in final performance (`Last-5 = 0.258`)**: keeping 50% fixed execution from a 32% teacher caps late improvement compared to adaptive methods (`E1`, `JSC`, `IS`, `BC`).
5. **All 5 arms are still climbing at `1M` steps** (FetchSlide in the SPReD paper takes `2–5M` steps to approach `~0.55–0.60`), so extending to `2M` would separate final ceilings even further if needed.
