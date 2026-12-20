# EXP_J1 results

AUC = mean eval success over all evals; last-5 = mean of the last 5 evals. local = this machine (seeds 1, 2); exp_001 = repo curves from other machines (seeds 0–3).

| teacher | source | arm | done | AUC mean | AUC per seed | last-5 mean | last-5 per seed | teacher steps (M) | mean BC weight |
|---|---|---|---|---|---|---|---|---|---|
| n50 | local | A: roll-in soft LQBC (JSRL prefix + soft LQBC) | 2/2 | 0.754 ± 0.017 | 0.742, 0.766 | 0.930 ± 0.004 | 0.927, 0.933 | 0.31 | 0.22 |
| n50 | local | B': Q-handover + LCB soft LQBC | 2/2 | 0.691 ± 0.087 | 0.630, 0.752 | 0.933 ± 0.009 | 0.927, 0.939 | 0.21 | 0.16 |
| n50 | local | soft LQBC (T 0.3) | 2/2 | 0.230 ± 0.316 | 0.454, 0.007 | 0.436 ± 0.586 | 0.850, 0.022 | 0.00 | 0.31 |
| n50 | exp_001 | JSRL | 4/4 | 0.664 ± 0.069 | 0.711, 0.617, 0.735, 0.595 | 0.915 ± 0.018 | 0.927, 0.933, 0.909, 0.892 | 0.39 | — |
| n50 | exp_001 | E1 | 4/4 | 0.000 ± 0.000 | 0.000, 0.000, 0.000, 0.000 | 0.000 ± 0.000 | 0.000, 0.000, 0.000, 0.000 | 1.44 | — |
| n50 | exp_001 | TGRL | 4/4 | 0.018 ± 0.004 | 0.021, 0.018, 0.013, 0.020 | 0.020 ± 0.028 | 0.006, 0.062, 0.002, 0.011 | 0.00 | — |
| n75 | local | A: roll-in soft LQBC (JSRL prefix + soft LQBC) | 2/2 | 0.791 ± 0.046 | 0.759, 0.824 | 0.934 ± 0.002 | 0.936, 0.933 | 0.28 | 0.22 |
| n75 | local | B': Q-handover + LCB soft LQBC | 2/2 | 0.786 ± 0.024 | 0.769, 0.802 | 0.920 ± 0.020 | 0.906, 0.934 | 0.21 | 0.13 |
| n75 | local | JSRL | 2/2 | 0.770 ± 0.046 | 0.738, 0.803 | 0.915 ± 0.008 | 0.909, 0.920 | 0.29 | — |
| n75 | exp_001 | soft LQBC (T 0.3) | 4/4 | 0.689 ± 0.048 | 0.705, 0.687, 0.739, 0.625 | 0.930 ± 0.016 | 0.945, 0.909, 0.939, 0.927 | 0.00 | 0.25 |
| n75 | exp_001 | hard LQBC | 4/4 | 0.406 ± 0.286 | 0.679, 0.461, 0.004, 0.481 | 0.682 ± 0.455 | 0.908, 0.891, 0.000, 0.930 | 0.00 | 0.28 |
| n75 | exp_001 | SAC (no teacher) | 4/4 | 0.000 ± 0.000 | 0.000, 0.000, 0.000, 0.000 | 0.000 ± 0.000 | 0.000, 0.000, 0.000, 0.000 | 0.00 | — |

## Pre-registered comparisons (roadmap: diff ≥ 0.03 and ahead in both seeds 1, 2)

| teacher | ours | vs | AUC | last-5 | note |
|---|---|---|---|---|---|
| n50 | A: roll-in soft LQBC (JSRL prefix + soft LQBC) | JSRL (exp_001) | **wins** (+0.078) | tie (+0.009) | indicative: JSRL from another machine |
| n50 | A: roll-in soft LQBC (JSRL prefix + soft LQBC) | soft LQBC (T 0.3) (local) | **wins** (+0.524) | **wins** (+0.494) |  |
| n50 | B': Q-handover + LCB soft LQBC | JSRL (exp_001) | tie (+0.015) | tie (+0.012) | indicative: JSRL from another machine |
| n50 | B': Q-handover + LCB soft LQBC | soft LQBC (T 0.3) (local) | **wins** (+0.461) | **wins** (+0.497) |  |
| n75 | A: roll-in soft LQBC (JSRL prefix + soft LQBC) | JSRL (local) | tie (+0.021) | tie (+0.020) |  |
| n75 | A: roll-in soft LQBC (JSRL prefix + soft LQBC) | soft LQBC (T 0.3) (exp_001) | **wins** (+0.078) | tie (+0.010) | indicative: exp6 anchor, other machine |
| n75 | B': Q-handover + LCB soft LQBC | JSRL (local) | tie (+0.015) | tie (+0.005) |  |
| n75 | B': Q-handover + LCB soft LQBC | soft LQBC (T 0.3) (exp_001) | **wins** (+0.072) | tie (-0.004) | indicative: exp6 anchor, other machine |

## Adaptivity (user hypothesis): uses the better teacher (n75) more than n50, in both seeds

| arm | teacher steps n50 → n75 (M, per seed) | mean BC weight n50 → n75 (per seed) | adapts? |
|---|---|---|---|
| A: roll-in soft LQBC (JSRL prefix + soft LQBC) | 0.24 → 0.38; 0.38 → 0.18 | 0.23 → 0.25; 0.22 → 0.19 | no |
| B': Q-handover + LCB soft LQBC | 0.19 → 0.20; 0.24 → 0.22 | 0.17 → 0.13; 0.16 → 0.13 | no |

exp_001 JSRL teacher steps for reference: n50 0.39M, n75 0.33M (4 seeds, other machine).
