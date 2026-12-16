# exp5 demo-count: StackCube, N expert demos train the MLP BC teacher and sit in the replay

**NOT FINISHED (pilot): seeds [0], 3M env steps.** Roadmap: `roadmap/exp5_demo_count.md`. A single seed gives no verdict (roadmap section 6).

Symbols: x_k = student-alone eval success at evaluation k (128 episodes, episode end); Avg = mean_k x_k; L5 = mean of the last 5 x_k; T_θ = first step where the trailing-5 mean of x_k ≥ θ (never reached → counted as 3.00M, marked *); Δ = Avg(arm) − Avg(IBRL soft) (same seed); N^T = teacher-executed env steps; SR(μ_N) = teacher's own end success (512 eps).

| N | SR(μ_N) | Arm | Avg | L5 | T_0.5 (M) | T_0.6 (M) | T_0.9 (M) | Δ vs IBRL | N^T (M) |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 0.240 | IBRL soft | 0.804 | 0.931 | 0.50 | 0.55 | 0.90 | — | 1.92 |
| 100 | 0.240 | E1 (ours) | 0.524 | 0.797 | 1.25 | 1.30 | 3.00* | -0.280 | 1.06 |
| 100 | 0.240 | Live Q-filter BC | 0.427 | 0.808 | 2.00 | 2.15 | 3.00* | -0.377 | 0.00 |
| 100 | 0.240 | TD3, no teacher | 0.000 | 0.000 | 3.00* | 3.00* | 3.00* | -0.804 | 0.00 |
| 75 | 0.150 | IBRL soft | 0.814 | 0.955 | 0.55 | 0.60 | 0.95 | — | 1.85 |
| 75 | 0.150 | E1 (ours) | 0.541 | 0.778 | 1.05 | 1.15 | 3.00* | -0.273 | 1.02 |
| 75 | 0.150 | Live Q-filter BC | 0.268 | 0.623 | 2.70 | 3.00 | 3.00* | -0.547 | 0.00 |
| 75 | 0.150 | TD3, no teacher | 0.000 | 0.000 | 3.00* | 3.00* | 3.00* | -0.814 | 0.00 |
| 50 | 0.066 | IBRL soft | 0.736 | 0.909 | 0.70 | 0.75 | 1.40 | — | 1.81 |
| 50 | 0.066 | E1 (ours) | 0.107 | 0.500 | 3.00 | 3.00* | 3.00* | -0.629 | 1.38 |
| 50 | 0.066 | Live Q-filter BC | 0.025 | 0.022 | 3.00* | 3.00* | 3.00* | -0.711 | 0.00 |
| 50 | 0.066 | TD3, no teacher | 0.000 | 0.000 | 3.00* | 3.00* | 3.00* | -0.736 | 0.00 |
| 25 | 0.010 | IBRL soft | 0.492 | 0.863 | 1.50 | 1.60 | 2.45 | — | 1.53 |
| 25 | 0.010 | E1 (ours) | 0.000 | 0.000 | 3.00* | 3.00* | 3.00* | -0.492 | 1.44 |
| 25 | 0.010 | Live Q-filter BC | 0.001 | 0.002 | 3.00* | 3.00* | 3.00* | -0.490 | 0.00 |
| 25 | 0.010 | TD3, no teacher | 0.000 | 0.000 | 3.00* | 3.00* | 3.00* | -0.492 | 0.00 |
| 10 | 0.000 | IBRL soft | 0.000 | 0.000 | 3.00* | 3.00* | 3.00* | — | 1.50 |
| 10 | 0.000 | E1 (ours) | 0.000 | 0.000 | 3.00* | 3.00* | 3.00* | +0.000 | 1.44 |
| 10 | 0.000 | Live Q-filter BC | 0.000 | 0.000 | 3.00* | 3.00* | 3.00* | +0.000 | 0.00 |
| 10 | 0.000 | TD3, no teacher | 0.000 | 0.000 | 3.00* | 3.00* | 3.00* | +0.000 | 0.00 |
