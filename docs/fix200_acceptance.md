# fix200 acceptance criteria (frozen 2026-12-07, before any paper-loop run)

Applies to the formal run: 5 seeds x 5 methods x 1M env steps, config
`configs/fetchpush-paperloop-serial.yaml`. Smoothing as `statistics` in the config:
trailing 5-point moving average per seed, then mean and SD (ddof 1) across seeds.
Paper values: `docs/paper_table1_fetchpush.json` and the digitised curves in
`docs/paper_fig1_fetchpush.csv`. `repro/fix200_analyze.py` evaluates these checks.

- **A1 (endpoint):** for each method, |our 1M mean - Table 1 mean| <= max(2 x paper SD, 0.10).
- **A2 (ordering at 1M):** SPReD-E >= RLPD - 0.05; RLPD > Q-filter; Q-filter > TD3; Q-filter > AWAC-r.
- **A3 (curve shape):** first env step where the smoothed mean reaches 0.5:
  SPReD-E in [0.30M, 0.55M]; RLPD in [0.45M, 0.85M] and later than SPReD-E.
  (Digitised paper values: SPReD-E ~0.50M, RLPD ~0.65M.)

The pilot (S4, one seed) is judged only by the diagnostic rule in roadmap/roadmap_fix200.md
(RLPD reaches 0.9 no earlier than 0.3M). If A3 fails for RLPD, go to S5. These
criteria are not loosened after seeing results.
