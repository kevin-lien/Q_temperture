"""S1 of roadmap_fix200: which update schedule fits the paper's wall-clock (Figure 4)?

Predicts the learner time per 4M env steps for each candidate schedule from measured
per-trigger costs and compares it with the paper's extra time over TD3 (Figure 4,
FetchPickAndPlace, PyTorch author code, same environment loop for every method).

    python -m repro.schedule_cost                       # recorded P1 costs (roadmap/jax_migration_plan.md)
    python -m repro.schedule_cost --bench artifacts/fix200/bench.json   # fresh bench_learners output

A schedule "fits" when its predicted learner time is within a factor 2 of the paper's
extra time; "per-step" schedules are rejected when they are more than 5x off.
"""
import argparse
import json
from pathlib import Path

STEPS = 4_000_000
HORIZON = 50
# PyTorch eager reference, measured on this machine 2026-12-07 (roadmap/jax_migration_plan.md P1).
# rlpd: one G=20 trigger (20 critic rounds + actor + temperature); awac_r: one update.
RECORDED_TORCH_SECONDS = {'rlpd_g20_trigger': 0.134, 'awac_r_update': 0.0159}
PAPER_HOURS = json.loads(Path('docs/paper_table1_fetchpush.json').read_text())[
    'figure4_hours_per_4M_steps_fetchpickandplace']


def candidates(cost):
    per_round_rlpd = cost['rlpd_g20_trigger'] / 20.0
    return {
        'rlpd': {
            '20_per_env_step (official UTD20; current fetchpush.yaml)': STEPS * cost['rlpd_g20_trigger'],
            '1_per_env_step': STEPS * per_round_rlpd,
            '20_per_episode (paper loop, iterations=20)': STEPS / HORIZON * cost['rlpd_g20_trigger'],
            '2_per_episode (paper loop, iterations=2)': STEPS / HORIZON * 2 * per_round_rlpd,
        },
        'awac_r': {
            '1_per_env_step (current fetchpush.yaml)': STEPS * cost['awac_r_update'],
            '2_per_episode (paper loop, iterations=2)': STEPS / HORIZON * 2 * cost['awac_r_update'],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bench', help='bench_learners --torch-reference JSON (overrides recorded costs)')
    parser.add_argument('--out', default='artifacts/fix200/schedule-cost.json')
    args = parser.parse_args()
    cost, source = dict(RECORDED_TORCH_SECONDS), 'recorded roadmap/jax_migration_plan.md P1 (PyTorch eager, this machine)'
    if args.bench:
        results = json.loads(Path(args.bench).read_text())['results']
        cost = {'rlpd_g20_trigger': results['rlpd']['torch_seconds_per_trigger'],
                'awac_r_update': results['awac_r']['torch_seconds_per_trigger']}
        source = args.bench
    report = {'cost_seconds': cost, 'cost_source': source, 'steps': STEPS, 'paper_hours': PAPER_HOURS,
              'methods': {}}
    for method, table in candidates(cost).items():
        paper_extra = PAPER_HOURS[method] - PAPER_HOURS['td3']
        rows = {}
        for name, seconds in table.items():
            hours = seconds / 3600.0
            ratio = hours / paper_extra
            rows[name] = {'predicted_learner_hours': round(hours, 2), 'ratio_to_paper_extra': round(ratio, 2),
                          'verdict': 'fits' if 0.5 <= ratio <= 2.0 else ('rejected' if ratio > 5 or ratio < 0.2
                                                                         else 'weak')}
        report['methods'][method] = {'paper_extra_hours_over_td3': round(paper_extra, 2), 'candidates': rows}
        print(method, '(paper extra over TD3: {:.2f} h)'.format(paper_extra))
        for name, row in rows.items():
            print('   {:<58} {:>8.2f} h  x{:<7} {}'.format(name, row['predicted_learner_hours'],
                                                          row['ratio_to_paper_extra'], row['verdict']))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
