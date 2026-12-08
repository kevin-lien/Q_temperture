"""roadmap_fix200 config edits, kept as a library for repro.make_fix300_configs.

The fix200 derived configs (fetchpush-paperloop*.yaml, fix200-s5/*, fetchpush-rlpd-utd20*.yaml) were
removed on 2026-12-08: the paper loop lives on unchanged in configs/fetchpush-fair*.yaml (only the
version differs), and the S5 / UTD-20 variants were never run and fail the fix300 fairness audit.
They can be recovered from git history. Generate configs with:

    python -m repro.make_fix300_configs

Evidence for the paper loop: repro/schedule_cost.py (paper Fig. 4 timing) and
third_party/spred_author/Standard_test.py:175-178 (agent.train(iterations=k) once per episode).
"""
from pathlib import Path

BASE = Path('configs/fetchpush.yaml')


def recording_overhead(c):
    """S3: recording only (no algorithm change)."""
    c['recording']['checkpoint']['every_env_steps'] = 50000
    c['recording']['log_every_env_steps'] = 1000


def paper_loop(c):
    """S2: RLPD and AWAC-r update in the shared author episode loop, like the other methods."""
    shared = {'mode': 'episode_end', 'warmup_unit': 'replay_rows_including_her',
              'warmup_threshold': 10240, 'warmup_comparison': 'gt'}
    c['methods']['rlpd']['schedule'].update(shared, critic_rounds_per_trigger=20, actor_every_critic_rounds=20,
                                           temperature_every='actor_update', target_every='critic_update')
    c['methods']['awac_r']['schedule'].update(shared, critic_rounds_per_trigger=2, actor_every_critic_rounds=1,
                                             target_every='critic_update')


if __name__ == '__main__':
    raise SystemExit('The fix200 configs were retired; use: python -m repro.make_fix300_configs')
