"""roadmap_fix300 S1: check a config against the pre-registered fair-comparison protocol.

    python -m repro.audit_fairness --config configs/fetchpush-fair-serial.yaml
    python -m repro.audit_fairness --config configs/fetchpush-fair.yaml --config configs/fetchpush-fair-serial.yaml

The expected values below are roadmap/roadmap_fix300.md section 2, written down BEFORE any fix300 run
(rule F6). They are not tuned to match the paper's curves. Each entry records its source level:
  L1 = SPReD paper (docs/spred2509.15981v2.txt), L2 = the method's own paper / official code,
  L3 = fairness rule of roadmap/roadmap_fix300.md section 1, A = author code (third_party/spred_author/Standard_test.py, SPReD.py).
Writes artifacts/fix300/fairness-audit.json (or --out) and exits 1 on any failure.
"""
import argparse
import json
from pathlib import Path

from repro.config import METHODS, expected_counters, file_hash, load_config

L1, L2, L3, A = 'L1 SPReD paper', 'L2 method paper/official code', 'L3 fairness rule', 'A author code'

# (method, dotted path under methods.<method>, expected value, source level, evidence)
PINNED = [
    # RLPD: SPReD paper first, then RLPD paper / official Adroit command (closest domain: binary sparse manipulation)
    ('rlpd', 'network.num_critics', 10, L1, 'paper l.1011 "RLPD (also 10 critics)"; rlpd_config num_qs=10'),
    ('rlpd', 'network.critic_layer_norm', True, L1, 'paper l.114-115 ensemble critics with Layer normalisation'),
    ('rlpd', 'sampling.online', 128, L1, 'paper l.114-115 symmetric sampling; RLPD Alg.1 N/2 + N/2'),
    ('rlpd', 'sampling.demo', 128, L1, 'paper l.114-115 symmetric sampling; RLPD Alg.1 N/2 + N/2'),
    ('rlpd', 'demo.initialize_normalizer', True, L1, 'paper l.387 input normalisation; l.1044 demo-initialised'),
    ('rlpd', 'network.actor_hidden_dims', [256, 256, 256], L2, 'RLPD README Adroit hidden_dims=(256, 256, 256)'),
    ('rlpd', 'network.critic_hidden_dims', [256, 256, 256], L2, 'RLPD README Adroit hidden_dims=(256, 256, 256)'),
    ('rlpd', 'target.entropy_backup', False, L2, 'RLPD README Adroit backup_entropy=False'),
    ('rlpd', 'target.subset_size', 2, L2, 'rlpd_config num_min_qs=2 (Adroit keeps default)'),
    ('rlpd', 'target.gamma', 0.99, L2, 'td_config discount=0.99'),
    ('rlpd', 'target.tau', 0.005, L2, 'td_config tau=0.005'),
    ('rlpd', 'optimizer.actor_lr', 0.0003, L2, 'td_config actor_lr=3e-4'),
    ('rlpd', 'optimizer.critic_lr', 0.0003, L2, 'td_config critic_lr=3e-4'),
    ('rlpd', 'optimizer.temperature_lr', 0.0003, L2, 'sac_config temp_lr=3e-4'),
    ('rlpd', 'loss.initial_entropy_temperature', 1.0, L2, 'sac_config init_temperature=1.0'),
    ('rlpd', 'loss.target_entropy', -2.0, L2, 'RLPD target entropy -|A|/2, |A|=4'),
    ('rlpd', 'exploration.random_warmup', True, L2, 'RLPD README --start_training 5000'),
    ('rlpd', 'exploration.random_warmup_env_steps', 5000, L2, 'RLPD README --start_training 5000'),
    ('rlpd', 'schedule.offline_actor_pretrain_updates', 0, L2, 'RLPD "without doing any pre-training"'),
    ('rlpd', 'schedule.offline_critic_pretrain_updates', 0, L2, 'RLPD "without doing any pre-training"'),
    ('rlpd', 'schedule.critic_rounds_per_trigger', 20, L2, 'RLPD G=20 gradient steps per update'),
    ('rlpd', 'schedule.actor_every_critic_rounds', 20, L2, 'RLPD sac_learner: one actor step per G critic steps'),
    ('rlpd', 'schedule.mode', 'episode_end', L1,
     'Fig.4 timing rules out G=20 per env step (x66); per episode fits (x1.32), repro/schedule_cost.py'),
    # AWAC-r
    ('awac_r', 'schedule.offline_actor_pretrain_updates', 0, L1, 'paper l.390 AWAC-r without pretraining'),
    ('awac_r', 'schedule.offline_critic_pretrain_updates', 0, L1, 'paper l.390 AWAC-r without pretraining'),
    ('awac_r', 'demo.resample_every_update', True, L1, 'paper l.390 keeping resampling demonstrations'),
    ('awac_r', 'demo.initialize_normalizer', True, L1, 'paper l.1044 demo-initialised normaliser'),
    ('awac_r', 'schedule.mode', 'episode_end', L1, 'Fig.4 timing: 2 per episode fits (x1.41)'),
    ('awac_r', 'schedule.critic_rounds_per_trigger', 2, L1, 'Fig.4 timing: 2 per episode fits (x1.41)'),
    ('awac_r', 'target.gamma', 0.99, L2, 'AWAC official'),
    ('awac_r', 'optimizer.actor_lr', 0.0003, L2, 'AWAC official'),
    ('awac_r', 'loss.beta', 0.3, L2, 'AWAC official (G03: FetchPush value unknown)'),
    # TD3 family (SPReD paper appendix l.1027-1033 + author loop third_party/spred_author/Standard_test.py:175-178)
    *[(m, k, v, src, ev) for m in ('td3', 'qfilter', 'sprede') for k, v, src, ev in [
        ('network.actor_hidden_dims', [256, 256], L1, 'paper l.1031-1032 two hidden layers of 256'),
        ('network.critic_hidden_dims', [256, 256], L1, 'paper l.1031-1032 two hidden layers of 256'),
        ('optimizer.actor_lr', 0.001, L1, 'paper l.1033 Adam 1e-3'),
        ('optimizer.critic_lr', 0.001, L1, 'paper l.1033 Adam 1e-3'),
        ('target.gamma', 0.98, L1, 'paper l.1029 gamma 0.98'),
        ('sampling.online', 1024, L1, 'paper l.1028 NR=1024'),
        ('schedule.mode', 'episode_end', A, 'third_party/spred_author/Standard_test.py:175-178 train once per episode'),
        ('schedule.critic_rounds_per_trigger', 2, A, 'third_party/spred_author/Standard_test.py:175-178 iterations=2'),
        ('exploration.random_warmup', False, A, 'author loop has no random warmup')]],
    ('td3', 'network.num_critics', 2, L1, 'paper l.380 TD3 (2 critics)'),
    ('td3', 'demo.enabled', False, L1, 'paper l.380 TD3 operates without demonstration utilisation'),
    ('td3', 'sampling.demo', 0, L1, 'paper l.380 TD3 operates without demonstration utilisation'),
    ('qfilter', 'network.num_critics', 2, L1, 'paper l.383-384 point Q-value estimates'),
    ('qfilter', 'sampling.demo', 128, L1, 'paper l.1028 ND=128'),
    ('qfilter', 'loss.lambda1', 0.001, L1, 'paper l.1029 lambda1=1e-3'),
    ('qfilter', 'loss.lambda2', 0.0078125, L1, 'paper l.1030 lambda2=1/128'),
    ('sprede', 'network.num_critics', 10, L1, 'paper l.1052 10 critics'),
    ('sprede', 'sampling.demo', 128, L1, 'paper l.1028 ND=128'),
    ('sprede', 'loss.lambda1', 0.001, L1, 'paper l.1029 lambda1=1e-3'),
    ('sprede', 'loss.lambda2', 0.0078125, L1, 'paper l.1030 lambda2=1/128'),
    ('sprede', 'loss.alpha', 10.0, L1, 'paper l.1035 alpha=10'),
]

# F1: task protocol pinned for every method (shared blocks, never per-method)
SHARED = [
    ('environment.id', 'FetchPush-v2', L1), ('environment.reward_type', 'sparse', L1),
    ('environment.horizon', 50, L1), ('demonstrations.inferred_episodes', 100, L1),
    ('demonstrations.pretraining_updates', 0, L3),
    ('shared.replay.her.strategy', 'final', L1), ('shared.replay.her.relabels_per_original_transition', 1, L1),
    ('shared.replay.capacity_rows', 1000000, L3),
    ('shared.normalizer.observation_clip', 200.0, L1), ('shared.normalizer.normalized_clip', 5.0, L1),
    ('shared.normalizer.epsilon', 1e-06, L1), ('shared.normalizer.algorithm', 'welford', L1),
    ('evaluation.episodes', 25, L1), ('evaluation.exploration_noise', False, L1),
    ('evaluation.every_env_steps', 5000, L3), ('evaluation.bank_scope', 'per_training_seed_shared_across_methods', L3),
    ('stages.formal.seeds', [0, 1, 2, 3, 4], L3), ('stages.formal.max_env_steps', 1000000, L1),
]
TASK_KEYS = ('environment', 'demonstrations', 'evaluation', 'replay', 'her', 'normalizer', 'stages')
SHARED_TRIGGER = {'mode': 'episode_end', 'warmup_unit': 'replay_rows_including_her',
                  'warmup_threshold': 10240, 'warmup_comparison': 'gt'}


def get(tree, path):
    for key in path.split('.'):
        tree = tree[key]
    return tree


def audit(path):
    config = load_config(path)
    checks = []

    def check(name, ok, level, detail):
        checks.append({'check': name, 'status': 'PASS' if ok else 'FAIL', 'level': level, 'detail': detail})

    for method, key, want, level, evidence in PINNED:
        try:
            have = get(config['methods'][method], key)
        except KeyError:
            have = '<missing>'
        check('{}.{}'.format(method, key), have == want, level,
              {'expected': want, 'actual': have, 'evidence': evidence})
    for key, want, level in SHARED:
        have = get(config, key)
        check('shared ' + key, have == want, level, {'expected': want, 'actual': have})
    for method in METHODS:
        block = config['methods'][method]
        overrides = sorted(k for k in block if k in TASK_KEYS)
        check('F1 no per-method task override: ' + method, not overrides, L3, {'overrides': overrides})
        trigger = {k: block['schedule'][k] for k in SHARED_TRIGGER}
        check('F2 shared update trigger: ' + method, trigger == SHARED_TRIGGER, L3, {'actual': trigger})
        demo = block['demo']
        uses = method != 'td3'
        check('F4 demo use: ' + method, demo['enabled'] == uses and demo['initialize_normalizer'] == uses, L1,
              {'enabled': demo['enabled'], 'initialize_normalizer': demo['initialize_normalizer']})

    # F5: update counts per 1M steps and the Fig. 4 timing check (repro/schedule_cost.py)
    budget = config['stages']['formal']['max_env_steps']
    counters = {m: expected_counters(config, m, budget) for m in METHODS}
    cost_file = Path('artifacts/fix200/schedule-cost.json')
    timing = {}
    if cost_file.exists():
        cost = json.loads(cost_file.read_text())
        per_trigger = {'rlpd': cost['cost_seconds']['rlpd_g20_trigger'] / 20,
                       'awac_r': cost['cost_seconds']['awac_r_update']}
        for method, seconds in per_trigger.items():
            hours = counters[method]['critic_update_rounds'] * seconds * cost['steps'] / budget / 3600
            extra = cost['methods'][method]['paper_extra_hours_over_td3']
            ratio = hours / extra
            timing[method] = {'predicted_learner_hours_per_4M': round(hours, 2),
                              'paper_extra_hours_over_td3': extra, 'ratio': round(ratio, 2)}
            check('F5 Fig.4 timing: ' + method, 0.5 <= ratio <= 2.0, L1, timing[method])
    else:
        check('F5 Fig.4 timing evidence present', False, L1, {'missing': str(cost_file)})

    status = 'PASS' if all(c['status'] == 'PASS' for c in checks) else 'FAIL'
    return {'config': str(path), 'config_sha256': file_hash(path), 'version': config['experiment']['version'],
            'status': status, 'n_checks': len(checks),
            'failures': [c for c in checks if c['status'] == 'FAIL'], 'checks': checks,
            'update_counts_per_1M': {m: {k: v for k, v in c.items() if k != 'note'} for m, c in counters.items()},
            'fig4_timing': timing,
            'protocol': 'roadmap/roadmap_fix300.md sections 1-2 (pre-registered; not tuned on results)'}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', action='append', required=True)
    parser.add_argument('--out', default='artifacts/fix300/fairness-audit.json')
    args = parser.parse_args()
    reports = [audit(path) for path in args.config]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'status': 'PASS' if all(r['status'] == 'PASS' for r in reports) else 'FAIL',
                               'reports': reports}, indent=2) + '\n')
    for r in reports:
        print('{}: {} ({} checks) {}'.format(r['config'], r['status'], r['n_checks'], r['version']))
        for failure in r['failures']:
            print('  FAIL', failure['check'], json.dumps(failure['detail'])[:200])
        print('  updates per 1M:', {m: (c['critic_update_rounds'], c['actor_updates'])
                                    for m, c in r['update_counts_per_1M'].items()})
        print('  Fig.4 timing ratio:', {m: t['ratio'] for m, t in r['fig4_timing'].items()})
    print('wrote', out)
    if any(r['status'] != 'PASS' for r in reports):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
