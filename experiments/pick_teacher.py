"""Pick teacher snapshots by measured success (roadmap/roadmap_ibrl_compare_harder.md C1, step H-S5). CPU only.

Reads the teacher-eval.json written by scripts/eval_teachers.sh (100 episodes per snapshot), picks for each
target the snapshot whose success rate is closest to it (ties: the earlier snapshot), copies it to
teachers/<name>.npz and records the choice.

  scripts/train_pickandplace_teacher.sh pick [NAME]          # default targets below
  scripts/train_pickandplace_teacher.sh pick [NAME] --dry-run
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PICKS = 'pickandplace_medium=0.5,pickandplace_weak=0.2'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_picks(text):
    picks = []
    for item in text.split(','):
        name, _, target = item.partition('=')
        if not name.strip() or not target:
            raise ValueError('Expected name=target pairs, got ' + repr(item))
        value = float(target)
        if not 0 <= value <= 1:
            raise ValueError('Targets are success rates in [0, 1]')
        picks.append((name.strip(), value))
    return picks


def choose(rows, target):
    return min(rows, key=lambda r: (abs(r['success_rate'] - target), r['train_env_steps']))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--eval', required=True, help='teacher-eval.json from scripts/eval_teachers.sh')
    parser.add_argument('--picks', default=DEFAULT_PICKS, help='name=target,... (default: %(default)s)')
    parser.add_argument('--teachers-dir', default=str(ROOT / 'teachers'))
    parser.add_argument('--record', default=str(ROOT / 'assets/ibrl_compare/pickandplace/teacher_pick.json'))
    parser.add_argument('--min-episodes', type=int, default=100, help='Refuse evaluations with fewer episodes')
    parser.add_argument('--force', action='store_true', help='Overwrite an existing, different teachers/<name>.npz')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    rows = json.loads(Path(args.eval).read_text())
    if not rows:
        parser.error('No snapshots in ' + args.eval)
    short = [r['snapshot'] for r in rows if r['episodes'] < args.min_episodes]
    if short:
        parser.error('Evaluated with fewer than {} episodes: {}'.format(args.min_episodes, short))
    rows = sorted(rows, key=lambda r: r['train_env_steps'])
    print('{:>9} {:>8} {:>12}  snapshot'.format('step', 'success', 'push needed'))
    for r in rows:
        needed = r.get('success_rate_when_push_needed')
        print('{:>9,} {:>8.2f} {:>12}  {}'.format(r['train_env_steps'], r['success_rate'],
                                                 '-' if needed is None else '{:.2f}'.format(needed), r['snapshot']))

    record = {'evaluation': str(Path(args.eval).resolve()), 'picks': []}
    for name, target in parse_picks(args.picks):
        best = choose(rows, target)
        source, dest = Path(best['snapshot']), Path(args.teachers_dir) / (name + '.npz')
        entry = {'name': name, 'target': target, 'snapshot': str(source), 'sha256': sha256(source),
                 'train_env_steps': best['train_env_steps'], 'success_rate': best['success_rate'],
                 'success_rate_when_push_needed': best.get('success_rate_when_push_needed'),
                 'episodes': best['episodes'], 'teacher': str(dest)}
        record['picks'].append(entry)
        print('{} (target {:.0%}): step {:,}, success {:.0%} -> {}'.format(
            name, target, best['train_env_steps'], best['success_rate'], dest))
        if args.dry_run:
            continue
        if dest.exists() and sha256(dest) != entry['sha256'] and not args.force:
            parser.error('{} exists with other contents; pass --force to replace it'.format(dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    if not args.dry_run:
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        Path(args.record).write_text(json.dumps(record, indent=2) + '\n')
        print('wrote', args.record)


if __name__ == '__main__':
    main()
