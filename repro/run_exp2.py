"""Run one arm of Experiment 2 (see repro/execution.py). Use scripts/run_exp2.sh.

Learner: the Q-filter agent (two critics). Imitation is off (lambda2 = 0) unless
--imitate is given; then the BC targets are the live teacher's answers, not the fixed
demonstrations. The fixed demonstrations still train the critic in every arm. No S2/S3
acceptance record is required, as for repro.train_teacher; the formal launchers are unchanged.
"""
import argparse
import os

from repro.config import load_config
from repro.execution import MODES, ActionSelector, LabelBuffer, load_schedule
from repro.launch_concurrent import compute_processes
from repro.runtime import validate_runtime
from repro.teacher import Teacher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/exp2/parallel32.yaml')
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--teacher')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--stage', choices=['short', 'pilot'], default='pilot')
    parser.add_argument('--probability', type=float, default=0.5)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--imitate', action='store_true', help='Q-filtered BC on live teacher answers')
    parser.add_argument('--schedule', help='metrics.jsonl of the finished hard run to copy (yoked mode)')
    parser.add_argument('--label', help='Arm name shown in W&B')
    parser.add_argument('--share-gpu', action='store_true', help='Allow other runs on this GPU (concurrent batch)')
    parser.add_argument('--no-fixed-demos', action='store_true',
                        help='Disable the 20%% fixed demo dataset (normalizer starts at 0; critic uses online replay only)')
    parser.add_argument('--stop-after-env-steps', type=int,
                        help='Optional episode-aligned early stop budget (e.g. 500000)')
    parser.add_argument('--directory', required=True)
    args = parser.parse_args()
    config = validate_runtime(load_config(args.config))
    if (config['methods']['qfilter']['loss']['lambda2'] != 0) != args.imitate:
        parser.error('Use lambda2 = 0 without --imitate and lambda2 > 0 with it')
    if (args.mode == 'yoked') != bool(args.schedule):
        parser.error('--schedule belongs to yoked mode')
    if (args.imitate or args.schedule) and config['environment']['num_envs'] != 1:
        parser.error('--imitate and yoked mode support the serial collector only')
    needs_teacher = args.mode != 'learner' or args.imitate
    if needs_teacher and not args.teacher:
        parser.error('--teacher is required for this mode')
    busy = [] if args.share_gpu else compute_processes(os.environ['SPRED_GPU_UUID'])
    if busy:
        parser.error('This GPU is in use; pick another one or ask first: ' + '; '.join(busy))
    teacher = Teacher(args.teacher, config) if needs_teacher else None
    selector = ActionSelector(args.mode, teacher, args.seed, args.probability, args.temperature, args.label,
                              LabelBuffer(args.seed) if args.imitate else None,
                              load_schedule(args.schedule) if args.schedule else None)
    if args.no_fixed_demos and config['environment']['num_envs'] != 1:
        parser.error('--no-fixed-demos supports the serial collector only')
    from repro.train import run
    run(config, args.config, 'qfilter', args.stage, args.seed, args.directory,
        stop_after=args.stop_after_env_steps,
        selector=selector, use_fixed_demos=not args.no_fixed_demos)


if __name__ == '__main__':
    main()
