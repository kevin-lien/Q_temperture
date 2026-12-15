"""Run one arm of Experiment 2 (see repro/execution.py). Use scripts/run_exp2.sh.

Learner: the Q-filter agent (two critics). Imitation is off (lambda2 = 0) unless
--imitate is given; then the BC targets are the live teacher's answers, not the fixed
demonstrations. The fixed demonstrations still train the critic in every arm. No S2/S3
acceptance record is required, as for repro.train_teacher; the formal launchers are unchanged.
"""
import argparse
import os

from repro.config import load_config
from repro.execution import ADAPTIVE_MODES, EMA_FORMS, MODES, ActionSelector, LabelBuffer, RecentLabels, load_schedule
from repro.launch_concurrent import compute_processes
from repro.runtime import validate_runtime
from repro.teacher import Teacher
from repro.jsrl import JSRL_MODES, add_jsrl_arguments, jsrl_kwargs


def main():
    parser = argparse.ArgumentParser()
    add_jsrl_arguments(parser)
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
    parser.add_argument('--preload-demos',
                        help='exp5: preload the successful episodes of this demo pickle into the online replay '
                             '(IBRL style) and fit the normaliser on them; needs --no-fixed-demos')
    parser.add_argument('--stop-after-env-steps', type=int,
                        help='Optional episode-aligned early stop budget (e.g. 500000)')
    # Experiment 3 (roadmap/exp3_adaptive.md)
    parser.add_argument('--lazy-teacher', action='store_true',
                        help='random mode: ask the teacher only when it executes (same draws)')
    parser.add_argument('--block-size', type=int, help='k: steps per block (block_random, aeg, block linear)')
    parser.add_argument('--decay-steps', type=int, help='T_d of the linear mode')
    parser.add_argument('--lambda0', type=float, default=0.5)
    parser.add_argument('--lambda-max', type=float, default=0.7)
    parser.add_argument('--lambda-lr', type=float, default=0.03, help='eta')
    parser.add_argument('--price', type=float, default=0.3, help='c_E, in units of the block-advantage SD')
    parser.add_argument('--update-episodes', type=int, default=50, help='U: episodes per lambda update')
    parser.add_argument('--probe-every', type=int, default=5, help='M: every M-th episode is learner-only')
    parser.add_argument('--ema-alpha', type=float, default=0.02)
    parser.add_argument('--p0', type=float, default=0.6)
    parser.add_argument('--ema-form', choices=EMA_FORMS, default='linear')
    parser.add_argument('--teacher-success', type=float, help='s_T for --ema-form teacher')
    parser.add_argument('--imitation-window', type=int, default=50,
                        help='W: with --imitate in an Experiment 3 mode, imitate the teacher steps of the last W episodes')
    # IBRL comparison (roadmap/roadmap_ibrl_compare.md Part B): teacher proposal in the TD target.
    parser.add_argument('--bootstrap', choices=['none', 'hard', 'soft'], default='none',
                        help='IBRL bootstrap: TD target picks the teacher or target-actor action by min-twin target Q')
    parser.add_argument('--boot-temperature', type=float,
                        help='Temperature of --bootstrap soft (default: --temperature)')
    parser.add_argument('--teacher-query-budget', type=int,
                        help='IBRL with a teacher-query budget (roadmap_ibrl_compare_harder.md C3): acting and '
                             'bootstrap answers share it; each answer is paid once per (state, goal) and cached '
                             'per replay row; after the budget the learner acts alone and new rows use the TD3 target')
    parser.add_argument('--segment',
                        help='C4 (roadmap_ibrl_compare_harder.md): decide who executes once per segment of K steps '
                             '(an integer) or of a uniform 1-10 length (mix); modes ema, hard, soft')
    parser.add_argument('--eval-assisted', action='store_true',
                        help='Also evaluate student + teacher: the agent\'s online critic (min twin) picks the larger-Q '
                             'action at every step (same rule for every arm; training unchanged)')
    parser.add_argument('--directory', required=True)
    args = parser.parse_args()
    config = validate_runtime(load_config(args.config))
    if args.mode in JSRL_MODES:
        if (config['environment']['num_envs'] != 1 or args.imitate or args.bootstrap != 'none'
                or args.segment is not None or args.teacher_query_budget is not None or args.eval_assisted):
            parser.error('JSRL needs serial collection, no imitation/bootstrap/segments/query budget/assisted eval')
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
    adaptive = args.mode in ADAPTIVE_MODES
    if (adaptive or args.lazy_teacher) and config['environment']['num_envs'] != 1:
        parser.error('Experiment 3 modes support the serial collector only')
    if args.lazy_teacher and args.mode != 'random':
        parser.error('--lazy-teacher belongs to random mode (the Experiment 3 modes are always lazy)')
    if args.block_size and config['environment']['horizon'] % args.block_size:
        parser.error('--block-size must divide the episode length')
    if args.segment is not None:
        from repro.execution import SEGMENT_MODES, parse_segment
        try:
            parse_segment(args.segment)
        except ValueError:
            parser.error('--segment must be a positive integer or mix')
        if args.mode not in SEGMENT_MODES or args.imitate or args.teacher_query_budget is not None:
            parser.error('--segment belongs to ema, hard and soft without --imitate or a query budget')
        if config['environment']['num_envs'] != 1:
            parser.error('--segment supports the serial collector only')
    teacher = Teacher(args.teacher, config) if needs_teacher else None
    if args.teacher_query_budget is not None:
        if args.teacher_query_budget < 0:
            parser.error('--teacher-query-budget must be nonnegative')
        if args.bootstrap == 'none' or args.mode not in ('hard', 'soft') or args.imitate:
            parser.error('--teacher-query-budget belongs to the IBRL arms (--mode hard/soft with --bootstrap)')
        if not args.no_fixed_demos:
            parser.error('--teacher-query-budget is defined without fixed demonstrations (--no-fixed-demos)')
        from repro.teacher import BudgetedTeacher
        teacher = BudgetedTeacher(teacher, args.teacher_query_budget)
    if args.imitate:
        labels = RecentLabels(args.seed, args.imitation_window) if adaptive else LabelBuffer(args.seed)
    else:
        labels = None
    gamma = config['methods']['qfilter']['target']['gamma']
    selector = ActionSelector(args.mode, teacher, args.seed, args.probability, args.temperature, args.label,
                              labels, load_schedule(args.schedule) if args.schedule else None,
                              lazy=args.lazy_teacher, block_size=args.block_size, decay_steps=args.decay_steps,
                              lambda0=args.lambda0, lambda_max=args.lambda_max, lambda_lr=args.lambda_lr,
                              price=args.price, update_episodes=args.update_episodes, gamma=gamma,
                              probe_every=args.probe_every, ema_alpha=args.ema_alpha, p0=args.p0,
                              ema_form=args.ema_form, teacher_success=args.teacher_success,
                              segment=args.segment, jsrl=jsrl_kwargs(args, config['environment']['horizon']))
    if args.preload_demos is not None:
        if not args.no_fixed_demos:
            parser.error('--preload-demos replaces the fixed demos: add --no-fixed-demos')
        if not os.path.isfile(args.preload_demos):
            parser.error('--preload-demos file does not exist: ' + args.preload_demos)
        if args.teacher_query_budget is not None:
            parser.error('--preload-demos and --teacher-query-budget are not combined')
    if args.no_fixed_demos and config['environment']['num_envs'] != 1:
        parser.error('--no-fixed-demos supports the serial collector only')
    if args.bootstrap != 'none':
        if teacher is None:
            parser.error('--bootstrap needs a teacher (a mode other than learner, or --imitate)')
        if config['environment']['num_envs'] != 1:
            parser.error('--bootstrap supports the serial collector only')
        selector.bootstrap_spec = {'rule': args.bootstrap, 'teacher': teacher,
                                   'temperature': args.boot_temperature or args.temperature,
                                   'cache': args.teacher_query_budget is not None,
                                   'budget': args.teacher_query_budget}
    if args.eval_assisted:
        if teacher is None:
            parser.error('--eval-assisted needs a teacher')
        selector.eval_assist_teacher = getattr(teacher, 'teacher', teacher)  # uncounted, outside any query budget
    from repro.train import run
    run(config, args.config, 'qfilter', args.stage, args.seed, args.directory,
        stop_after=args.stop_after_env_steps,
        selector=selector, use_fixed_demos=not args.no_fixed_demos, preload=args.preload_demos)


if __name__ == '__main__':
    main()
