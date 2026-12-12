"""Train one SPReD-E run whose snapshots become teachers. Use scripts/train_teacher.sh.

Same training code, config and seeds as the pilot stage. This entry point does not
ask for the S2 acceptance record, because the full S2 check depends on files that
exist only on the original machine. Its runs are teacher material, not part of the
paper reproduction; the gates in launch.py and launch_concurrent.py are unchanged.
"""
import argparse
import os

from repro.config import load_config
from repro.launch_concurrent import compute_processes
from repro.runtime import validate_runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=['short', 'pilot'], required=True)
    parser.add_argument('--directory', required=True)
    parser.add_argument('--share-gpu', action='store_true',
                        help='Allow other compute processes on the selected GPU (your own runs on GPU 1)')
    args = parser.parse_args()
    config = validate_runtime(load_config(args.config))
    busy = [] if args.share_gpu else compute_processes(os.environ['SPRED_GPU_UUID'])
    if busy:
        parser.error('This GPU is in use; pick another one or ask first: ' + '; '.join(busy))
    from repro.train import run
    run(config, args.config, 'sprede', args.stage, config['stages'][args.stage]['seeds'][0], args.directory)


if __name__ == '__main__':
    main()
