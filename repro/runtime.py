"""Runtime invariants and reproducible process state (no credentials in manifests)."""
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess

import numpy as np
import torch

from repro.config import ConfigError, file_hash, leaves, require


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def append_json(path, value):
    line = json.dumps(value, ensure_ascii=False, allow_nan=False)
    with Path(path).open('a') as stream:
        stream.write(line + '\n')


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


@contextlib.contextmanager
def isolated_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def seed_all(seed, config):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Lazy: queued until a PyTorch CUDA context exists, so JAX workers never create one.
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = config['execution']['cudnn_benchmark']
    torch.use_deterministic_algorithms(config['execution']['deterministic_torch_algorithms'])
    # Thread count changes throughput, not the declared algorithm. Avoid using every
    # laboratory CPU for the small per-step networks. Persist in the run manifest.
    torch.set_num_threads(int(os.environ.get('SPRED_TORCH_THREADS', '1')))


def validate_runtime(config):
    """Reject unsupported semantics instead of accepting ineffective YAML changes.

    Numeric algorithm parameters remain in the task YAML. The contract records
    implemented categorical choices; changing one requires an explicit implementation.
    """
    contract = json.loads((Path(__file__).parent/'runtime-contract.json').read_text())
    actual = dict(leaves(config))
    known, optional = set(contract['__known_leaf_paths__']), set(contract.get('__optional_leaf_paths__', []))
    require(known <= set(actual) <= known | optional, 'Unknown/missing YAML field (possible typo)')
    for path, expected in contract.items():
        if path.startswith('__'):
            continue
        if isinstance(expected, dict) and 'one_of' in expected:
            # Implemented alternatives (e.g. RLPD/AWAC-r per-step or paper-loop episode schedule).
            if path not in actual and expected.get('optional'):
                continue
            require(actual.get(path) in expected['one_of'], 'Unsupported runtime setting: ' + path)
            continue
        require(actual.get(path) == expected, 'Unsupported runtime setting: ' + path)
    log_every = config['recording'].get('log_every_env_steps', config['environment']['horizon'])
    require(type(log_every) is int and log_every > 0 and log_every % config['environment']['horizon'] == 0,
            'recording.log_every_env_steps must be a positive multiple of the horizon')
    require(bool(re.fullmatch(r'[A-Za-z0-9_.-]+', config['experiment']['version'])), 'Unsafe experiment version')
    require(config['shared']['replay']['capacity_rows'] >= 1024, 'Replay capacity too small')
    require(config['shared']['normalizer']['epsilon'] > 0, 'Normalizer epsilon must be positive')
    require(config['recording']['terminal_interval_seconds'] > 0, 'Terminal heartbeat interval must be positive')
    for interval in (config['evaluation']['every_env_steps'], config['recording']['checkpoint']['every_env_steps']):
        require(interval > 0 and interval % config['environment']['horizon'] == 0,
                'Evaluation/checkpoint intervals must be positive complete episodes')
    for stage in config['stages'].values():
        require(stage['max_env_steps'] % config['environment']['horizon'] == 0,
                'Step budgets must end at a complete episode boundary')
    for stage, steps in config['recording']['diagnostic_video_env_steps'].items():
        require(stage in config['stages'], 'Unknown diagnostic video stage')
        require(all(isinstance(step,int) and 0 < step <= config['stages'][stage]['max_env_steps']
                    and (step % config['evaluation']['every_env_steps'] == 0 or
                         step == config['stages'][stage]['max_env_steps']) for step in steps),
                'Diagnostic videos must use existing evaluation points, not add training interactions')
    for name, p in config['methods'].items():
        require(0 < p['target']['tau'] <= 1 and 0 <= p['target']['gamma'] <= 1, 'Invalid target parameters')
        require(p['target']['subset_size'] == 2, 'This comparison uses two target critics')
        require(p['optimizer']['adam_epsilon'] > 0, 'Invalid Adam epsilon')
        if name in ('sprede', 'td3', 'qfilter'):
            require(len(p['network']['actor_hidden_dims']) == len(p['network']['critic_hidden_dims']) == 2,
                    'Author deterministic networks have exactly two hidden layers')
            require(p['target']['noise_std'] >= 0 and p['target']['noise_clip'] >= 0, 'Invalid target noise')
            require(p['exploration']['sigma'] >= 0, 'Invalid exploration noise')
        if name == 'awac_r':
            # k full rounds per trigger: k=1 per env step (official), k=2 per episode (paper loop).
            require(p['schedule']['critic_rounds_per_trigger'] >= 1 and p['schedule']['actor_every_critic_rounds'] == 1,
                    'AWAC implementation updates actor and critic together in every round')
            require(p['loss']['beta'] > 0, 'AWAC beta must be positive')
        if name == 'sprede':
            require(p['loss']['alpha'] >= 0, 'SPReD uncertainty scale must be nonnegative')
        if name == 'qfilter' and 'filter_start_env_steps' in p['loss']:
            start = p['loss']['filter_start_env_steps']
            require(type(start) is int and start >= 0,
                    'methods.qfilter.loss.filter_start_env_steps must be a nonnegative integer')
        if name == 'rlpd':
            require(p['network']['layer_norm_epsilon'] > 0, 'Invalid LayerNorm epsilon')
            require(p['loss']['initial_entropy_temperature'] > 0, 'Invalid entropy temperature')
    return config


def implementation_manifest(root):
    root = Path(root)
    # Bind exact continuation to everything executed by a training worker.
    # Audit/plot/test tools get their own snapshots; editing a report cannot alter
    # actions or gradients and must not invalidate an otherwise exact checkpoint.
    modules = ('__init__','checkpoint','config','data','env','evaluate','execution','jsrl','launch','logging',
               'launch_concurrent','normalizer','parallel_train','progress','replay','runtime','teacher','train','vector_env')
    paths = [root/'repro'/(module+'.py') for module in modules]
    paths += list((root/'repro/agents').glob('*.py'))
    paths += [root/'scripts/train.sh', root/'SPReD.py', root/'repro/runtime-contract.json',
              root/'repro/requirements.lock.txt']
    hashes = {str(p.relative_to(root)): file_hash(p) for p in sorted(paths)}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {'scope':'training_runtime_v4_jax_learners', 'sha256': digest, 'files': hashes}


# EGL enumerates physical GPUs independently of CUDA_VISIBLE_DEVICES. Each pair was
# verified with repro.checks.egl_identity (EGL persistent UUID == physical GPU UUID).
VERIFIED_EGL_DEVICE = {'GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e': '1',   # physical GPU 1 (S0 default)
                       'GPU-e210c744-ce0f-b76f-fb00-ef838c014d81': '0',   # physical GPU 0 (concurrent runs)
                       'GPU-0fee4c4c-dea8-25a9-a32b-6399cc695bc9': '0',   # RLLab 1007 physical GPU 0 (verified via egl_identity)
                       'GPU-47502714-7697-fd8b-5049-e1d212ef36a7': '1'}   # RLLab 1007 physical GPU 1 (verified via egl_identity)

JAX_ENVIRONMENT = {'XLA_PYTHON_CLIENT_PREALLOCATE': 'false', 'XLA_FLAGS': '--xla_gpu_deterministic_ops=true'}


def gpu_manifest(backend='torch', rendering=True):
    """Verify the locked runtime and the single selected GPU for a learner backend.

    PyTorch learners are checked through torch.cuda; JAX learners through
    jax.devices(), without ever touching torch.cuda (no second CUDA context).

    The GPU/EGL pair only decides which card draws videos. GPUs of another
    machine (not in VERIFIED_EGL_DEVICE) are therefore accepted without video.
    """
    from importlib import metadata
    baseline = json.loads((Path(__file__).parent/'env-manifest.json').read_text())
    names = ['torch','numpy','mujoco','gym','gymnasium','gymnasium-robotics','wandb','PyYAML']
    if backend == 'jax':
        names += ['jax','jaxlib','optax','nvidia-cuda-nvcc-cu12']
    packages = {name:metadata.version(name) for name in names}
    require(platform.python_version() == '3.8.20', 'Use the S0-locked project Python 3.8.20')
    for name, version in packages.items():
        require(version == baseline['packages'].get(name), 'Runtime version differs from the environment lock: '+name)
    expected = os.environ.get('SPRED_GPU_UUID')
    require(bool(expected) and os.environ.get('CUDA_VISIBLE_DEVICES') == expected,
            'Load .env: CUDA_VISIBLE_DEVICES must equal the selected physical GPU UUID')
    extra = {}
    if backend == 'torch':
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one selected CUDA GPU required')
        extra = {'torch': torch.__version__, 'cuda_runtime': torch.version.cuda}
    elif backend == 'jax':
        for name, value in JAX_ENVIRONMENT.items():
            require(os.environ.get(name) == value, 'Use scripts/train.sh: {} must be {}'.format(name, value))
        import jax
        devices = jax.devices()
        require(len(devices) == 1 and devices[0].platform == 'gpu', 'Exactly one selected CUDA GPU required (JAX)')
        extra = {'jax': jax.__version__, 'jax_device': str(devices[0]), 'jax_environment': dict(JAX_ENVIRONMENT)}
    else:
        raise ConfigError('Unknown learner backend: ' + str(backend))
    require(os.environ.get('SPRED_DEVICE') == 'cuda:0', 'Selected physical GPU is logical cuda:0 after masking')
    query = subprocess.check_output(['nvidia-smi', '-i', expected,
                                    '--query-gpu=uuid,name,driver_version', '--format=csv,noheader'], text=True).strip()
    other_machine = expected not in VERIFIED_EGL_DEVICE and not rendering
    if other_machine:
        extra['egl_pair_verified'] = False
    require(os.environ.get('MUJOCO_GL') == 'egl' and (other_machine or
            os.environ.get('MUJOCO_EGL_DEVICE_ID') == VERIFIED_EGL_DEVICE.get(expected)),
            'MUJOCO_EGL_DEVICE_ID must be the EGL device verified for the selected physical GPU')
    return {'physical_gpu_uuid': expected, 'logical_device': 'cuda:0', 'nvidia_smi': query,
            'python': platform.python_version(), 'packages': packages, 'backend': backend, **extra,
            'torch_threads': int(os.environ.get('SPRED_TORCH_THREADS', '1'))}
