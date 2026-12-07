"""Shared host-side machinery for the JAX learners (RLPD, AWAC-r).

Responsibilities kept outside jit:
* drawing minibatches from the CPU replay / fixed demo buffer with NumPy's
  global RNG (seeded by runtime.seed_all, saved in checkpoints), normalising
  them with the float64 Welford statistics and packing them into ONE float32
  array that is transferred to the GPU once per update trigger;
* counters, sampling traces and deferred diagnostics.

Metrics stay on the device after an update. They are fetched (one host read)
only when the training loop reads ``last_metrics`` -- at episode/logging
boundaries -- or when a checkpoint is written. A non-finite loss or gradient
anywhere since the previous read raises FloatingPointError at that point, so a
run stops before any evaluation or checkpoint can use corrupted parameters.
"""
import copy
import hashlib

import numpy as np

import jax
import jax.numpy as jnp

# Column layout of a packed minibatch row.
FIELDS = ('state', 'next_state', 'action', 'reward', 'mask')


class JaxAgent:
    backend = 'jax'

    def __init__(self, config, method, device):
        if device not in ('cuda:0', 'gpu', 'cpu'):
            raise ValueError('Unsupported device for the JAX backend: ' + str(device))
        self.method = method
        # Default fp32 "highest" (parity with the PyTorch reference). "tensorfloat32" is an
        # opt-in speed setting (roadmap_fix200 S8): it changes numerics, so it is a new version.
        self.matmul_precision = config['execution'].get('jax_matmul_precision', 'highest')
        jax.config.update('jax_default_matmul_precision', self.matmul_precision)
        self.p = copy.deepcopy(config['methods'][method])
        env = config['environment']
        self.input_dim = env['observation_dim'] + env['desired_goal_dim']
        self.action_dim = env['action_dim']
        self.low, self.high = env['action_low'], env['action_high']
        self.counters = {'critic_updates': 0, 'actor_updates': 0, 'target_updates': 0,
                         'temperature_updates': 0}
        self.last_sampling = {}
        self._metrics = {}          # host floats from the last fetched update
        self._pending = None        # device metrics not yet read back
        self._nonfinite = None      # device bool accumulated since the last read
        # One draw from the (seeded) NumPy stream initialises the JAX PRNG.
        seed = int(np.random.randint(0, 2 ** 31 - 1))
        self.key = jax.random.PRNGKey(seed)
        self.init_seed = seed
        widths = {'state': self.input_dim, 'next_state': self.input_dim,
                  'action': self.action_dim, 'reward': 1, 'mask': 1}
        self.slices, start = {}, 0
        for name in FIELDS:
            self.slices[name] = (start, start + widths[name])
            start += widths[name]
        self.row_width = start

    # ------------------------------------------------------------- batching
    def pack(self, raw, normalizer):
        """Rows from Replay.sample -> (rows, row_width) float32, normalised."""
        columns = [normalizer.transform(raw['state'], raw['goal']),
                   normalizer.transform(raw['next_state'], raw['goal']),
                   raw['action'], raw['reward'][:, None], 1.0 - raw['terminated'][:, None]]
        return np.concatenate([np.asarray(c, dtype=np.float32) for c in columns], axis=1)

    def unpack(self, packed):
        """Device-side inverse of pack (works on any leading batch shape)."""
        out = {name: packed[..., a:b] for name, (a, b) in self.slices.items()}
        out['reward'] = out['reward'][..., 0]
        out['mask'] = out['mask'][..., 0]
        return out

    def draw(self, replay, demos, normalizer, rounds):
        """Draw `rounds` independent minibatches with replacement.

        Returns a packed float32 array of shape (rounds, online+demo, width).
        Equal online/demo halves are interleaved demo-first, exactly like the
        official RLPD ``combine``; unequal halves (AWAC-r) are concatenated
        online-first, as in the PyTorch reference.
        """
        c = self.p['sampling']
        if not c['replacement']:
            raise ValueError('JAX learners implement with-replacement sampling only')
        if demos is None:
            raise ValueError('Demo method requires the fixed buffer')
        online = replay.sample(rounds * c['online'], True)
        demo = demos.sample(rounds * c['demo'], True)
        self.last_sampling = {
            'rounds': rounds, 'online_count': rounds * c['online'], 'demo_count': rounds * c['demo'],
            'online_row_ids_sha256': hashlib.sha256(online['row_id'].tobytes()).hexdigest(),
            'demo_row_ids_sha256': hashlib.sha256(demo['row_id'].tobytes()).hexdigest()}
        a = self.pack(online, normalizer).reshape(rounds, c['online'], self.row_width)
        b = self.pack(demo, normalizer).reshape(rounds, c['demo'], self.row_width)
        if c['online'] == c['demo']:
            return np.stack([b, a], axis=2).reshape(rounds, 2 * c['online'], self.row_width)
        return np.concatenate([a, b], axis=1)

    # -------------------------------------------------------------- metrics
    def _record(self, metrics):
        flag = metrics.pop('nonfinite')
        self._nonfinite = flag if self._nonfinite is None else jnp.logical_or(self._nonfinite, flag)
        self._pending = metrics

    def check_finite(self):
        if self._nonfinite is not None and bool(self._nonfinite):
            raise FloatingPointError('Nonfinite loss or gradient in a JAX update; stop instead of masking NaNs')
        self._nonfinite = None

    @property
    def last_metrics(self):
        if self._pending is not None:
            self.check_finite()
            self._metrics = {k: float(v) for k, v in jax.device_get(self._pending).items()}
            self._pending = None
        return self._metrics

    # --------------------------------------------------------------- acting
    def act(self, inputs, stochastic=False):
        return self.act_batch(np.asarray(inputs).reshape(1, -1), stochastic).reshape(-1)

    def act_batch(self, inputs, stochastic=False):
        x = np.asarray(inputs, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError('Expected a batch of policy inputs')
        if stochastic:
            self.key, key = jax.random.split(self.key)
            action = self._policy_sample(self.state['actor'], x, key)
        else:
            action = self._policy_mode(self.state['actor'], x)
        action = np.asarray(jax.device_get(action), dtype=np.float64)
        if not np.isfinite(action).all():
            raise FloatingPointError('Nonfinite policy action')
        return action

    # ---------------------------------------------------------- checkpoints
    def checkpoint_state(self):
        self.check_finite()
        _ = self.last_metrics  # flush pending diagnostics into the checkpoint
        leaves = [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(jax.device_get(self.state))]
        return {'backend': 'jax', 'method': self.method, 'state_leaves': leaves,
                'key': np.asarray(jax.device_get(self.key)), 'init_seed': self.init_seed,
                'counters': copy.deepcopy(self.counters), 'last_metrics': copy.deepcopy(self._metrics),
                'last_sampling': copy.deepcopy(self.last_sampling)}

    def restore(self, saved):
        if saved.get('backend') != 'jax' or saved['method'] != self.method:
            raise ValueError('Checkpoint algorithm/backend mismatch')
        treedef = jax.tree_util.tree_structure(self.state)
        current = jax.tree_util.tree_leaves(self.state)
        if len(current) != len(saved['state_leaves']):
            raise ValueError('Checkpoint parameter tree differs')
        for a, b in zip(current, saved['state_leaves']):
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError('Checkpoint parameter shape/dtype differs')
        self.state = jax.device_put(jax.tree_util.tree_unflatten(treedef, list(saved['state_leaves'])))
        self.key = jnp.asarray(saved['key'])
        self.init_seed = saved['init_seed']
        self.counters = copy.deepcopy(saved['counters'])
        self._metrics = copy.deepcopy(saved['last_metrics'])
        self._pending = self._nonfinite = None
        self.last_sampling = copy.deepcopy(saved['last_sampling'])

    def parameter_snapshot(self):
        """Host copy of all learner state (for tests)."""
        return jax.device_get(self.state)

    @staticmethod
    def peak_device_memory():
        stats = jax.devices()[0].memory_stats() or {}
        return int(stats.get('peak_bytes_in_use', 0))
