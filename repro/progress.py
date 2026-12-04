"""Wall-clock terminal heartbeat. Its thread never touches the training RNG or W&B."""
import threading
import time
from pathlib import Path

from repro.runtime import append_json


class ProgressReporter:
    def __init__(self, directory, method, stage, seed, budget, interval_seconds,
                 initial_step=0, elapsed_prior=0.0):
        if interval_seconds <= 0:
            raise ValueError('Progress interval must be positive')
        self.path = Path(directory)/'terminal-progress.jsonl'
        self.identity = '{} / {} / seed={}'.format(stage, method, seed)
        self.budget = budget
        self.interval = interval_seconds
        self.elapsed_prior = elapsed_prior
        self.started = self.window_time = time.monotonic()
        self.window_step = initial_step
        self.state = {'train_env_steps': initial_step, 'phase': 'train', 'critic_updates': 0,
                      'actor_updates': 0, 'critic_loss': None, 'eval_success_rate': None}
        self.recent_sps = 0.0
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._loop, name='terminal-progress', daemon=True)

    def start(self):
        self._emit('start')
        self.thread.start()

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def _loop(self):
        deadline = self.started+self.interval
        while not self.stopped.wait(max(0.0, deadline-time.monotonic())):
            self._emit('heartbeat')
            deadline += self.interval
            # Do not print a burst of catch-up lines after a scheduler stall.
            if deadline <= time.monotonic():
                deadline = time.monotonic()+self.interval

    def _emit(self, kind):
        now = time.monotonic()
        with self.lock:
            row = self.state.copy()
            duration = now-self.window_time
            sps = (row['train_env_steps']-self.window_step)/max(duration, 1e-9)
            self.recent_sps = sps
            self.window_step, self.window_time = row['train_env_steps'], now
        elapsed = self.elapsed_prior+now-self.started
        row.update(kind=kind, monotonic_seconds=now, window_seconds=duration,
                   elapsed_seconds=elapsed, sps=sps,
                   average_sps=row['train_env_steps']/max(elapsed, 1e-9))
        append_json(self.path, row)
        loss = 'warmup' if row['critic_loss'] is None else '{:.5g}'.format(row['critic_loss'])
        score = 'pending' if row['eval_success_rate'] is None else '{:.3f}'.format(row['eval_success_rate'])
        print('[{}] step={:,}/{:,} SPS={:.2f} steps/s avg_SPS={:.2f} phase={} '
              'loss={} eval={}'.format(
                  self.identity, row['train_env_steps'], self.budget, sps, row['average_sps'],
                  row['phase'], loss, score), flush=True)

    def close(self, phase='completed'):
        self.stopped.set()
        if self.thread.is_alive():
            self.thread.join()
        self.update(phase=phase)
        self._emit('final')
