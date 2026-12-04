"""Author-compatible Welford observation/goal statistics."""
import copy
import numpy as np


class Moments:
    def __init__(self, dim):
        self.count = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.M2 = np.zeros(dim, dtype=np.float64)

    def update(self, value):
        self.count += 1
        delta = np.asarray(value, dtype=np.float64) - self.mean
        self.mean += delta / self.count
        self.M2 += delta * (value - self.mean)

    def std(self):
        return np.ones_like(self.mean) if self.count < 2 else np.sqrt(self.M2 / self.count)

    def state_dict(self):
        return copy.deepcopy(vars(self))

    def load_state_dict(self, state):
        self.count = state['count']
        self.mean = state['mean'].copy()
        self.M2 = state['M2'].copy()


class Normalizer:
    def __init__(self, config):
        self.config = copy.deepcopy(config['shared']['normalizer'])
        self.obs = Moments(config['environment']['observation_dim'])
        self.goal = Moments(config['environment']['desired_goal_dim'])

    def update(self, state, goal):
        self.obs.update(state)
        self.goal.update(goal)

    def transform(self, state, goal):
        c = self.config
        state = np.clip(state, -c['observation_clip'], c['observation_clip'])
        goal = np.clip(goal, -c['observation_clip'], c['observation_clip'])
        state = np.clip((state-self.obs.mean)/(self.obs.std()+c['epsilon']),
                        -c['normalized_clip'], c['normalized_clip'])
        goal = np.clip((goal-self.goal.mean)/(self.goal.std()+c['epsilon']),
                       -c['normalized_clip'], c['normalized_clip'])
        result = np.concatenate([state, goal], axis=-1)
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite normalizer output')
        return result

    def state_dict(self):
        return {'obs': self.obs.state_dict(), 'goal': self.goal.state_dict()}

    def load_state_dict(self, state):
        self.obs.load_state_dict(state['obs'])
        self.goal.load_state_dict(state['goal'])
