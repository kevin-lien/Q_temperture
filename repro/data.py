"""Fixed demos and episode-final HER. TD3 exits before any demo access."""
import hashlib
import pickle
from pathlib import Path
from repro.replay import Replay


class DataUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ('numpy','numpy.core.multiarray','numpy._core.multiarray') and name in (
                'ndarray','dtype','_reconstruct','scalar'):
            return super().find_class(module,name)
        raise pickle.UnpicklingError('Unsupported demo pickle global')


def load_demos(config, method, data_root, normalizer):
    if method == 'td3':
        assert not config['methods'][method]['demo']['enabled']
        return None
    spec=config['demonstrations']
    path=Path(data_root)/spec['relative_to_data_root']
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=spec['sha256']:
        raise ValueError('Fixed demonstrations hash changed')
    with path.open('rb') as stream:
        rows=DataUnpickler(stream).load()
    buffer=Replay(len(rows))
    for i,row in enumerate(rows):
        buffer.add(*row,episode=i//config['environment']['horizon'])
        normalizer.update(row[0],row[4])
    return buffer


def add_final_her(config, env, episode, replay, normalizer, episode_id):
    final_goal=episode[-1][2]['achieved_goal'].copy()
    c=config['shared']['replay']['her']
    for obs,action,next_obs,info,terminated,truncated in episode:
        achieved = obs['achieved_goal'] if c['reward_achieved_goal']=='current_observation' else next_obs['achieved_goal']
        reward=env.unwrapped.compute_reward(achieved,final_goal,info)
        end=env.unwrapped.compute_terminated(achieved,final_goal,info)
        replay.add(obs['observation'],action,reward,next_obs['observation'],final_goal,end,
                   truncated=truncated,her=True,episode=episode_id)
        normalizer.update(obs['observation'],final_goal)
