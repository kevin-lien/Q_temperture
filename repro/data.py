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


def load_preload_demos(path, horizon):
    """exp5 (roadmap/exp5_bc_teacher_qfilter.md): demo episodes preloaded into the student's online replay,
    IBRL style, instead of the SPReD fixed demo buffer. Only episodes successful at their last step are kept
    (Fetch sparse reward is 0 on success), the same episodes the exp5 BC teacher was trained on.
    Rows are (state, action, reward, next_state, goal, terminated)."""
    path = Path(path)
    raw = path.read_bytes()
    import io
    rows = DataUnpickler(io.BytesIO(raw)).load()
    if not rows or len(rows) % horizon:
        raise ValueError('{}: {} rows is not a whole number of {}-step episodes'.format(path, len(rows), horizon))
    episodes = [rows[i:i+horizon] for i in range(0, len(rows), horizon)]
    kept = [ep for ep in episodes if float(ep[-1][2]) == 0.0]
    if not kept:
        raise ValueError('{}: no episode is successful at its last step'.format(path))
    info = {'file': str(path.resolve()), 'sha256': hashlib.sha256(raw).hexdigest(),
            'episodes_in_file': len(episodes), 'episodes': len(kept), 'rows': len(kept)*horizon,
            'success_only': True, 'her': False}
    return [row for ep in kept for row in ep], info


def preload_replay(replay, normalizer, rows, horizon):
    """Insert the preloaded demo rows before any interaction (negative episode ids: -1, -2, ...) and fit the
    normaliser on their (state, goal), as the fixed demos do. No HER relabelling (IBRL adds demos as they are)."""
    if len(replay):
        raise ValueError('Preload the demos into an empty replay')
    for i, row in enumerate(rows):
        replay.add(*row, episode=-(i//horizon)-1)
        normalizer.update(row[0], row[4])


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
