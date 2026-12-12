"""Fixed 25-episode evaluation with frozen normalization and isolated training RNG."""
import hashlib
import json
from pathlib import Path

import numpy as np

from repro.runtime import isolated_rng


def evaluate(agent, normalizer, env, config, seed, train_env_steps, video_path=None):
    c = config['evaluation']
    records, frames = [], []
    before = normalizer.state_dict()
    bank = None
    path = Path(config['evaluation']['formal_bank_record'])
    if path.exists():
        payload = json.loads(path.read_text())
        bank = payload  # Schema is checked below, when a published S1 bank is applicable.
    with isolated_rng():
        env.reset(seed=seed+c['seed_offset'])  # Author discards the seeded reset.
        for episode in range(c['episodes']):
            obs, _ = env.reset()
            reset_hash = hashlib.sha256(np.asarray(obs['observation']).tobytes()).hexdigest()
            goal = np.asarray(obs['desired_goal']).tolist()
            done = False
            steps, total_reward = 0, 0.0
            while not done:
                if video_path and episode == 0:
                    frames.append(env.render())
                action = np.clip(agent.act(normalizer.transform(obs['observation'], obs['desired_goal'])),
                                 config['environment']['action_low'], config['environment']['action_high'])
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                steps += 1
                done = terminated or truncated
            success = float(info['is_success'])
            if success not in (0.0, 1.0):
                raise ValueError('Unexpected final is_success value')
            records.append({'training_seed': seed, 'train_env_steps': train_env_steps,
                            'episode': episode, 'success': success, 'steps': steps, 'return': total_reward,
                            'terminated': bool(terminated), 'truncated': bool(truncated),
                            'policy_action_rule': config['methods'][agent.method]['evaluation_action'],
                            'reset_observation_sha256': reset_hash, 'goal': goal})
        if frames:
            import imageio.v2 as imageio
            imageio.mimsave(str(video_path), frames, fps=config['recording']['representative_video']['fps'])
    after = normalizer.state_dict()
    for key in before:
        assert before[key]['count'] == after[key]['count']
        np.testing.assert_array_equal(before[key]['mean'], after[key]['mean'])
        np.testing.assert_array_equal(before[key]['M2'], after[key]['M2'])
    # Bank checking is deliberately mandatory for the formal training seeds.
    if seed in config['stages']['formal']['seeds']:
        check_bank(records, bank, seed)
    return {'eval/success_rate': float(np.mean([r['success'] for r in records])),
            'eval/mean_return': float(np.mean([r['return'] for r in records])),
            'eval/episodes': len(records), 'eval/steps_this_evaluation': sum(r['steps'] for r in records)}, records


def evaluate_assisted(agent, normalizer, env, config, seed, train_env_steps, teacher):
    """Student + teacher evaluation (same resets as evaluate): at every step the agent's own online
    critic, min over the twins, picks the student or the teacher action, whichever has the larger Q.
    The same rule for every arm; nothing here touches training (isolated RNG, frozen normalizer,
    uncounted teacher answers through teacher.actions)."""
    c = config['evaluation']
    low, high = config['environment']['action_low'], config['environment']['action_high']
    records = []
    before = normalizer.state_dict()
    with isolated_rng():
        env.reset(seed=seed+c['seed_offset'])
        for episode in range(c['episodes']):
            obs, _ = env.reset()
            done, steps, used = False, 0, 0
            while not done:
                x = normalizer.transform(obs['observation'], obs['desired_goal']).reshape(1, -1)
                student = np.clip(agent.act(x[0]), low, high).reshape(1, -1)
                expert = np.clip(teacher.actions(obs['observation'][None], obs['desired_goal'][None]), low, high)
                use = bool(agent.min_q(x, expert)[0] > agent.min_q(x, student)[0])
                obs, _, terminated, truncated, info = env.step((expert if use else student)[0])
                used += use
                steps += 1
                done = terminated or truncated
            records.append({'training_seed': seed, 'train_env_steps': train_env_steps, 'episode': episode,
                            'success': float(info['is_success']), 'steps': steps, 'teacher_steps': used})
    after = normalizer.state_dict()
    for key in before:
        assert before[key]['count'] == after[key]['count']
        np.testing.assert_array_equal(before[key]['mean'], after[key]['mean'])
    total = sum(r['steps'] for r in records)
    return {'eval/assisted_success_rate': float(np.mean([r['success'] for r in records])),
            'eval/assisted_teacher_fraction': sum(r['teacher_steps'] for r in records) / max(total, 1),
            'eval/assisted_steps_this_evaluation': total}, records


def check_bank(records, bank, seed):
    # Adapted to the S1 diagnostic bank, whose observations were generated without training.
    if bank is None:
        raise ValueError('Missing S1 evaluation bank')
    expected = next(b['episodes'] for b in bank['banks'] if b['training_seed'] == seed)
    if len(expected) != len(records):
        raise ValueError('Evaluation bank episode count mismatch')
    for observed, reference in zip(records, expected):
        if (observed['reset_observation_sha256'] != reference['observation_sha256'] or
                observed['goal'] != reference['desired_goal']):
            raise ValueError('Evaluation reset differs from the S1 seed bank')
