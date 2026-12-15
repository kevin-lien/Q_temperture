"""Single method/seed runner. Use scripts/train.sh as the public entry point."""
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import resource
import time
import traceback

import numpy as np

from repro.agents import BACKENDS, build_agent
from repro.checkpoint import load_checkpoint, save_checkpoint
from repro.config import expected_counters, file_hash, resolve_method
from repro.data import add_final_her, load_demos, load_preload_demos, preload_replay
from repro.env import environment_state, make_env, restore_environment
from repro.evaluate import evaluate
from repro.logging import RunLogger
from repro.normalizer import Normalizer
from repro.progress import ProgressReporter
from repro.replay import Replay
from repro.runtime import (append_json, gpu_manifest, implementation_manifest,
                           restore_rng, rng_state, seed_all, write_json)


def ready_for_update(config, method, step, replay, episode_end, preloaded_rows=0):
    p = config['methods'][method]
    c = p['schedule']
    if c['mode'] == 'episode_end' and not episode_end:
        return False
    # exp5 preloaded demos do not count toward warmup (as ManiSkill's --learning-starts counts env steps only).
    value = len(replay) - preloaded_rows if c['warmup_unit'] == 'replay_rows_including_her' else step
    ready = value > c['warmup_threshold'] if c['warmup_comparison'] == 'gt' else value >= c['warmup_threshold']
    if ready and not p['sampling']['replacement'] and len(replay) < p['sampling']['online']:
        raise ValueError('Warmup ended before replay can supply the configured minibatch')
    return ready


def run(config, config_path, method, stage, seed, directory, resume=None, stop_after=None, video=False, selector=None, use_fixed_demos=True,
        preload=None):
    if preload is not None:
        # exp5: demos preloaded into the online replay (repro.data.load_preload_demos), serial runs only.
        if use_fixed_demos:
            raise ValueError('Preloaded demos replace the fixed demo buffer: use them with use_fixed_demos=False')
        if config['environment'].get('num_envs',1)>1 or resume:
            raise ValueError('Preloaded demos support new serial runs only')
    if config['environment'].get('num_envs',1)>1:
        from repro.parallel_train import run as parallel_run
        return parallel_run(config,config_path,method,stage,seed,directory,resume,stop_after,video,selector)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    config_sha = file_hash(config_path)
    root = Path(os.environ['SPRED_REPO_ROOT'])
    implementation = implementation_manifest(root)
    hardware = gpu_manifest(BACKENDS[method], rendering=video)
    budget = config['stages'][stage]['max_env_steps']
    horizon = config['environment']['horizon']
    # W&B / metrics.jsonl row interval; default (key absent) = every episode, as before.
    log_every = config['recording'].get('log_every_env_steps', horizon)
    stop = stop_after or budget
    if not 0 < stop <= budget or stop % horizon:
        raise ValueError('Stop boundary must be a positive whole episode within the YAML budget')
    if stop_after and stage == 'formal':
        raise ValueError('Controlled test stops are not allowed in formal runs')
    if selector and resume:
        raise ValueError('Experiment 2 runs cannot be resumed; start a new run')
    resume_state = load_checkpoint(resume) if resume else None
    if resume_state:
        for name, expected in [('config_sha256', config_sha), ('implementation_sha256', implementation['sha256']),
                               ('hardware', hardware), ('method', method), ('stage', stage), ('training_seed', seed), ('budget', budget)]:
            if resume_state[name] != expected:
                raise ValueError('Resume provenance mismatch: ' + name)
        if resume_state['train_env_steps'] >= stop:
            raise ValueError('Checkpoint has already reached the requested stop/budget')
        progress = json.loads((directory/'progress.json').read_text())
        previous = json.loads((directory/'run.json').read_text())
        if previous['status'] != 'paused_at_episode_boundary':
            raise ValueError('Exact resume requires a recorded clean episode-boundary pause; '
                             'crashes/SIGKILL can leave uncounted real interactions and require a new recorded attempt')
        if progress['train_env_steps'] != resume_state['train_env_steps'] or progress['event'] != resume_state['event']:
            raise ValueError('Progress passed the checkpoint; refusing silent rollback/repeated real interactions')
        journal = directory/'metrics.jsonl'
        if journal.exists():
            lines = [json.loads(line) for line in journal.read_text().splitlines()]
            if lines and lines[-1]['event'] + 1 != resume_state['event']:
                raise ValueError('Metric journal passed checkpoint; start a recorded new attempt instead')
    elif (directory/'run.json').exists() or (directory/'metrics.jsonl').exists():
        raise ValueError('Run directory already exists; choose an explicit resume or a new run root')

    seed_all(seed, config)
    env = make_env(config)
    eval_env = make_env(config, render_mode='rgb_array' if video else None)
    env.reset(seed=seed)  # Matches the author's discarded seeded reset.
    env.action_space.seed(seed)
    eval_env.reset(seed=seed+config['evaluation']['seed_offset'])
    eval_env.action_space.seed(seed+config['evaluation']['seed_offset'])
    normalizer = Normalizer(config)
    demos = load_demos(config, method, os.environ['SPRED_DATA_ROOT'], normalizer) if use_fixed_demos else None
    replay = Replay(config['shared']['replay']['capacity_rows'])
    preload_info, preloaded_rows = None, 0
    if preload is not None:
        preload_rows, preload_info = load_preload_demos(preload, config['environment']['horizon'])
        preload_replay(replay, normalizer, preload_rows, config['environment']['horizon'])
        preloaded_rows = len(replay)
        preload_info['warmup_counts_preloaded_rows'] = False
    demo_initial_count = normalizer.obs.count
    agent = build_agent(config, method, os.environ['SPRED_DEVICE'])
    step, episode_id, eval_steps, elapsed_prior = 0, 0, 0, 0.0
    logger = None
    reporter = None
    timings = {key: 0.0 for key in ('reset','policy','environment','replay_normalization_her',
                                   'updates','evaluation','logging','checkpoint')}
    requested_signal = []
    handlers = {}
    metadata = {'config_sha256': config_sha, 'implementation_sha256': implementation['sha256'],
                'gpu': hardware, 'local_run_directory': str(directory), 'attempt': 1,
                'source_status': config['methods'][method]['source_status'],
                'use_fixed_demos': bool(use_fixed_demos)}
    if preload_info is not None:
        metadata['preload_demos'] = preload_info
    if selector:
        metadata['execution_selection'] = selector.describe()
        agent.live_labels = selector.labels
        boot = getattr(selector, 'bootstrap_spec', None)
        if boot:  # IBRL bootstrap proposal in the TD target (roadmap_ibrl_compare.md Part B)
            agent.set_bootstrap(boot['rule'], boot['teacher'], boot['temperature'], seed, cache=boot.get('cache', False))
            metadata['bootstrap'] = {'rule': boot['rule'], 'temperature': boot['temperature'],
                                     'teacher_query_budget': boot.get('budget')}
            if boot.get('cache'):  # teacher-query budget (roadmap_ibrl_compare_harder.md C3)
                from repro.teacher import BootCache
                replay.enable_boot_cache(config['environment']['action_dim'])
                agent.boot_cache = BootCache(boot['teacher'])
    manifest = {**metadata, 'method': method, 'stage': stage, 'training_seed': seed,
                'budget': budget, 'status': 'running', 'demo_initial_normalizer_count': demo_initial_count,
                'demo_rows': len(demos) if demos is not None else 0,
                'resolved': resolve_method(config, method, stage), 'implementation': implementation}
    write_json(directory/'resolved-config.json', manifest['resolved'])
    if not (directory/'task-config.yaml').exists():
        (directory/'task-config.yaml').write_bytes(Path(config_path).read_bytes())
    try:
        logger = RunLogger(directory, config, method, stage, seed, metadata,
                           resume_id=resume_state['wandb_run_id'] if resume_state else None,
                           event=resume_state['event'] if resume_state else 0)
        manifest['wandb_run_id'], manifest['wandb_url'] = logger.run.id, logger.run.url
        manifest['wandb_run_dir'] = str(logger.run.dir)
        manifest['wandb_sync_pending'] = bool(logger.run.offline)
        if resume_state:
            agent.restore(resume_state['agent'])
            normalizer.load_state_dict(resume_state['normalizer'])
            replay.load_state_dict(resume_state['replay'])
            restore_environment(env, resume_state['environment'])
            restore_environment(eval_env, resume_state['evaluation_environment'])
            step, episode_id = resume_state['train_env_steps'], resume_state['episodes']
            eval_steps, elapsed_prior = resume_state['eval_env_steps'], resume_state['elapsed_seconds']
            timings.update(resume_state.get('timings', {}))
            append_json(directory/'events.jsonl', {'kind': 'resume', 'step': step, 'checkpoint': str(resume),
                        'checkpoint_sha256': file_hash(resume), 'exact_boundary_resume': True})
            restore_rng(resume_state['rng'])  # Last operation before the next real training reset.
        write_json(directory/'run.json', manifest)
        def request_stop(signum, frame):
            if not requested_signal:
                requested_signal.append(signum)
                print('Stop requested; finishing the current episode and saving full state.', flush=True)
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, request_stop)
        start_time = time.monotonic()
        last_eval = {}
        reporter = ProgressReporter(directory, method, stage, seed, budget,
                    config['recording']['terminal_interval_seconds'], step, elapsed_prior)
        reporter.update(**agent.counters, critic_loss=agent.last_metrics.get('critic_loss'))
        reporter.start()
        print('GPU physical UUID={} logical=cuda:0; SPS counts real training interactions, '
              'including wall time spent on updates/evaluation/checkpoints.'.format(hardware['physical_gpu_uuid']), flush=True)
        while step < stop:
            tick = time.monotonic()
            obs, _ = env.reset()
            normalizer.update(obs['observation'], obs['desired_goal'])
            timings['reset'] += time.monotonic()-tick
            episode = []
            episode_rewards = []
            done = False
            while not done:
                tick = time.monotonic()
                reporter.update(phase='train')
                p = config['methods'][method]
                if p['exploration']['random_warmup'] and step < p['exploration']['random_warmup_env_steps']:
                    action = env.action_space.sample()
                else:
                    inputs = normalizer.transform(obs['observation'], obs['desired_goal'])
                    action = agent.act(inputs, stochastic=method in ('awac_r', 'rlpd'))
                    if p['exploration']['kind'] == 'actor_plus_gaussian_then_action_clip':
                        action = action + np.random.normal(0, p['exploration']['sigma'], config['environment']['action_dim'])
                action = np.clip(action, config['environment']['action_low'], config['environment']['action_high'])
                if selector:
                    action = selector.choose(agent, np.asarray(inputs).reshape(1, -1), obs['observation'][None],
                                             obs['desired_goal'][None], action[None])[0]
                timings['policy'] += time.monotonic()-tick
                tick = time.monotonic()
                next_obs, reward, terminated, truncated, info = env.step(action)
                timings['environment'] += time.monotonic()-tick
                tick = time.monotonic()
                if not np.isfinite(reward) or not all(np.isfinite(v).all() for v in next_obs.values()):
                    raise FloatingPointError('Nonfinite environment transition')
                step += 1
                reporter.update(train_env_steps=step)
                replay.add(obs['observation'], action, reward, next_obs['observation'], obs['desired_goal'],
                           terminated, truncated=truncated, episode=episode_id)
                if getattr(agent, 'boot_cache', None) is not None:
                    agent.boot_cache.fill(replay)  # before the next acting query at the same (state, goal)
                episode.append((obs, action.copy(), next_obs, info, terminated, truncated))
                episode_rewards.append(float(reward))
                normalizer.update(next_obs['observation'], obs['desired_goal'])
                done = bool(terminated or truncated)
                if done:
                    add_final_her(config, env, episode, replay, normalizer, episode_id)
                    if getattr(agent, 'boot_cache', None) is not None:
                        agent.boot_cache.fill(replay)
                    if selector:
                        # Before this episode's update, so V in the AEG block advantage comes from
                        # the same networks that acted during the episode (Experiment 3).
                        selector.end_episode(agent, normalizer,
                                             np.asarray([o['observation'] for o, *_ in episode]
                                                        + [next_obs['observation']]),
                                             obs['desired_goal'], episode_rewards, bool(info['is_success']))
                timings['replay_normalization_her'] += time.monotonic()-tick
                if ready_for_update(config, method, step, replay, done, preloaded_rows):
                    reporter.update(phase='update')
                    tick = time.monotonic()
                    was_activated = getattr(agent, 'filter_activated_env_step', None)
                    agent.update(replay, demos, normalizer, step)
                    if was_activated is None and getattr(agent, 'filter_activated_env_step', None) is not None:
                        append_json(directory/'events.jsonl', {
                            'kind': 'qfilter_activated',
                            'train_env_steps': agent.filter_activated_env_step,
                            'configured_start_env_steps': config['methods'][method]['loss'].get('filter_start_env_steps', 0),
                            'actor_updates': agent.counters['actor_updates'],
                        })
                    timings['updates'] += time.monotonic()-tick
                    # Counters only: reading losses here would force a device sync every update.
                    reporter.update(**agent.counters)
                obs = next_obs
            if len(episode) != horizon:
                raise ValueError('Unexpected early termination: fixed Fetch horizon protocol changed')
            episode_id += 1
            evaluate_now = step % config['evaluation']['every_env_steps'] == 0 or (
                step == budget and config['evaluation']['force_at_final_step'])
            checkpoint_now = (step == budget or step == stop or requested_signal
                              or step % config['recording']['checkpoint']['every_env_steps'] == 0)
            if not (evaluate_now or checkpoint_now or step % log_every == 0):
                # Thinned W&B/journal rows (recording.log_every_env_steps); progress stays per episode.
                tick = time.monotonic()
                write_json(directory/'progress.json', {'train_env_steps': step, 'event': logger.event,
                           'episode': episode_id, 'eval_env_steps': eval_steps, 'status': 'running'})
                timings['logging'] += time.monotonic()-tick
                continue
            actions = np.asarray([transition[1] for transition in episode])
            values = {'train_env_steps': step, 'train/episodes': episode_id,
                      'train/replay_rows': len(replay), 'train/replay_rows_inserted': replay.next_id,
                      'train/normalizer_count': normalizer.obs.count,
                      'train/last_episode_success': float(info['is_success']),
                      'train/action_bound_fraction': float(np.mean((actions <= config['environment']['action_low']) |
                                                                  (actions >= config['environment']['action_high']))),
                      **{'train/'+k: v for k, v in agent.counters.items()},
                      **{'train/'+k: v for k, v in agent.last_metrics.items()}}
            if selector:
                values.update(selector.metrics())
            if getattr(agent, 'bootstrap', None) is not None:
                values.update(agent.boot_metrics())
            reporter.update(critic_loss=values.get('train/critic_loss'))
            if step % config['evaluation']['every_env_steps'] == 0 or (step == budget and config['evaluation']['force_at_final_step']):
                reporter.update(phase='evaluation')
                video_steps = config['recording']['diagnostic_video_env_steps'][stage]
                capture = video and (step == budget or step in video_steps)
                video_path = directory/('evaluation-step{}.mp4'.format(step)) if capture else None
                tick = time.monotonic()
                last_eval, records = evaluate(agent, normalizer, eval_env, config, seed, step,
                    video_path=video_path)
                timings['evaluation'] += time.monotonic()-tick
                for record in records:
                    append_json(directory/'evaluation.jsonl', record)
                eval_steps += last_eval['eval/steps_this_evaluation']
                values.update(last_eval)
                reporter.update(eval_success_rate=last_eval['eval/success_rate'])
                assist = getattr(selector, 'eval_assist_teacher', None) if selector else None
                if assist is not None:  # student + teacher evaluation (fairness check D1); training unchanged
                    from repro.evaluate import evaluate_assisted
                    tick = time.monotonic()
                    assisted, assisted_records = evaluate_assisted(agent, normalizer, eval_env, config, seed, step, assist)
                    timings['evaluation_assisted'] = timings.get('evaluation_assisted', 0.0) + time.monotonic()-tick
                    for record in assisted_records:
                        append_json(directory/'evaluation-assisted.jsonl', record)
                    values.update(assisted)
                if capture:
                    from repro.runtime import isolated_rng
                    with isolated_rng():
                        logger.run.log({'evaluation_video': logger.wandb.Video(str(video_path), format='mp4')},
                                       step=logger.event, commit=False)
            values['eval/env_steps_total'] = eval_steps
            elapsed = elapsed_prior + time.monotonic()-start_time
            values['system/sps'] = step/max(elapsed, 1e-6)
            values['system/sps_recent_10s'] = reporter.recent_sps
            values['system/elapsed_seconds'] = elapsed
            values.update({'timing/'+key+'_seconds': value for key,value in timings.items()})
            tick = time.monotonic()
            logger.log(values)
            progress = {'train_env_steps': step, 'event': logger.event, 'episode': episode_id,
                        'eval_env_steps': eval_steps, 'status': 'running'}
            write_json(directory/'progress.json', progress)
            timings['logging'] += time.monotonic()-tick
            final = step == budget
            if final or step == stop or requested_signal or step % config['recording']['checkpoint']['every_env_steps'] == 0:
                reporter.update(phase='checkpoint')
                tick = time.monotonic()
                state = {'schema_version': 1, 'method': method, 'stage': stage, 'training_seed': seed,
                         'budget': budget, 'config_sha256': config_sha,
                         'implementation_sha256': implementation['sha256'],
                         'hardware': hardware,
                         'train_env_steps': step, 'episodes': episode_id, 'eval_env_steps': eval_steps,
                         'elapsed_seconds': elapsed, 'event': logger.event, 'wandb_run_id': logger.run.id,
                         'agent': agent.checkpoint_state(), 'normalizer': normalizer.state_dict(),
                         'replay': replay.state_dict(), 'rng': rng_state(),
                         'environment': environment_state(env), 'evaluation_environment': environment_state(eval_env),
                         'last_sampling': agent.last_sampling, 'replay_digest': replay.digest()}
                state['timings'] = timings.copy()
                index = save_checkpoint(directory/'checkpoints', state, final=final)
                timings['checkpoint'] += time.monotonic()-tick
                append_json(directory/'events.jsonl', {'kind': 'checkpoint', **index})
            if requested_signal:
                append_json(directory/'events.jsonl', {'kind': 'graceful_signal_pause',
                            'signal': requested_signal[0], 'train_env_steps': step})
                break
        actual = agent.counters
        expected = expected_counters(config, method, step)
        for key, reference in [('critic_updates', 'critic_update_rounds'), ('actor_updates', 'actor_updates'),
                               ('target_updates', 'target_updates'), ('temperature_updates', 'temperature_updates')]:
            if actual[key] != expected[reference]:
                raise ValueError('Update schedule count mismatch for '+key)
        manifest.update(status='completed' if step == budget else 'paused_at_episode_boundary',
                        train_env_steps=step, eval_env_steps=eval_steps, counters=actual,
                        replay_digest=replay.digest(), elapsed_seconds=elapsed,
                        last_sampling=agent.last_sampling, normalizer_count=normalizer.obs.count,
                        timings=timings, cpu_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                        cuda_peak_allocated_bytes=agent.peak_device_memory(),
                        engineering_result='execution_only_not_performance_acceptance', **last_eval)
        if method == 'qfilter':
            manifest['filter_start_env_steps'] = config['methods'][method]['loss'].get('filter_start_env_steps', 0)
            manifest['filter_activated_env_step'] = getattr(agent, 'filter_activated_env_step', None)
        write_json(directory/'run.json', manifest)
        progress['status'] = manifest['status']
        write_json(directory/'progress.json', progress)
        reporter.close(phase=manifest['status'])
        reporter = None
        logger.publish([directory/'run.json', directory/'resolved-config.json', directory/'task-config.yaml',
                        directory/'evaluation.jsonl', directory/'checkpoints/index.json', directory/'terminal-progress.jsonl'],
                       {'method': method, 'stage': stage, 'training_seed': seed, 'train_env_steps': step,
                        'full_replay_checkpoint_storage': 'local_path_and_sha256_in_index'})
        logger.finish({'execution_status': manifest['status'], 'final_train_env_steps': step,
                       'final_eval_env_steps': eval_steps, **{'final_'+k: v for k, v in actual.items()},
                       'engineering_result': manifest['engineering_result'], **last_eval})
        return manifest
    except BaseException as error:
        failure = {'kind': 'incident', 'train_env_steps_observed': step, 'episodes_completed': episode_id,
                   'error_type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc(),
                   'warning': 'Interactions after latest complete checkpoint cannot be erased by resume'}
        append_json(directory/'events.jsonl', failure)
        manifest.update(status='failed', incident=failure)
        write_json(directory/'run.json', manifest)
        if logger:
            logger.finish({'execution_status': 'failed', 'incident': failure}, failed=True)
        raise
    finally:
        if reporter is not None:
            reporter.close(phase='failed')
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        env.close()
        eval_env.close()
