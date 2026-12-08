"""Synchronous CPU collectors, batched GPU action inference, one off-policy learner.

Global serial-equivalent optimizer budgets are preserved. Data ordering, lane
seeds, policy batching and episode-local HER timing differ from the serial run.
This is a separately versioned throughput candidate, not a frozen paper result.
"""
import json
import os
from pathlib import Path
import resource
import signal
import time
import traceback

import numpy as np

from repro.agents import BACKENDS,build_agent
from repro.checkpoint import load_checkpoint,save_checkpoint
from repro.config import expected_counters,file_hash,resolve_method
from repro.data import add_final_her,load_demos
from repro.env import make_env,environment_state,restore_environment
from repro.evaluate import evaluate
from repro.logging import RunLogger
from repro.normalizer import Normalizer
from repro.progress import ProgressReporter
from repro.replay import Replay
from repro.runtime import (append_json,gpu_manifest,implementation_manifest,isolated_rng,
                           restore_rng,rng_state,seed_all,write_json)
from repro.vector_env import SubprocessEnvironments


def catch_up_updates(config,method,step,agent,replay,demos,normalizer):
    """Preserve the serial optimizer budget per real interaction, not per VecEnv tick."""
    desired=expected_counters(config,method,step)['critic_update_rounds']
    while agent.counters['critic_updates']<desired:
        agent.update(replay,demos,normalizer,step)
    if agent.counters['critic_updates']!=desired:
        raise ValueError('Parallel update trigger overshot the serial-equivalent budget')


def next_batch_size(step,stop,n,cursor,config,method):
    # Do not step past an exact evaluation/checkpoint/budget/warmup boundary.
    boundaries=[stop]
    for interval in (config['evaluation']['every_env_steps'],
                     config['recording']['checkpoint']['every_env_steps']):
        boundaries.append((step//interval+1)*interval)
    first=expected_counters(config,method,stop)['first_update_env_step']
    if step<first:boundaries.append(first)
    exploration=config['methods'][method]['exploration']
    warmup=exploration.get('random_warmup_env_steps',0)
    if step<warmup:boundaries.append(warmup)
    filter_start=config['methods'][method]['loss'].get('filter_start_env_steps',0)
    if step<filter_start:boundaries.append(filter_start)
    return min(n,min(boundaries)-step)


def run(config,config_path,method,stage,seed,directory,resume=None,stop_after=None,video=False,selector=None):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    config_sha=file_hash(config_path);implementation=implementation_manifest(os.environ['SPRED_REPO_ROOT'])
    hardware=gpu_manifest(BACKENDS[method],rendering=video);budget=config['stages'][stage]['max_env_steps'];stop=stop_after or budget
    horizon=config['environment']['horizon'];n=config['environment']['num_envs']
    log_every=config['recording'].get('log_every_env_steps',horizon)  # absent = every episode, as before
    if stage=='formal':raise ValueError('Parallel collection is a non-formal candidate; serial S3 certification does not cover it')
    if not 0<stop<=budget or stop%horizon:raise ValueError('Stop must be a positive multiple of the horizon within budget')
    if selector and resume:raise ValueError('Experiment 2 runs cannot be resumed; start a new run')
    saved=load_checkpoint(resume) if resume else None
    if saved:
        for key,value in [('config_sha256',config_sha),('implementation_sha256',implementation['sha256']),
                          ('hardware',hardware),('method',method),('stage',stage),('training_seed',seed),('budget',budget)]:
            if saved[key]!=value:raise ValueError('Parallel resume provenance mismatch: '+key)
        previous=json.loads((directory/'run.json').read_text());progress=json.loads((directory/'progress.json').read_text())
        if previous['status']!='paused_at_collector_boundary':raise ValueError('Resume requires a clean saved collector boundary')
        if progress['train_env_steps']!=saved['train_env_steps'] or progress['event']!=saved['event']:
            raise ValueError('Progress passed checkpoint; refusing silent rollback')
        journal=[json.loads(x) for x in (directory/'metrics.jsonl').read_text().splitlines()]
        if journal and journal[-1]['event']+1!=saved['event']:raise ValueError('Metrics passed checkpoint')
        if saved['train_env_steps']>=stop:raise ValueError('Checkpoint already reached requested stop')
        if saved['collector']['num_envs']!=n:raise ValueError('Cannot change num_envs on resume')
    elif (directory/'run.json').exists() or (directory/'metrics.jsonl').exists():
        raise ValueError('Output already exists; choose a new run root or explicit resume')
    seed_all(seed,config)
    normalizer=Normalizer(config);demos=load_demos(config,method,os.environ['SPRED_DATA_ROOT'],normalizer)
    demo_count=normalizer.obs.count;replay=Replay(config['shared']['replay']['capacity_rows'])
    agent=build_agent(config,method,os.environ['SPRED_DEVICE'])
    step=episodes=eval_steps=0;elapsed_prior=0.0;cursor=0;next_episode=n
    observations=[None]*n;buffers=[[] for _ in range(n)];needs_reset=[True]*n;episode_ids=list(range(n))
    timings={key:0.0 for key in ('reset','policy','environment','replay_normalization_her','updates','evaluation','logging','checkpoint')}
    logger=reporter=pool=eval_env=None;handlers={};requested=[];last_eval={};last_success=0.0
    window_actions=[];metadata={'config_sha256':config_sha,'implementation_sha256':implementation['sha256'],
        'gpu':hardware,'local_run_directory':str(directory),'attempt':1,
        'source_status':config['methods'][method]['source_status'],'num_training_envs':n,
        'collector':'cpu_subprocess_batched_policy','parallel_update_schedule':config['execution']['parallel_update_schedule'],
        'paper_protocol_equivalence':'not_bitwise_serial; preserve_global_update_counts; lane_local_HER'}
    if selector:metadata['execution_selection']=selector.describe()
    manifest={**metadata,'method':method,'stage':stage,'training_seed':seed,'budget':budget,'status':'initializing',
              'demo_initial_normalizer_count':demo_count,'demo_rows':0 if demos is None else len(demos),
              'resolved':resolve_method(config,method,stage),'implementation':implementation}
    write_json(directory/'resolved-config.json',manifest['resolved'])
    if not (directory/'task-config.yaml').exists():(directory/'task-config.yaml').write_bytes(Path(config_path).read_bytes())
    try:
        pool=SubprocessEnvironments(config,seed,directory/'env-workers.log')
        manifest['environment_workers']=pool.worker_info
        eval_env=make_env(config,render_mode='rgb_array' if video else None)
        eval_env.reset(seed=seed+config['evaluation']['seed_offset'])
        eval_env.action_space.seed(seed+config['evaluation']['seed_offset'])
        logger=RunLogger(directory,config,method,stage,seed,metadata,
                         resume_id=saved['wandb_run_id'] if saved else None,event=saved['event'] if saved else 0)
        manifest.update(wandb_run_id=logger.run.id,wandb_url=logger.run.url,status='running')
        if saved:
            agent.restore(saved['agent']);normalizer.load_state_dict(saved['normalizer']);replay.load_state_dict(saved['replay'])
            pool.load_state_dict(saved['environments']);restore_environment(eval_env,saved['evaluation_environment'])
            c=saved['collector'];cursor=c['cursor'];next_episode=c['next_episode_id']
            observations=c['observations'];buffers=c['episode_buffers'];needs_reset=c['needs_reset'];episode_ids=c['episode_ids']
            step=saved['train_env_steps'];episodes=saved['episodes'];eval_steps=saved['eval_env_steps']
            elapsed_prior=saved['elapsed_seconds'];timings.update(saved['timings'])
            last_success=c['last_success'];last_eval=c['last_eval'];window_actions=c['window_actions']
            append_json(directory/'events.jsonl',{'kind':'parallel_resume','train_env_steps':step,
                        'checkpoint':str(resume),'checkpoint_sha256':file_hash(resume),'partial_episodes_restored':sum(bool(b) for b in buffers)})
            restore_rng(saved['rng'])
        pool.completed_step_calls=step
        write_json(directory/'run.json',manifest)
        def request_stop(signum,frame):
            if not requested:
                requested.append(signum)
                print('Stop requested; finishing the current collector batch and saving all partial episodes.',flush=True)
        for signum in (signal.SIGINT,signal.SIGTERM):handlers[signum]=signal.signal(signum,request_stop)
        started=time.monotonic()
        reporter=ProgressReporter(directory,method,stage,seed,budget,config['recording']['terminal_interval_seconds'],step,elapsed_prior)
        reporter.update(critic_loss=agent.last_metrics.get('critic_loss'),eval_success_rate=last_eval.get('eval/success_rate'))
        reporter.start()
        print('Parallel training envs={} CPU subprocesses; one GPU learner on physical {} (logical cuda:0). '
              'Step/SPS count ALL lane interactions; evaluation remains 1 independent env.'.format(n,hardware['physical_gpu_uuid']),flush=True)
        while step<stop:
            count=next_batch_size(step,stop,n,cursor,config,method)
            indices=[(cursor+i)%n for i in range(count)]
            tick=time.monotonic();reset_indices=[i for i in indices if needs_reset[i]]
            for i,obs in zip(reset_indices,pool.reset(reset_indices)):
                observations[i]=obs;normalizer.update(obs['observation'],obs['desired_goal']);needs_reset[i]=False
            timings['reset']+=time.monotonic()-tick
            reporter.update(phase='train');tick=time.monotonic();p=config['methods'][method]
            if p['exploration']['random_warmup'] and step<p['exploration']['random_warmup_env_steps']:
                actions=np.asarray(pool.sample(indices))
            else:
                inputs=normalizer.transform(np.asarray([observations[i]['observation'] for i in indices]),
                                            np.asarray([observations[i]['desired_goal'] for i in indices]))
                actions=agent.act_batch(inputs,stochastic=method in ('awac_r','rlpd'))
                if p['exploration']['kind']=='actor_plus_gaussian_then_action_clip':
                    actions=actions+np.random.normal(0,p['exploration']['sigma'],actions.shape)
            actions=np.clip(actions,config['environment']['action_low'],config['environment']['action_high'])
            if selector:
                actions=selector.choose(agent,inputs,np.asarray([observations[i]['observation'] for i in indices]),
                                        np.asarray([observations[i]['desired_goal'] for i in indices]),actions)
            timings['policy']+=time.monotonic()-tick
            tick=time.monotonic();results=pool.step(indices,actions);timings['environment']+=time.monotonic()-tick
            reporter.update(train_env_steps=pool.completed_step_calls)
            for i,action,result in zip(indices,actions,results):
                next_obs,reward,terminated,truncated,info=result;obs=observations[i]
                if not np.isfinite(reward) or not all(np.isfinite(v).all() for v in next_obs.values()):
                    raise FloatingPointError('Nonfinite parallel environment transition')
                tick=time.monotonic();step+=1;episode_id=episode_ids[i]
                replay.add(obs['observation'],action,reward,next_obs['observation'],obs['desired_goal'],
                           terminated,truncated=truncated,episode=episode_id)
                buffers[i].append((obs,action.copy(),next_obs,info,terminated,truncated))
                normalizer.update(next_obs['observation'],obs['desired_goal']);observations[i]=next_obs
                window_actions.append(action.copy())
                if terminated or truncated:
                    if len(buffers[i])!=horizon:raise ValueError('Unexpected early episode end')
                    add_final_her(config,eval_env,buffers[i],replay,normalizer,episode_id)
                    last_success=float(info['is_success']);buffers[i]=[];needs_reset[i]=True
                    episode_ids[i]=next_episode;next_episode+=1;episodes+=1
                timings['replay_normalization_her']+=time.monotonic()-tick
                tick=time.monotonic();desired=expected_counters(config,method,step)['critic_update_rounds']
                if desired>agent.counters['critic_updates']:
                    reporter.update(phase='update')
                    was_activated=getattr(agent,'filter_activated_env_step',None)
                    catch_up_updates(config,method,step,agent,replay,demos,normalizer)
                    if was_activated is None and getattr(agent,'filter_activated_env_step',None) is not None:
                        append_json(directory/'events.jsonl',{
                            'kind':'qfilter_activated',
                            'train_env_steps':agent.filter_activated_env_step,
                            'configured_start_env_steps':config['methods'][method]['loss'].get('filter_start_env_steps',0),
                            'actor_updates':agent.counters['actor_updates'],
                        })
                timings['updates']+=time.monotonic()-tick
                if step%horizon:continue
                evaluate_now=step%config['evaluation']['every_env_steps']==0 or (step==budget and config['evaluation']['force_at_final_step'])
                if not (evaluate_now or step==stop or step==budget or step%log_every==0
                        or step%config['recording']['checkpoint']['every_env_steps']==0):
                    # Thinned W&B/journal rows (recording.log_every_env_steps); progress stays per episode grid.
                    tick=time.monotonic()
                    write_json(directory/'progress.json',{'train_env_steps':step,'event':logger.event,'episode':episodes,
                               'eval_env_steps':eval_steps,'status':'running','collected_env_steps':pool.completed_step_calls})
                    timings['logging']+=time.monotonic()-tick
                    continue
                action_array=np.asarray(window_actions);window_actions=[]
                values={'train_env_steps':step,'train/episodes':episodes,'train/num_envs':n,
                    'train/replay_rows':len(replay),'train/replay_rows_inserted':replay.next_id,
                    'train/normalizer_count':normalizer.obs.count,'train/last_episode_success':last_success,
                    'train/partial_episode_transitions':sum(len(b) for b in buffers),
                    'train/action_bound_fraction':float(np.mean((action_array<=-1)|(action_array>=1))),
                    **{'train/'+k:v for k,v in agent.counters.items()},**{'train/'+k:v for k,v in agent.last_metrics.items()}}
                if selector:values.update(selector.metrics())
                # Losses are read once per logging boundary (one device sync), not per update.
                reporter.update(critic_loss=values.get('train/critic_loss'))
                if evaluate_now:
                    assert step==pool.completed_step_calls,'Evaluation must not trail uncounted physical interactions'
                    reporter.update(phase='evaluation');tick=time.monotonic()
                    capture=video and (step==budget or step in config['recording']['diagnostic_video_env_steps'][stage])
                    path=directory/('evaluation-step{}.mp4'.format(step)) if capture else None
                    last_eval,records=evaluate(agent,normalizer,eval_env,config,seed,step,video_path=path)
                    timings['evaluation']+=time.monotonic()-tick
                    for record in records:append_json(directory/'evaluation.jsonl',record)
                    eval_steps+=last_eval['eval/steps_this_evaluation'];values.update(last_eval)
                    reporter.update(eval_success_rate=last_eval['eval/success_rate'])
                    if capture:
                        with isolated_rng():logger.run.log({'evaluation_video':logger.wandb.Video(str(path),format='mp4')},step=logger.event,commit=False)
                elapsed=elapsed_prior+time.monotonic()-started
                values.update({'eval/env_steps_total':eval_steps,'system/sps':step/max(elapsed,1e-9),
                               'system/sps_recent_10s':reporter.recent_sps,'system/elapsed_seconds':elapsed,
                               **{'timing/'+k+'_seconds':v for k,v in timings.items()}})
                tick=time.monotonic();logger.log(values)
                write_json(directory/'progress.json',{'train_env_steps':step,'event':logger.event,'episode':episodes,
                           'eval_env_steps':eval_steps,'status':'running','collected_env_steps':pool.completed_step_calls})
                timings['logging']+=time.monotonic()-tick
            cursor=(cursor+count)%n
            assert step==pool.completed_step_calls
            final=step==budget
            if final or step==stop or requested or step%config['recording']['checkpoint']['every_env_steps']==0:
                reporter.update(phase='checkpoint');tick=time.monotonic()
                state={'schema_version':2,'method':method,'stage':stage,'training_seed':seed,'budget':budget,
                    'config_sha256':config_sha,'implementation_sha256':implementation['sha256'],'hardware':hardware,
                    'train_env_steps':step,'episodes':episodes,'eval_env_steps':eval_steps,
                    'elapsed_seconds':elapsed_prior+time.monotonic()-started,'event':logger.event,'wandb_run_id':logger.run.id,
                    'agent':agent.checkpoint_state(),'normalizer':normalizer.state_dict(),'replay':replay.state_dict(),
                    'rng':rng_state(),'environments':pool.state_dict(),'evaluation_environment':environment_state(eval_env),
                    'timings':timings.copy(),'last_sampling':agent.last_sampling,'replay_digest':replay.digest(),
                    'collector':{'num_envs':n,'cursor':cursor,'next_episode_id':next_episode,'observations':observations,
                        'episode_buffers':buffers,'needs_reset':needs_reset,'episode_ids':episode_ids,
                        'last_success':last_success,'last_eval':last_eval,'window_actions':window_actions}}
                index=save_checkpoint(directory/'checkpoints',state,final=final)
                timings['checkpoint']+=time.monotonic()-tick
                append_json(directory/'events.jsonl',{'kind':'parallel_checkpoint',**index,
                            'partial_episode_transitions':sum(len(b) for b in buffers)})
            if requested:
                append_json(directory/'events.jsonl',{'kind':'graceful_collector_pause','signal':requested[0],'train_env_steps':step})
                break
        expected=expected_counters(config,method,step)
        for key,reference in [('critic_updates','critic_update_rounds'),('actor_updates','actor_updates'),
                              ('target_updates','target_updates'),('temperature_updates','temperature_updates')]:
            if agent.counters[key]!=expected[reference]:raise ValueError('Parallel schedule mismatch: '+key)
        manifest.update(status='completed' if step==budget else 'paused_at_collector_boundary',train_env_steps=step,
            eval_env_steps=eval_steps,counters=agent.counters,replay_digest=replay.digest(),
            elapsed_seconds=elapsed_prior+time.monotonic()-started,timings=timings,last_sampling=agent.last_sampling,
            normalizer_count=normalizer.obs.count,completed_episodes=episodes,
            partial_episode_transitions=sum(len(b) for b in buffers),her_rows_inserted=replay.next_id-step,
            physical_training_interactions=pool.completed_step_calls,
            cpu_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            cuda_peak_allocated_bytes=agent.peak_device_memory(),
            engineering_result='parallel_execution_only_not_serial_s3_or_paper_acceptance',**last_eval)
        if method=='qfilter':
            manifest['filter_start_env_steps']=config['methods'][method]['loss'].get('filter_start_env_steps',0)
            manifest['filter_activated_env_step']=getattr(agent,'filter_activated_env_step',None)
        write_json(directory/'run.json',manifest)
        write_json(directory/'progress.json',{'train_env_steps':step,'event':logger.event,'episode':episodes,
                   'eval_env_steps':eval_steps,'status':manifest['status'],'collected_env_steps':pool.completed_step_calls})
        reporter.close(phase=manifest['status']);reporter=None
        logger.publish([directory/name for name in ('run.json','resolved-config.json','task-config.yaml','evaluation.jsonl',
                       'terminal-progress.jsonl','checkpoints/index.json')],
                       {'num_envs':n,'train_env_steps':step,'full_replay_checkpoint_storage':'local_path_and_sha256_in_index'})
        logger.finish({'execution_status':manifest['status'],'final_train_env_steps':step,'final_eval_env_steps':eval_steps,
                       **{'final_'+k:v for k,v in agent.counters.items()},**last_eval})
        return manifest
    except BaseException as error:
        failure={'kind':'parallel_incident','processed_train_env_steps':step,
                 'acknowledged_physical_step_calls':pool.completed_step_calls if pool else 0,
                 'error_type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),
                 'note':'A failed in-flight batch may include additional unacknowledged interactions; never silently roll back.'}
        append_json(directory/'events.jsonl',failure);manifest.update(status='failed',incident=failure)
        write_json(directory/'run.json',manifest)
        if logger:logger.finish({'execution_status':'failed','incident':failure},failed=True)
        raise
    finally:
        if reporter is not None:reporter.close(phase='failed')
        for signum,handler in handlers.items():signal.signal(signum,handler)
        if pool is not None:pool.close()
        if eval_env is not None:eval_env.close()
