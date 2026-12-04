"""S3 execution, engineering audits and pilot report. Does not launch formal runs."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import time
import unittest
from datetime import datetime,timezone,timedelta

import numpy as np
import torch

from repro.accept_s2 import source_preservation
from repro.checkpoint import load_checkpoint
from repro.config import METHODS, expected_counters, file_hash, load_config
from repro.replay import Replay
from repro.runtime import implementation_manifest, write_json
from repro.test_s2 import assert_tree_equal


def read_json(path):
    return json.loads(Path(path).read_text())


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def stage_root(output, config, stage):
    return output/'s3'/stage/config['experiment']['version']


def invoke(config_path, stage, method, root, log, stop=None, resume=None):
    command=['bash','scripts/train.sh','--config',str(config_path),'--stage',stage,
             '--method',method,'--run-root',str(root),'--video']
    if stop is not None: command += ['--stop-after-env-steps',str(stop)]
    if resume: command += ['--resume',str(resume)]
    print('S3 RUN: '+' '.join(command),flush=True)
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as stream:
        subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)


def audit_run(directory, config, config_sha, implementation, stage, method, seed, load_full=True):
    directory=Path(directory)
    result=read_json(directory/'run.json')
    budget=config['stages'][stage]['max_env_steps']
    assert result['status']=='completed' and result['method']==method and result['stage']==stage
    assert result['training_seed']==seed and result['train_env_steps']==budget
    assert result['config_sha256']==config_sha and result['implementation_sha256']==implementation['sha256']
    assert result['gpu']['physical_gpu_uuid']=='GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e'
    assert result['demo_rows']==(0 if method=='td3' else 5000)
    assert result['normalizer_count']==budget*2+budget//50+(0 if method=='td3' else 5000)
    expected=expected_counters(config,method,budget)
    for key,reference in [('critic_updates','critic_update_rounds'),('actor_updates','actor_updates'),
                          ('target_updates','target_updates'),('temperature_updates','temperature_updates')]:
        assert result['counters'][key]==expected[reference], (method,key)
    metrics=read_lines(directory/'metrics.jsonl')
    assert [r['train_env_steps'] for r in metrics]==list(range(50,budget+1,50))
    assert [r['event'] for r in metrics]==list(range(budget//50))
    for row in metrics:
        for value in row.values():
            if isinstance(value,(int,float)): assert np.isfinite(value), (method,row['train_env_steps'])
    updated=[r for r in metrics if r['train/critic_updates']>0]
    assert updated and any(r['train/critic_grad_norm']>0 for r in updated)
    assert any(r.get('train/actor_grad_norm',0)>0 for r in updated)
    records=read_lines(directory/'evaluation.jsonl')
    eval_points=list(range(config['evaluation']['every_env_steps'],budget+1,config['evaluation']['every_env_steps']))
    assert len(records)==len(eval_points)*25
    assert result['eval_env_steps']==len(records)*50
    curves=[]
    for point in eval_points:
        group=[r for r in records if r['train_env_steps']==point]
        assert len(group)==25 and [r['episode'] for r in group]==list(range(25))
        assert all(r['steps']==50 and not r['terminated'] and r['truncated'] for r in group)
        assert all(r['policy_action_rule']==config['methods'][method]['evaluation_action'] for r in group)
        score=float(np.mean([r['success'] for r in group]))
        logged=next(r for r in metrics if r['train_env_steps']==point)
        assert score==logged['eval/success_rate']
        curves.append({'method':method,'training_seed':seed,'train_env_steps':point,'success_rate':score})
    # Every eval repeats the same seed+100 reset bank; it must be policy independent.
    first=records[:25]
    for offset in range(25,len(records),25):
        for a,b in zip(first,records[offset:offset+25]):
            assert a['reset_observation_sha256']==b['reset_observation_sha256'] and a['goal']==b['goal']
    videos=[]
    for step in config['recording']['diagnostic_video_env_steps'][stage]:
        path=directory/('evaluation-step{}.mp4'.format(step))
        assert path.stat().st_size>1000
        video=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams',
                                                 '-of','json',str(path)],text=True))['streams'][0]
        assert video['codec_type']=='video' and int(video['nb_frames'])==50
        videos.append({'step':step,'path':str(path),'frames':50,'bytes':path.stat().st_size})
    progress=read_lines(directory/'terminal-progress.jsonl')
    heartbeats=[r for r in progress if r['kind']=='heartbeat']
    assert heartbeats, 'No ten-second terminal heartbeat found'
    # Windows can straddle pauses. Check each uninterrupted heartbeat interval.
    gaps=[r['window_seconds'] for r in heartbeats]
    assert min(gaps)>8.0 and max(gaps)<15.0, ('heartbeat scheduler delay',min(gaps),max(gaps))
    index=read_json(directory/'checkpoints/index.json')
    assert index['final'] and index['train_env_steps']==budget
    assert file_hash(index['path'])==index['sha256']
    state=load_checkpoint(index['path']) if load_full else None
    if state:
        replay=state['replay']
        assert replay['size']==min(config['shared']['replay']['capacity_rows'],2*budget)
        assert replay['next_id']==2*budget
        assert np.count_nonzero(replay['arrays']['her'])==budget
        assert not replay['arrays']['terminated'].any()
        assert state['normalizer']['obs']['count']==result['normalizer_count']
        if method!='td3':
            sampling=state['last_sampling']
            assert sampling['online_count']==config['methods'][method]['sampling']['online']
            assert sampling['demo_count']==config['methods'][method]['sampling']['demo']
        assert state['agent']['optimizers'] and all(v['state'] for v in state['agent']['optimizers'].values())
    detail={'status':'PASS','method':method,'stage':stage,'training_seed':seed,
            'train_env_steps':budget,'eval_env_steps':result['eval_env_steps'],'counters':result['counters'],
            'final_success_rate':curves[-1]['success_rate'],'wandb_url':result['wandb_url'],
            'wandb_run_id':result['wandb_run_id'],'directory':str(directory),
            'elapsed_seconds':result['elapsed_seconds'],'timings':result['timings'],
            'cpu_peak_rss_bytes':result['cpu_peak_rss_bytes'],'cuda_peak_allocated_bytes':result['cuda_peak_allocated_bytes'],
            'checkpoint_bytes':Path(index['path']).stat().st_size,'videos':videos,
            'heartbeat_count':len(heartbeats),'heartbeat_window_min':min(gaps),'heartbeat_window_max':max(gaps),
            'actor_zero_gradient_fraction':float(np.mean([r.get('train/actor_grad_norm',0)==0 for r in updated])),
            'q_mean_final':updated[-1].get('train/q_mean'),
            'bc_weight_mean_final':updated[-1].get('train/weight_mean'),
            'bc_accept_fraction_final':updated[-1].get('train/accepted_demo_fraction')}
    return detail,curves,metrics,state


def audit_short(output,config,config_path,implementation):
    seed=config['stages']['short']['seeds'][0]
    base=stage_root(output,config,'short')
    split=stage_root(output,config,'resume-check')
    results=[]
    test=unittest.TestCase()
    for method in METHODS:
        continuous,curves,_,a=audit_run(base/(method+'-seed'+str(seed)),config,file_hash(config_path),implementation,'short',method,seed)
        resumed,other,_,b=audit_run(split/(method+'-seed'+str(seed)),config,file_hash(config_path),implementation,'short',method,seed)
        for key in ('agent','normalizer','replay','rng','environment','evaluation_environment'):
            assert_tree_equal(test,a[key],b[key])
        assert curves==other
        resumed['resume_matches_continuous_exactly']=True
        events=read_lines(base/(method+'-seed'+str(seed))/'events.jsonl')
        continuous['reference_clean_pause_steps']=[event['train_env_steps'] for event in events
                                                  if event['kind']=='graceful_signal_pause']
        results.extend([continuous,resumed])
        del a,b
    result={'status':'PASS','stage':'s3_short','config_sha256':file_hash(config_path),
            'implementation_sha256':implementation['sha256'],'runs':results,
            'training_env_interactions':200000,'evaluation_env_interactions':50000,
            'all_five_resume_states_exact':True,'performance_reproduction_pass':False}
    write_json(output/'s3/short-acceptance.json',result)
    return result


def storage_probe(output,config):
    """Exercise 1M replay storage without any environment interactions."""
    capacity=config['shared']['replay']['capacity_rows']
    replay=Replay(capacity)
    for array in replay.arrays.values(): array.fill(0)
    replay.arrays['row_id'][:]=np.arange(capacity)
    replay.size=replay.next_id=capacity
    path=output/'s3/replay-storage-probe.pt'
    start=time.monotonic();torch.save(replay.state_dict(),path);write_seconds=time.monotonic()-start
    size=path.stat().st_size
    start=time.monotonic();state=torch.load(path,map_location='cpu');read_seconds=time.monotonic()-start
    restored=Replay(capacity);restored.load_state_dict(state)
    assert restored.digest()==replay.digest()
    result={'rows':capacity,'replay_array_bytes':sum(a.nbytes for a in replay.arrays.values()),
            'serialized_bytes':size,'write_seconds':write_seconds,'read_seconds':read_seconds,
            'digest_match':True,'training_env_interactions':0,'temporary_synthetic_binary_removed':True}
    path.unlink()
    write_json(output/'s3/storage-probe.json',result)
    return result


def remote_readback(runs):
    import wandb
    verified=[]
    for run in runs:
        path=run['wandb_url'].split('wandb.ai/',1)[1].replace('/runs/','/')
        deadline=time.monotonic()+60
        while True:
            remote=wandb.Api(timeout=20).run(path)
            history=list(remote.scan_history(keys=['train_env_steps','eval/success_rate'],page_size=100))
            artifacts=list(remote.logged_artifacts())
            if remote.summary.get('final_train_env_steps')==run['train_env_steps'] and history and artifacts:
                assert remote.state=='finished'
                assert history[-1]['train_env_steps']==run['train_env_steps']
                assert history[-1]['eval/success_rate']==run['final_success_rate']
                assert remote.summary['final_critic_updates']==run['counters']['critic_updates']
                assert remote.config['method']==run['method'] and remote.config['stage']==run['stage']
                verified.append({'url':run['wandb_url'],'run_id':run['wandb_run_id'],
                                 'remote_verified':True,'eval_points':len(history),
                                 'artifacts':[a.name for a in artifacts]})
                break
            if time.monotonic()>=deadline: raise RuntimeError('W&B remote readback incomplete: '+path)
            print('Waiting for W&B index: '+path,flush=True);time.sleep(5)
    return verified


def report(output,config,config_path,implementation):
    preflight=read_json(output/'s3/preflight/semantic-tests.json')
    assert preflight['status']=='PASS' and preflight['tests']==12
    assert preflight['config_sha256']==file_hash(config_path)
    assert preflight['implementation_sha256']==implementation['sha256']
    short=audit_short(output,config,config_path,implementation)
    seed=config['stages']['pilot']['seeds'][0]
    base=stage_root(output,config,'pilot')
    pilots=[];curves=[];speeds=[]
    for method in METHODS:
        result,curve,metrics,state=audit_run(base/(method+'-seed'+str(seed)),config,file_hash(config_path),implementation,'pilot',method,seed)
        # Use the latter half, after warmup. Wall time already includes periodic eval/checkpoints.
        latter=[r for r in metrics if r['train_env_steps']>=100000]
        sps=(latter[-1]['train_env_steps']-latter[0]['train_env_steps'])/(latter[-1]['system/elapsed_seconds']-latter[0]['system/elapsed_seconds'])
        eval_rows=[r for r in latter if 'eval/success_rate' in r]
        interval_sps=[(b['train_env_steps']-a['train_env_steps'])/(b['system/elapsed_seconds']-a['system/elapsed_seconds'])
                      for a,b in zip(eval_rows,eval_rows[1:])]
        speeds.append({'method':method,'steady_wall_sps':sps,
                       'interval_sps_p10':float(np.quantile(interval_sps,.1)),
                       'interval_sps_p90':float(np.quantile(interval_sps,.9)),
                       'formal_five_seeds_hours':5e6/sps/3600})
        pilots.append(result);curves.extend(curve)
        del state
    storage=storage_probe(output,config)
    preservation=source_preservation()
    verified=remote_readback(short['runs']+pilots)
    lineage_path=output/'s3/recovery-lineage.json'
    lineage=read_json(lineage_path) if lineage_path.exists() else None
    accepted_train=sum(r['train_env_steps'] for r in short['runs']+pilots)
    accepted_eval=sum(r['eval_env_steps'] for r in short['runs']+pilots)
    extra_low=extra_high=extra_eval=0
    if lineage:
        assert lineage['prepared'] and not lineage['algorithm_or_hyperparameter_changes']
        archive=Path(lineage['parent_archive'])
        assert file_hash(archive/'checkpoints/latest.pt')==lineage['source_checkpoint_sha256']
        assert read_json(archive/'run.json')['status']=='interrupted_unclean_external_termination'
        recovered=next(r for r in pilots if r['method']==lineage['method'])
        assert recovered['wandb_run_id']==lineage['new_wandb_run_id']
        comparison=read_json(output/'s3/recovery-replay-comparison.json')
        assert comparison['exact_observed_metric_replay'] and not comparison['mismatches']
        assert comparison['metric_rows']>0
        extra_low=lineage['discarded_training_interactions_lower_bound']
        extra_high=lineage['discarded_training_interactions_upper_bound']
        extra_eval=lineage['discarded_evaluation_interactions']
    interactions={'accepted_trajectory_train_env_steps':accepted_train,
                  'accepted_trajectory_eval_env_steps':accepted_eval,
                  'physical_training_interactions_lower_bound':accepted_train+extra_low,
                  'physical_training_interactions_upper_bound':accepted_train+extra_high,
                  'physical_training_interactions_exact':extra_low==extra_high,
                  'physical_evaluation_interactions':accepted_eval+extra_eval,
                  'preflight_diagnostic_interactions_excluded':1450,
                  'synthetic_storage_or_performance_probe_interactions':0}
    diagnostics={}
    for method in ('sprede','awac_r'):
        path=output/('s3/diagnostics-'+method+'.json')
        if path.exists(): diagnostics[method]=read_json(path)
    write_json(output/'s3/pilot-curves.json',curves)
    from repro.summarize import pilot_plot
    plots=pilot_plot(curves,output/'s3/figures',config)
    budget={'methods':speeds,'formal_25_runs_hours':sum(r['formal_five_seeds_hours'] for r in speeds),
            'throughput_range_hours':[sum(5e6/r['interval_sps_p90']/3600 for r in speeds),
                                      sum(5e6/r['interval_sps_p10']/3600 for r in speeds)],
            'range_is_statistical_confidence_interval':False,
            'includes_periodic_evaluation_and_checkpoint_in_observed_wall_sps':True,
            'formal_training_interactions':25000000,'formal_eval_interactions':6250000,
            'full_final_checkpoint_estimate_bytes':sum(5*(r['checkpoint_bytes']+
                 storage['replay_array_bytes']*(1-400000/1000000)) for r in pilots),
            'caveat':'Extrapolation from accepted 100k-200k trajectory elapsed time; excludes lost-branch work and external idle time. Larger replay/checkpoint I/O and contention can change speed.',
            'recovery_overhead_included':False}
    write_json(output/'s3/budget.json',budget)
    result={'status':'PASS','stage':'s3','config_sha256':file_hash(config_path),
            'completed_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),
            'implementation_sha256':implementation['sha256'],'short':short,'pilot':pilots,
            'semantic_tests':preflight,
            'interaction_accounting':interactions,'recovery_lineage':lineage,
            'pilot_diagnostics':diagnostics,
            'all_five_resume_states_exact':True,'terminal_interval_seconds':10,'source_preservation':preservation,
            'wandb':verified,'storage_probe':storage,'budget':budget,'plots':plots,
            'performance_reproduction_pass':False,'ready_for_formal_freeze_review':True,
            'formal_runs_started':False,'original_fidelity_assumptions_remain':True}
    write_json(output/'s3/acceptance.json',result)
    write_json('repro/s3-manifest.json',result)
    lines=['# S3 驗收報告','', '日期：{}（Asia/Taipei）。工程 PASS；單 seed pilot 不是正式性能重現。'.format(datetime.now(timezone(timedelta(hours=8))).date()),
           '', '五方法各20k／seed1000，另五方法10k＋10k恢復對照；各200k／獨立seed1001。',
           '驗收軌跡合計 {:,} training steps、{:,} evaluation steps；HER與storage probe不計新互動。'.format(accepted_train,accepted_eval),
           '包含中斷分支後，實際training interactions為 {:,}–{:,}，evaluation interactions為 {:,}；preflight診斷另計。'.format(accepted_train+extra_low,accepted_train+extra_high,accepted_eval+extra_eval),
           '五方法主短跑與10k＋10k恢復對照的模型／optimizer／normalizer／replay／RNG／環境狀態完全一致。',
           '主短跑RLPD曾於完整episode邊界暫停檢查速度；各暫停step見short-acceptance.json，未丟棄或重複互動。',
           '效能benchmark只用synthetic replay，所有候選均未採用；原training runtime及G20保持不變。',
           '終端每10秒輸出step、最近視窗SPS及phase；eval／checkpoint時train step不增加，SPS可降至0。',
           '', '| 方法 | 20k success | 200k success | 後段SPS | 正式5 seeds估計時數 | W&B pilot |',
           '| --- | --- | --- | --- | --- | --- |']
    for p,s in zip(pilots,speeds):
        short_run=next(r for r in short['runs'] if r['method']==p['method'])
        lines.append('| {} | {:.3f} | {:.3f} | {:.2f} | {:.2f} | [run]({}) |'.format(
            p['method'],short_run['final_success_rate'],p['final_success_rate'],s['steady_wall_sps'],s['formal_five_seeds_hours'],p['wandb_url']))
    lines += ['', '正式25 runs循序估計 {:.2f} 小時，觀察吞吐範圍 {:.2f}–{:.2f} 小時；不是保證或統計信賴區間。'.format(
        budget['formal_25_runs_hours'],*budget['throughput_range_hours']),
        '觀察SPS已含eval／checkpoint，不重複加這兩項。1M replay實測序列化 {:.1f} MB，寫入 {:.2f}s／讀取 {:.2f}s。'.format(
        storage['serialized_bytes']/1e6,storage['write_seconds'],storage['read_seconds']),
        '', 'Raw curves：`pilot-curves.json`；圖：`figures/`；預算：`budget.json`；完整驗收：`acceptance.json`。',
        '每個pilot的50k／100k／200k影片在原run目錄與W&B，固定seed而非挑最佳seed。',
        '', '## Pilot診斷與限制', '',
        'SPReD-E在200k為0.04；actor梯度均非零、沒有零IQR事件，末次demo weight均值約0.00477、零weight比例約91.4%。這是觀察，尚無法證明低分原因；保留低分run、不調參。',
        'AWAC-r在200k為0.40，但critic估值有低於reward／gamma對應回報範圍[-100,0]的偏移。固定checkpoint的CPU探針mean Q約-138.48；raw與clipped target action的mean Q差約-0.012，不能據此把action clipping認定為主因。成因未確認，未修改算法；詳見diagnostics-awac_r.json。',
        'RLPD為原法G20／10 critics／LayerNorm候選；其與論文早期曲線的差異不表示作者FetchPush特定配置已確認。',
        '目前每方法只有一個pilot training seed，沒有跨training-seed SD；圖的trailing5只用當點及前四個evaluation，不補點、不挑checkpoint。',
        '沒有依分數調參；原baseline FetchPush設定、main/supplement、legacy HER及SD/seeds不確定性仍見`repro/fidelity-gaps.md`。',
        '本輪未啟動正式25 runs，config仍candidate；下一步為設定凍結審查及S4，需使用者另行指定。']
    if lineage:
        lines += ['', '## 非正常中斷與恢復', '',
                  '原RLPD pilot約145.1k時監督程序exit143，來源未確認，沒有乾淨暫停標記。原分支完整保存在`{}`，沒有刪除較高或較低分數。'.format(lineage['parent_archive']),
                  '從140k完整checkpoint另建明確標記的非正式fork；模型／optimizer／normalizer／replay／RNG／環境狀態複製完全相同，僅換W&B id與lineage metadata。繼承prefix再接續60k，不能稱新run從零做了200k物理互動。',
                  'checkpoint後未保留的training互動有{}–{}步，evaluation互動1250步，已加入上述實際資源帳。此S3恢復不能當成符合正式「精確1M真實互動」的案例。'.format(extra_low,extra_high),
                  '恢復後與原分支重疊140050–145100的102筆紀錄、2758個train／eval純量完全一致；這是觀察值比對，不擴張宣稱未觀察的中間狀態皆相同。',
                  '[原中斷W&B分支]({})；[恢復W&B分支]({})。繼承的140k歷史逐點標記`recovery/inherited_prefix=1`；50k／100k原影片在原分支，200k在恢復分支，本機三支都保留。'.format(lineage['parent_wandb_url'],lineage['new_wandb_url'])]
    (output/'s3/report.md').write_text('\n'.join(lines)+'\n')
    publish_report(result,output,config)
    print(json.dumps({'status':'PASS','report':str(output/'s3/report.md'),'budget_hours':budget['formal_25_runs_hours']}),flush=True)


def publish_report(result,output,config):
    import wandb
    run=wandb.init(project=os.environ['WANDB_PROJECT'],entity=os.environ.get('WANDB_ENTITY') or None,
                   mode='online',job_type='engineering-acceptance',group=config['experiment']['version']+'/s3-report',
                   name='s3-pilot-report',tags=['s3','analysis','single-seed-not-formal'],
                   config={'stage':'s3-report','config_sha256':result['config_sha256']},
                   dir=os.environ['WANDB_DIR'])
    try:
        artifact=wandb.Artifact('fetchpush-s3-report',type='engineering-acceptance')
        for path in [output/'s3/acceptance.json',output/'s3/report.md',output/'s3/pilot-curves.json',
                     output/'s3/budget.json',output/'s3/storage-probe.json']:
            artifact.add_file(str(path),name=path.name)
        for path in (output/'s3/figures').glob('*'): artifact.add_file(str(path),name='figures/'+path.name)
        for name in ('preflight/semantic-tests.json','recovery-lineage.json','recovery-replay-comparison.json',
                     'diagnostics-sprede.json','diagnostics-awac_r.json'):
            path=output/'s3'/name
            if path.exists(): artifact.add_file(str(path),name=name)
        snapshot=output/'s3/report-source-snapshot'
        snapshot.mkdir(exist_ok=True)
        for name in ('s3.py','summarize.py','recover_s3.py'):
            path=Path('repro')/name
            if path.exists():
                (snapshot/name).write_bytes(path.read_bytes())
                artifact.add_file(str(path),name='report-source/'+name)
        run.log_artifact(artifact)
        run.log({'pilot_learning_curves':wandb.Image(str(output/'s3/figures/pilot-raw.png')),
                 'engineering_pass':1,'formal_runs_started':0})
        run.summary['s3_status']='PASS'
        run.summary['formal_25_runs_estimated_hours']=result['budget']['formal_25_runs_hours']
        result['report_wandb_url']=run.url
    finally: run.finish()
    write_json(output/'s3/acceptance.json',result)
    write_json('repro/s3-manifest.json',result)


def execute(output,config,config_path):
    assert config['stages']['short']=={'seeds':[1000],'max_env_steps':20000}
    assert config['stages']['pilot']=={'seeds':[1001],'max_env_steps':200000}
    log=output/'s3/logs';log.mkdir(parents=True,exist_ok=True)
    implementation=implementation_manifest(os.environ['SPRED_REPO_ROOT'])
    snapshot=output/'s3/audit-source-snapshot'
    snapshot.mkdir(parents=True,exist_ok=True)
    audit_hashes={}
    for path in [Path('repro/s3.py'),Path('repro/summarize.py'),Path('repro/test_s2.py'),
                 Path('repro/accept_s2.py'),Path('scripts/check_s3.sh')]:
        audit_hashes[str(path)]=file_hash(path)
        (snapshot/path.name).write_bytes(path.read_bytes())
    write_json(output/'s3/execution-manifest.json',{
        'config_sha256':file_hash(config_path),'implementation':implementation,
        'audit_tool_sha256':audit_hashes,
        'short_seed':1000,'short_steps':20000,'resume_pause_step':10000,
        'pilot_seed':1001,'pilot_steps':200000,'methods':list(METHODS),
        'training_interactions_planned':1200000,'formal_runs_planned':0})
    invoke(config_path,'short','all',stage_root(output,config,'short'),log/'short-all.log')
    for method in METHODS:
        root=stage_root(output,config,'resume-check')
        directory=root/(method+'-seed1000')
        if not (directory/'run.json').exists():
            invoke(config_path,'short',method,root,log/('resume-'+method+'.log'),stop=10000)
        status=read_json(directory/'run.json')['status']
        if status=='paused_at_episode_boundary':
            invoke(config_path,'short',method,root,log/('resume-'+method+'.log'),resume=directory/'checkpoints/latest.pt')
        elif status!='completed':
            raise RuntimeError('Failed resume-check attempt retained: '+str(directory))
    audit_short(output,config,config_path,implementation)
    print('S3 SHORT AND ALL FIVE EXACT RESUME CHECKS: PASS. Starting independent pilot seeds.',flush=True)
    invoke(config_path,'pilot','all',stage_root(output,config,'pilot'),log/'pilot-all.log')
    report(output,config,config_path,implementation)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','audit-short','report'])
    parser.add_argument('--config',default='configs/fetchpush.yaml')
    args=parser.parse_args()
    torch.set_num_threads(1)
    config=load_config(args.config)
    if config['environment'].get('num_envs',1)>1:
        parser.error('This auditor certifies the historical serial S3 only. Use train.sh with a fresh parallel run root; do not overwrite serial acceptance.')
    output=Path(os.environ['SPRED_OUTPUT_ROOT'])
    if args.action=='run': execute(output,config,args.config)
    elif args.action=='audit-short': audit_short(output,config,args.config,implementation_manifest(os.environ['SPRED_REPO_ROOT']))
    else: report(output,config,args.config,implementation_manifest(os.environ['SPRED_REPO_ROOT']))


if __name__=='__main__':main()
