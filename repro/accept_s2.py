"""Verify S2 locally and by W&B readback, optionally running 1k-step interfaces."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from repro.checkpoint import load_checkpoint
from repro.config import METHODS, expected_counters, file_hash, load_config
from repro.runtime import implementation_manifest, write_json


def source_preservation():
    before=json.loads(Path('artifacts/s0/source-before.json').read_text())
    for path,sha in before['tracked_sha256'].items():
        assert file_hash(path)==sha, 'Original tracked file changed: '+path
    old=json.loads(Path('artifacts/s0/existing-environments-before.json').read_text())
    for environment in old:
        directory=Path(environment['prefix'])/'conda-meta'
        current={p.name:file_hash(p) for p in directory.iterdir() if p.is_file()}
        assert current==environment['metadata_sha256'], 'Old Conda metadata changed'
    return {'original_tracked_files_unchanged':len(before['tracked_sha256']),
            'old_conda_environments_unchanged':len(old), 'head':before['head']}


def read_run(directory,config,method,seed,implementation):
    directory=Path(directory)
    result=json.loads((directory/'run.json').read_text())
    assert result['status']=='completed' and result['stage']=='interface'
    assert result['method']==method and result['training_seed']==seed
    assert result['config_sha256']==file_hash('configs/fetchpush.yaml')
    assert result['implementation_sha256']==implementation['sha256']
    assert result['train_env_steps']==1000 and result['eval_env_steps']==1250
    assert result['demo_initial_normalizer_count']==(0 if method=='td3' else 5000)
    assert result['demo_rows']==(0 if method=='td3' else 5000)
    assert result['normalizer_count']==(2020 if method=='td3' else 7020)
    expected=expected_counters(config,method,1000)
    assert result['counters']['critic_updates']==expected['critic_update_rounds']
    assert result['counters']['actor_updates']==expected['actor_updates']
    lines=[json.loads(row) for row in (directory/'metrics.jsonl').read_text().splitlines()]
    assert [r['train_env_steps'] for r in lines]==list(range(50,1001,50))
    assert [r['event'] for r in lines]==list(range(20))
    assert lines[-1]['train/replay_rows_inserted']==2000
    records=[json.loads(row) for row in (directory/'evaluation.jsonl').read_text().splitlines()]
    assert len(records)==25 and sum(r['steps'] for r in records)==1250
    assert all(r['train_env_steps']==1000 for r in records)
    assert np.mean([r['success'] for r in records])==result['eval/success_rate']
    index=json.loads((directory/'checkpoints/index.json').read_text())
    assert index['final'] and index['train_env_steps']==1000
    assert file_hash(index['path'])==index['sha256']
    checkpoint=load_checkpoint(index['path'])
    assert checkpoint['train_env_steps']==1000 and checkpoint['replay_digest']==result['replay_digest']
    return result,checkpoint


def remote_readback(results):
    import wandb
    verified=[]
    for result in results:
        url=result['wandb_url']
        path=url.split('wandb.ai/',1)[1].replace('/runs/','/')
        deadline=time.monotonic()+60
        while True:
            remote=wandb.Api(timeout=20).run(path)
            histories=list(remote.scan_history(keys=['train_env_steps','eval/success_rate'],page_size=30))
            artifacts=list(remote.logged_artifacts())
            if remote.summary.get('final_train_env_steps')==1000 and histories and artifacts:
                assert remote.state=='finished'
                assert histories[-1]['train_env_steps']==1000
                assert histories[-1]['eval/success_rate']==result['eval/success_rate']
                assert remote.config['config_sha256']==result['config_sha256']
                assert remote.config['implementation_sha256']==result['implementation_sha256']
                assert remote.config['method']==result['method']
                assert remote.summary.get('final_critic_updates')==result['counters']['critic_updates']
                verified.append({'method':result['method'],'run_id':result['wandb_run_id'],'url':url,
                                 'remote_readback_verified':True,'artifacts':[a.name for a in artifacts]})
                break
            if time.monotonic()>=deadline:
                raise RuntimeError('W&B remote metrics/artifacts not verified: '+url)
            print('Waiting for W&B remote index: '+result['wandb_run_id'],flush=True)
            time.sleep(5)
    return verified


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-interface',action='store_true')
    parser.add_argument('--interface-root')
    parser.add_argument('--resume-root')
    args=parser.parse_args()
    config=load_config('configs/fetchpush.yaml')
    output=Path(os.environ['SPRED_OUTPUT_ROOT'])
    base=Path(args.interface_root or output/'s2/interface'/config['experiment']['version']).resolve()
    split=Path(args.resume_root or output/'s2/resume'/config['experiment']['version']).resolve()
    python=str(Path(os.environ['SPRED_ENV_PREFIX'])/'bin/python')
    seed=config['stages']['interface']['seeds'][0]
    if args.run_interface:
        command=[python,'-m','repro.launch','--config','configs/fetchpush.yaml','--stage','interface']
        subprocess.run(command+['--method','all','--run-root',str(base),'--video'],check=True)
        resumed=split/('awac_r-seed'+str(seed))
        if not (resumed/'run.json').exists():
            subprocess.run(command+['--method','awac_r','--run-root',str(split),
                                    '--stop-after-env-steps','500','--video'],check=True)
        status=json.loads((resumed/'run.json').read_text())['status']
        if status=='paused_at_episode_boundary':
            subprocess.run(command+['--method','awac_r','--run-root',str(split),'--resume',
                                    str(resumed/'checkpoints/latest.pt'),'--video'],check=True)
        elif status!='completed':
            raise RuntimeError('Resume acceptance attempt failed; retain it and use a new --resume-root')
    semantic=json.loads((output/'s2/semantic-tests.json').read_text())
    assert semantic['status']=='PASS' and semantic['tests']==12
    implementation=implementation_manifest(os.environ['SPRED_REPO_ROOT'])
    assert semantic['implementation_sha256']==implementation['sha256']
    assert semantic['config_sha256']==file_hash('configs/fetchpush.yaml')
    results=[];checkpoints={}
    for method in METHODS:
        result,checkpoint=read_run(base/(method+'-seed'+str(seed)),config,method,seed,implementation)
        results.append(result);checkpoints[method]=checkpoint
        assert (Path(result['local_run_directory'])/'evaluation-step1000.mp4').stat().st_size>1000
    result,resumed=read_run(split/('awac_r-seed'+str(seed)),config,'awac_r',seed,implementation)
    # Includes optimizer state and RNG, not merely similarly performing policies.
    from repro.test_s2 import assert_tree_equal
    import unittest
    test=unittest.TestCase()
    continuous=checkpoints['awac_r']
    for key in ('agent','normalizer','replay','rng','environment','evaluation_environment'):
        assert_tree_equal(test,continuous[key],resumed[key])
    assert continuous['replay_digest']==resumed['replay_digest']
    events=[json.loads(row) for row in (split/('awac_r-seed'+str(seed))/'events.jsonl').read_text().splitlines()]
    assert any(e['kind']=='resume' and e['step']==500 for e in events)
    remote=remote_readback(results+[result])
    preservation=source_preservation()
    s1=json.loads(Path('artifacts/s1/reaccept-before-s2/protocol-audit.json').read_text())
    assert s1['status']=='PASS_WITH_DISCLOSED_ASSUMPTIONS' and s1['config_sha256']==file_hash('configs/fetchpush.yaml')
    report={'status':'PASS','stage':'s2','config_sha256':file_hash('configs/fetchpush.yaml'),
            'implementation_sha256':implementation['sha256'],'semantic_test_count':semantic['tests'],
            'five_method_interface_runs':5,'interface_steps_per_run':1000,
            'resume':'AWAC-r 500+500 vs continuous 1000: model/targets/optimizer/normalizer/replay/RNG/physics exact',
            'training_env_interactions_this_interface_acceptance':6000,
            'evaluation_env_interactions_this_interface_acceptance':7500,
            'synthetic_updates_count_as_environment_interactions':False,
            's3_short_or_pilot_started':False,'formal_runs_started':False,
            'performance_reproduction_pass':False,'ready_for_s3_engineering_short_runs':True,
            'ready_for_formal_training':False,'s1_reaccepted':s1['status'],
            'source_preservation':preservation,'wandb':remote,
            'interface_root':str(base),'resume_root':str(split),
            'fidelity_limitations':'S1 assumptions remain; original missing-baseline FetchPush configurations unverified',
            'resume_limitations':'Exact continuation only from recorded clean episode boundary, same config/code/runtime; '
                                 'SIGINT/SIGTERM finishes current episode. SIGKILL/crash may lose real interactions; '
                                 'never roll back silently or claim exact 1M for that attempt.',
            'checkpoint_storage':'Full replay checkpoints local; W&B artifact stores index, SHA256, config and eval records'}
    write_json(output/'s2/acceptance.json',report)
    write_json('repro/s2-manifest.json',report)
    print(json.dumps({'status':'PASS','report':str(output/'s2/acceptance.json'),
                      'wandb_runs_verified':len(remote),'ready_for_formal_training':False},ensure_ascii=False))


if __name__=='__main__':main()
