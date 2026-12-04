"""Explicit non-formal checkpoint fork after an unclean S3 interruption.

Retain the failed branch, inherit only the last complete checkpoint/prefix, use
a NEW W&B run, and report lost real interactions separately. No training code,
model, optimizer, replay, normalizer, or RNG value is changed.
"""
import copy
import json
import os
from pathlib import Path
import shutil
import unittest

import torch

from repro.checkpoint import load_checkpoint,save_checkpoint
from repro.config import file_hash,load_config
from repro.runtime import implementation_manifest,write_json
from repro.test_s2 import assert_tree_equal


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare():
    config=load_config('configs/fetchpush.yaml')
    assert config['experiment']['status']=='candidate_not_frozen_for_formal'
    output=Path(os.environ['SPRED_OUTPUT_ROOT'])
    root=output/'s3/pilot'/config['experiment']['version']/'rlpd-seed1001'
    lineage_path=output/'s3/recovery-lineage.json'
    if lineage_path.exists():
        record=json.loads(lineage_path.read_text())
        assert record['prepared'] and (root/'run.json').exists()
        print('Recovery fork already prepared: '+record['new_wandb_url'],flush=True)
        return
    original=json.loads((root/'run.json').read_text())
    progress=json.loads((root/'progress.json').read_text())
    state=load_checkpoint(root/'checkpoints/latest.pt')
    checkpoint_step=state['train_env_steps']
    assert original['stage']=='pilot' and original['method']=='rlpd' and original['training_seed']==1001
    assert original['status']=='running' and progress['train_env_steps']>checkpoint_step
    assert state['config_sha256']==file_hash('configs/fetchpush.yaml')
    assert state['implementation_sha256']==implementation_manifest(Path.cwd())['sha256']
    assert state['budget']==200000 and checkpoint_step % 50==0
    heartbeat=lines(root/'terminal-progress.jsonl')[-1]
    lower=max(progress['train_env_steps'],heartbeat['train_env_steps'])
    upper=progress['train_env_steps']+config['environment']['horizon']
    assert checkpoint_step<lower<=upper
    full_metrics=lines(root/'metrics.jsonl')
    prefix=[row for row in full_metrics if row['train_env_steps']<=checkpoint_step]
    evaluations=lines(root/'evaluation.jsonl')
    prefix_eval=[row for row in evaluations if row['train_env_steps']<=checkpoint_step]
    assert len(prefix)==state['event'] and prefix[-1]['train_env_steps']==checkpoint_step
    assert sum(row['steps'] for row in prefix_eval)==state['eval_env_steps']
    archive=output/'s3/interrupted-attempts'/config['experiment']['version']/'rlpd-seed1001-attempt1'
    assert not archive.exists()
    archive.parent.mkdir(parents=True,exist_ok=True)
    checkpoint_sha=file_hash(root/'checkpoints/latest.pt')
    root.rename(archive)
    shutil.copyfile(archive/'run.json',archive/'run-before-interruption.json')
    original.update(status='interrupted_unclean_external_termination',
                    actual_train_env_steps_lower_bound=lower,actual_train_env_steps_upper_bound=upper)
    write_json(archive/'run.json',original)
    write_json(archive/'relocation.json',{'original_directory':str(root),'archive_directory':str(archive),
        'checkpoint_path_after_relocation':str(archive/'checkpoints/latest.pt'),
        'checkpoint_sha256_unchanged':checkpoint_sha,
        'reason':'External termination left a running marker. Original bytes/logs retained; only status annotated.'})
    root.mkdir(parents=True)
    for name in ('task-config.yaml','resolved-config.json'):
        shutil.copyfile(archive/name,root/name)
    for path in archive.glob('evaluation-step*.mp4'):
        if int(path.stem.split('step')[1])<=checkpoint_step: shutil.copyfile(path,root/path.name)
    def prefix_copy(name,key='train_env_steps'):
        with (archive/name).open() as source,(root/name).open('w') as target:
            for line in source:
                row=json.loads(line)
                if row.get(key,checkpoint_step+1)<=checkpoint_step:target.write(line)
    prefix_copy('metrics.jsonl');prefix_copy('evaluation.jsonl');prefix_copy('terminal-progress.jsonl')
    prefix_copy('events.jsonl')
    import wandb
    assert os.environ['WANDB_MODE']=='online'
    metadata={key:original[key] for key in ('config_sha256','implementation_sha256','gpu','local_run_directory','attempt','source_status')}
    record={'prepared':False,'stage':'s3','method':'rlpd','training_seed':1001,
        'recovery_type':'explicit_nonformal_checkpoint_fork_new_tracking_run',
        'parent_wandb_run_id':state['wandb_run_id'],'parent_wandb_url':original['wandb_url'],
        'parent_archive':str(archive),'checkpoint_step':checkpoint_step,'source_checkpoint_sha256':checkpoint_sha,
        'inherited_trajectory_train_steps':checkpoint_step,'new_training_interactions_required':200000-checkpoint_step,
        'parent_observed_train_steps_lower_bound':lower,'parent_observed_train_steps_upper_bound':upper,
        'discarded_training_interactions_lower_bound':lower-checkpoint_step,
        'discarded_training_interactions_upper_bound':upper-checkpoint_step,
        'discarded_evaluation_interactions':sum(row['steps'] for row in evaluations)-state['eval_env_steps'],
        'algorithm_or_hyperparameter_changes':False,'formal_1m_result':False,
        'origin_of_external_termination':'unconfirmed; supervising command exited 143, no clean pause marker',
        'accepted_trajectory_steps_target':200000,'physical_interactions_are_not_exactly_200000':True}
    write_json(lineage_path,record)
    run=wandb.init(project=os.environ['WANDB_PROJECT'],entity=os.environ.get('WANDB_ENTITY') or None,
        mode='online',name='pilot-rlpd-seed1001-recovery2',group=config['experiment']['version']+'/pilot',
        job_type='training',tags=['pilot','rlpd','recovery-attempt2','inherited-checkpoint-prefix'],
        config={'protocol':config,'method':'rlpd','training_seed':1001,'stage':'pilot',**metadata,
                'recovery_attempt':2,'recovery_lineage':record},dir=os.environ['WANDB_DIR'])
    try:
        run.define_metric('train_env_steps')
        for pattern in ('train/*','eval/*','system/*','timing/*'):
            run.define_metric(pattern,step_metric='train_env_steps')
        for row in prefix:
            values={key:value for key,value in row.items() if key!='event'}
            values['recovery/inherited_prefix']=1
            run.log(values,step=row['event'])
        run.summary['execution_status']='checkpoint_fork_prepared'
        run.summary['inherited_train_steps']=checkpoint_step
        record.update(new_wandb_run_id=run.id,new_wandb_url=run.url)
    finally:run.finish()
    clone=copy.deepcopy(state)
    clone['wandb_run_id']=record['new_wandb_run_id']
    clone['recovery_lineage']=record
    for key in ('agent','normalizer','replay','rng','environment','evaluation_environment'):
        assert_tree_equal(unittest.TestCase(),state[key],clone[key])
    index=save_checkpoint(root/'checkpoints',clone)
    header=json.loads((archive/'run-before-interruption.json').read_text())
    header.update(status='paused_at_episode_boundary',train_env_steps=checkpoint_step,
                  eval_env_steps=state['eval_env_steps'],wandb_run_id=record['new_wandb_run_id'],
                  wandb_url=record['new_wandb_url'],recovery_lineage=record,
                  note='New branch starts at a valid complete checkpoint; original interrupted branch is retained.')
    write_json(root/'run.json',header)
    write_json(root/'progress.json',{'train_env_steps':checkpoint_step,'event':state['event'],
        'episode':state['episodes'],'eval_env_steps':state['eval_env_steps'],'status':'paused_at_episode_boundary'})
    with (root/'events.jsonl').open('a') as stream:
        stream.write(json.dumps({'kind':'explicit_checkpoint_fork',**record})+'\n')
    record.update(prepared=True,fork_checkpoint_sha256=index['sha256'],
                  model_optimizer_normalizer_replay_rng_environment_copied_exactly=True,
                  prefix_metrics_sha256=file_hash(root/'metrics.jsonl'),
                  prefix_evaluation_sha256=file_hash(root/'evaluation.jsonl'))
    write_json(lineage_path,record)
    write_json(root/'recovery-lineage.json',record)
    shutil.copyfile(__file__,output/'s3/recovery-source.py')
    print('Prepared new documented recovery branch: '+record['new_wandb_url'],flush=True)


if __name__=='__main__':prepare()
