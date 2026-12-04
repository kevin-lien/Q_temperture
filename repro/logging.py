"""Online-only W&B and an append-only local metric journal."""
import os
from pathlib import Path

from repro.runtime import append_json, isolated_rng


class RunLogger:
    def __init__(self, directory, config, method, stage, seed, metadata, resume_id=None, event=0):
        if os.environ.get('WANDB_MODE') != 'online':
            raise RuntimeError('WANDB_MODE must be online; offline fallback is disabled')
        import wandb
        self.directory = Path(directory)
        self.event = event
        self.c = config['recording']
        self.wandb = wandb
        with isolated_rng():
            self.run = wandb.init(project=os.environ['WANDB_PROJECT'], entity=os.environ.get('WANDB_ENTITY') or None,
                                  mode='online', id=resume_id, resume='must' if resume_id else 'never',
                                  name='{}-{}-seed{}'.format(stage, method, seed),
                                  group=config['experiment']['version']+'/'+stage,
                                  job_type='training-interface' if stage == 'interface' else 'training',
                                  tags=[stage, method, 'candidate-protocol'],
                                  config={'protocol': config, 'method': method, 'training_seed': seed,
                                          'stage': stage, **metadata},
                                  dir=os.environ['WANDB_DIR'], settings=wandb.Settings(init_timeout=90))
            if self.run is None or self.run.offline:
                raise RuntimeError('W&B online initialization failed; training aborted')
            self.run.define_metric('train_env_steps')
            self.run.define_metric('train/*', step_metric='train_env_steps')
            self.run.define_metric('eval/*', step_metric='train_env_steps')
            self.run.define_metric('system/*', step_metric='train_env_steps')
            self.run.define_metric('timing/*', step_metric='train_env_steps')
        print('W&B online: '+self.run.url, flush=True)

    def log(self, values):
        row = {'event': self.event, **values}
        append_json(self.directory/'metrics.jsonl', row)
        with isolated_rng():
            self.run.log(values, step=self.event)
        self.event += 1

    def publish(self, files, metadata):
        with isolated_rng():
            artifact = self.wandb.Artifact('fetchpush-run-'+self.run.id, type='reproduction-run', metadata=metadata)
            for path in files:
                if Path(path).exists():
                    artifact.add_file(str(path), name=Path(path).name)
            self.run.log_artifact(artifact)

    def finish(self, summary, failed=False):
        with isolated_rng():
            self.run.summary.update(summary)
            self.run.finish(exit_code=1 if failed else 0)
