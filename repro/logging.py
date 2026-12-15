"""Online-only W&B and an append-only local metric journal."""
import os
from pathlib import Path

from repro.runtime import append_json, isolated_rng


class RunLogger:
    def __init__(self, directory, config, method, stage, seed, metadata, resume_id=None, event=0):
        # Online only, unless offline is asked for explicitly (SPRED_WANDB_OFFLINE=1 with WANDB_MODE=offline,
        # set by scripts/run_fetchpush_ibrl_compare.sh); never a silent fallback.
        explicit_offline = os.environ.get('SPRED_WANDB_OFFLINE') == '1' and os.environ.get('WANDB_MODE') == 'offline'
        if os.environ.get('WANDB_MODE') != 'online' and not explicit_offline:
            raise RuntimeError('WANDB_MODE must be online; offline fallback is disabled')
        import wandb
        self.directory = Path(directory)
        self.event = event
        self.c = config['recording']
        self.wandb = wandb
        filter_start = config['methods'][method]['loss'].get('filter_start_env_steps', 0) if method == 'qfilter' else 0
        if filter_start > 0:
            open_tag = 'open{}k'.format(filter_start // 1000) if filter_start % 1000 == 0 else 'open{}'.format(filter_start)
            run_name = '{}-{}-{}-seed{}'.format(stage, method, open_tag, seed)
            tags = [stage, method, 'exp1-delayed-qfilter', open_tag]
        else:
            run_name = '{}-{}-seed{}'.format(stage, method, seed)
            tags = [stage, method, 'candidate-protocol']
        selection = metadata.get('execution_selection')
        group = config['experiment']['version']+'/'+stage
        if selection:
            run_name = '{} s{}{}'.format(selection['label'], seed, '' if stage == 'pilot' else ' ('+stage+')')
            tags = [stage, method, 'exp2-execution', selection['mode']]
            if metadata.get('use_fixed_demos') is False:
                tags.append('no-fixed-demos')
                group = config['experiment']['version']+'-nodemo/'+stage
        with isolated_rng():
            self.run = wandb.init(project=os.environ['WANDB_PROJECT'], entity=os.environ.get('WANDB_ENTITY') or None,
                                  mode='offline' if explicit_offline else 'online', id=resume_id, resume='must' if resume_id else 'never',
                                  name=run_name,
                                  group=group,
                                  job_type='training-interface' if stage == 'interface' else 'training',
                                  tags=tags,
                                  config={'protocol': config, 'method': method, 'training_seed': seed,
                                          'stage': stage, **metadata,
                                          **({'arm': selection['label']} if selection else {})},
                                  dir=os.environ['WANDB_DIR'], settings=wandb.Settings(init_timeout=90))
            if self.run is None or (self.run.offline and not explicit_offline):
                raise RuntimeError('W&B online initialization failed; training aborted')
            self.run.define_metric('train_env_steps')
            self.run.define_metric('train/*', step_metric='train_env_steps')
            self.run.define_metric('eval/*', step_metric='train_env_steps')
            self.run.define_metric('exec/*', step_metric='train_env_steps')
            self.run.define_metric('jsrl/*', step_metric='train_env_steps')
            self.run.define_metric('system/*', step_metric='train_env_steps')
            self.run.define_metric('timing/*', step_metric='train_env_steps')
        print('W&B offline: '+str(self.run.dir) if explicit_offline else 'W&B online: '+self.run.url, flush=True)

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
