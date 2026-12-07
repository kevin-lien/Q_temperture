"""Four-seed local aggregation and online W&B report for the partial study."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import wandb

ROOT=Path(os.environ['SPRED_REPO_ROOT'])
sys.path.insert(0,str(ROOT))
OUT=Path(os.environ['SPRED_OUTPUT_ROOT'])/'fetchpush-partial-20261207'
METHODS={'sprede':('SPReD-E','#a52a2a',.984,.032),
         'qfilter':('Q-filter','#2855ce',.792,.016),
         'td3':('TD3','#222222',.304,.272)}
steps=np.arange(5000,1000001,5000)
raw=[]
results={}
curves={}
for method,(label,color,paper_mean,paper_sd) in METHODS.items():
    values=[]
    for seed in range(4):
        directory=OUT/(method+'-seed'+str(seed))
        state=json.loads((directory/'run.json').read_text())
        assert state['status']=='completed' and state['train_env_steps']==1000000
        groups={}
        for line in (directory/'evaluation.jsonl').read_text().splitlines():
            record=json.loads(line)
            groups.setdefault(record['train_env_steps'],[]).append(record)
        assert sorted(groups)==list(steps) and all(len(v)==25 for v in groups.values())
        y=[]
        for step in steps:
            score=float(np.mean([v['success'] for v in groups[step]]))
            y.append(score)
            raw.append(dict(method=method,seed=seed,train_env_steps=step,success_rate=score))
        values.append(y)
    values=np.asarray(values)
    endpoint=values[:,-1]
    results[method]={'seeds':list(range(4)),'endpoint_per_seed':endpoint.tolist(),
        'endpoint_mean':float(endpoint.mean()),'endpoint_sample_sd':float(endpoint.std(ddof=1)),
        'endpoint_t95_unclipped':(endpoint.mean()+np.array([-1,1])*3.182446*endpoint.std(ddof=1)/2).tolist(),
        'paper_mean':paper_mean,'paper_sd':paper_sd,'paper_seeds':5,
        'mean_difference_from_paper':float(endpoint.mean()-paper_mean)}
    curves[method]=values
with (OUT/'seed-curves.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=raw[0].keys())
    writer.writeheader()
    writer.writerows(raw)
paths=[]
for smooth in (False,True):
    fig,ax=plt.subplots(figsize=(9,5.6),layout='constrained')
    for method,(label,color,_,_) in METHODS.items():
        values=curves[method]
        grid=steps
        if smooth:
            values=np.array([np.convolve(v,np.ones(5)/5,mode='valid') for v in values])
            grid=steps[4:]
        mean,sd=values.mean(0),values.std(0,ddof=1)
        ax.plot(grid/1e6,mean,color=color,lw=2,label=label)
        ax.fill_between(grid/1e6,mean-sd,mean+sd,color=color,alpha=.17,linewidth=0)
    ax.set(xlabel='Environment training interactions (millions)',ylabel='Success rate',
        xlim=(0,1),ylim=(-.05,1.05),title='FetchPush | Four seeds, mean ± sample SD'+
        (' | trailing 5 evaluations' if smooth else ' | raw evaluations'))
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    for ext in ('png','pdf'):
        path=OUT/('learning-curves'+('-trailing5' if smooth else '-raw')+'.'+ext)
        fig.savefig(path,dpi=180)
        paths.append(path)
    plt.close(fig)
(OUT/'results.json').write_text(json.dumps(results,indent=2))
run=wandb.init(project=os.environ['WANDB_PROJECT'],entity=os.environ['WANDB_ENTITY'],
 mode='online',name='FetchPush-partial-four-seed-results',job_type='analysis',
 group='fetchpush-partial-4seeds-20261207/formal',dir=os.environ['WANDB_DIR'],
 config={'training_seeds':list(range(4)),'methods':list(METHODS),'steps_per_run':1000000})
run.log({p.stem:wandb.Image(str(p)) for p in paths if p.suffix=='.png'})
table=wandb.Table(columns=['method','step','mean_success','sample_sd'])
for method in METHODS:
    for i,step in enumerate(steps):
        table.add_data(method,int(step),float(curves[method][:,i].mean()),float(curves[method][:,i].std(ddof=1)))
run.log({'mean_sd_curves':table})
artifact=wandb.Artifact('fetchpush-partial-four-seed-results',type='results')
for path in paths+[OUT/'results.json',OUT/'seed-curves.csv']:
    artifact.add_file(str(path))
run.log_artifact(artifact)
(OUT/'results-wandb-url.txt').write_text(run.url+'\n')
run.finish()
