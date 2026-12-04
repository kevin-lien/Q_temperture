"""S3 single-seed diagnostic plots; five-seed formal statistics belong to S5."""
import csv
from pathlib import Path
import numpy as np


def pilot_plot(curves,directory,config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    colors={'sprede':'brown','awac_r':'pink','qfilter':'blue','td3':'black','rlpd':'green'}
    paths=[]
    with (directory/'pilot-raw.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['method','training_seed','train_env_steps','success_rate'])
        writer.writeheader();writer.writerows(curves)
    for smoothed in (False,True):
        fig,ax=plt.subplots(figsize=(9,5))
        for method in config['experiment']['methods']:
            rows=[r for r in curves if r['method']==method]
            x=np.asarray([r['train_env_steps'] for r in rows]);y=np.asarray([r['success_rate'] for r in rows])
            if smoothed:
                y=np.convolve(y,np.ones(5)/5,mode='valid');x=x[4:]
            ax.plot(x,y,label=config['methods'][method]['label'],color=colors[method])
        ax.set(xlabel='Real training environment interactions',ylabel='Success rate',ylim=(-.02,1.02),
               title='FetchPush pilot: one training seed (1001)'+(' — trailing 5 evaluations' if smoothed else ' — raw evaluations'))
        ax.grid(alpha=.25);ax.legend();fig.tight_layout()
        prefix='pilot-trailing5' if smoothed else 'pilot-raw'
        for ext in ('png','pdf'):
            path=directory/(prefix+'.'+ext);fig.savefig(path,dpi=180);paths.append(str(path))
        plt.close(fig)
    return paths
