"""C5 figure and tables: E1 vs Live Q-filter BC vs IBRL soft on weak-teacher StackCube (3 seeds x 3M).

CPU only:  CUDA_VISIBLE_DEVICES="" .envs/spred-fetchpush/bin/python experiments/maniskill_c5_plot.py
Reads $MANISKILL_OUTPUT_ROOT/{c5-weak,c5-weak-ibrl}/s{0,1,2}-<arm>/metrics.jsonl and writes
assets/ibrl_compare/stackcube_c5/{fig_c5.png,results.md}.
"""
import os
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
M=Path(os.environ.get('MANISKILL_OUTPUT_ROOT','/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube')); out=Path('assets/ibrl_compare/stackcube_c5'); out.mkdir(parents=True,exist_ok=True)
arms=[('e1_k1','E1 EMA (ours)','#2ca02c',M/'c5-weak'),('lqbc','Live Q-filter BC','#9467bd',M/'c5-weak'),('ibrl_soft','IBRL soft (Q-filter T=0.2 + soft bootstrap)','#ff7f0e',M/'c5-weak-ibrl')]
tr5=lambda x: np.array([x[max(0,i-4):i+1].mean() for i in range(len(x))])
def load(f):
    rows=[json.loads(l) for l in open(f)]; ev=[r for r in rows if 'eval/success_rate' in r]
    g=lambda k,dv=0.0: np.array([r.get(k,dv) for r in ev],dtype=float)
    return dict(x=g('train_env_steps')/1e6, raw=g('eval/success_rate'), sr=tr5(g('eval/success_rate')), tf=g('exec/teacher_fraction'),
                nt=g('exec/teacher_steps_total')/1e6, bt=g('exec/boot_teacher_fraction',np.nan), q=g('exec/teacher_queries_total',np.nan))
fig,axs=plt.subplots(2,3,figsize=(20,10.5)); ax=axs[0]; bx=axs[1]; rows=[]; summ=[]
for arm,label,c,root in arms:
    runs=[load(root/f's{s}-{arm}'/'metrics.jsonl') for s in (0,1,2)]
    assert all(d['x'][-1]>=2.99 for d in runs), arm
    n=min(len(d['x']) for d in runs); x=runs[0]['x'][:n]
    S=np.array([d['sr'][:n] for d in runs]); mu,sd=S.mean(0),S.std(0,ddof=1)
    ax[0].plot(x,mu,color=c,lw=2.5,label=f'{label} (n=3)'); ax[0].fill_between(x,mu-sd,mu+sd,color=c,alpha=.18)
    T=np.array([d['tf'][:n] for d in runs]); ax[1].plot(x,T.mean(0),color=c,lw=2.5,label=label); ax[1].fill_between(x,T.mean(0)-T.std(0,ddof=1),T.mean(0)+T.std(0,ddof=1),color=c,alpha=.18)
    for d in runs: ax[2].plot(d['nt'],d['sr'],color=c,lw=1.5,alpha=.8)
    ax[2].plot([],[],color=c,lw=2,label=label)
    for s_ in (0,1,2):
        rr=[json.loads(l) for l in open(root/f's{s_}-{arm}'/'metrics.jsonl')]; tq=[r for r in rr if 'train/q_mean' in r]
        xq=np.array([r['train_env_steps'] for r in tq])/1e6; q=np.array([r['train/q_mean'] for r in tq])
        k=max(1,len(q)//150); xq,q=xq[:len(q)//k*k].reshape(-1,k).mean(1),q[:len(q)//k*k].reshape(-1,k).mean(1)
        bx[0].plot(xq,q,color=c,lw=1.3,alpha=.8,label=label if s_==0 else None); bx[1].plot(xq,q,color=c,lw=1.3,alpha=.8)
        if arm=='ibrl_soft': bx[2].plot(runs[s_]['x'],runs[s_]['bt'],color=c,lw=1.3,label='TD target picks teacher' if s_==0 else None); bx[2].plot(runs[s_]['x'],runs[s_]['tf'],color=c,lw=1,ls='--',label='teacher executes' if s_==0 else None)
    first=lambda d,th: next((x_ for x_,y in zip(d['x'],d['sr']) if y>=th),None)
    fm=lambda v: f'{v:.2f}M' if v is not None else 'not reached'
    for s,d in enumerate(runs):
        rows.append(f"| {label} | {s} | {d['sr'][-1]:.3f} | {d['raw'][-1]:.3f} | {fm(first(d,0.6))} | {fm(first(d,0.9))} | {d['tf'][-1]:.2f} | {d['nt'][-1]:.2f}M |")
    l5=np.array([d['sr'][-1] for d in runs]); f6=[first(d,0.6) for d in runs]; f9=[first(d,0.9) for d in runs]
    av=lambda v: (f'{np.mean([a for a in v if a is not None]):.2f}M' + (f' ({sum(a is None for a in v)}/3 not reached)' if None in v else '')) if any(a is not None for a in v) else 'not reached'
    summ.append(f"| {label} | {l5.mean():.3f} ± {l5.std(ddof=1):.3f} | {S.mean():.3f} | {av(f6)} | {av(f9)} | {np.mean([d['tf'][-1] for d in runs]):.2f} | {np.mean([d['nt'][-1] for d in runs]):.2f}M |")
ax[0].axhline(0.139,color='k',ls=':',lw=1,label='Teacher (13.9%)')
ax[0].errorbar([3.0],[0.771],yerr=[0.067],fmt='s',color='#1f77b4',ms=6,capsize=4,label='ref: pure soft Q-filter T=0.2, no bootstrap\n(teammate exp2_stackcube_weak, 5 seeds, final)')
ax[0].errorbar([3.04],[0.949],yerr=[0.010],fmt='D',color='#9467bd',mfc='white',ms=6,capsize=4,label='ref: Live Q-filter BC (teammate, 5 seeds, final)')
ax[1].axhline(0.397,color='#1f77b4',ls='--',lw=1,label='ref: pure soft Q-filter mean share (teammate)')
for a,(t,xl) in zip(ax,[('Student eval success (trailing-5 MA), mean ± SD','Train env steps (M)'),('Teacher execution fraction, mean ± SD','Train env steps (M)'),('Success vs teacher-executed steps (per seed)','Teacher-executed steps N^T (M)')]):
    a.set(title=t,xlabel=xl); a.grid(alpha=.3)
ax[0].set(xlim=(0,3.1),ylim=(-0.02,1.02)); ax[1].set(xlim=(0,3.1),ylim=(-0.02,0.8)); ax[2].set_ylim(-0.02,1.02)
bx[0].set(title='Critic Q mean (per seed)',xlabel='Train env steps (M)'); bx[1].set(title='Critic Q mean, first 1M steps (zoom)',xlabel='Train env steps (M)',xlim=(0,1))
bx[2].set(title='IBRL soft: how often the teacher is chosen',xlabel='Train env steps (M)',ylim=(0,0.7),xlim=(0,3.1))
for b in bx: b.grid(alpha=.3)
bx[0].legend(fontsize=8); bx[2].legend(fontsize=8)
ax[0].legend(fontsize=7.5,loc='lower right'); ax[1].legend(fontsize=8); ax[2].legend(fontsize=8,loc='lower right')
fig.suptitle('C5 — Sparse StackCube-v1, weak teacher 13.9%, no demos, k=1, 3 seeds × 3M',fontsize=13)
fig.tight_layout(); fig.savefig(out/'fig_c5.png',dpi=110)
txt=['# C5 results — StackCube weak teacher (13.9%), no demos, 3 seeds × 3M','',
'| Arm | last-5 success (mean ± SD) | curve avg | first ≥ 0.6 (mean) | first ≥ 0.9 (mean) | final teacher share | N^T |','|---|---|---|---|---|---|---|']+summ+['',
'| Arm | seed | last-5 | final eval | first ≥ 0.6 | first ≥ 0.9 | final teacher share | N^T |','|---|---|---|---|---|---|---|---|']+rows+['','![C5](fig_c5.png)']
(out/'results.md').write_text('\n'.join(txt)+'\n'); print('\n'.join(txt))
