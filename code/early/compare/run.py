"""Private cloud analysis. Read paired per-trajectory errors, never train on test outcomes."""
import json,csv,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('/kaggle/input'); out=Path('/kaggle/working')
assert out.is_dir()
P=next(root.rglob('fno0_metrics.npz')).parent
H=next(root.rglob('history_fno_raw_0.npz')).parent
base=[np.load(P/f'fno{i}_metrics.npz') for i in range(4)]
A={k:np.stack([m[k] for m in base if k in m]) for k in base[0].files}
for mode in ['hard','raw']:
 for j in ['proj','none']:
  A['two_'+mode+'_'+j]=np.stack([np.load(H/f'history_fno_{mode}_{i}.npz')[j] for i in range(4)])
assert all(np.isfinite(z).all() for z in A.values())
groups={'Circular':slice(0,96),'Higher jump':slice(96,192),'Elliptical':slice(192,288)}
summary=[];paired=[];runtime={}
for group,sl in groups.items():
 for h in [1,5,10,20]:
  for name,z in A.items():
   x=z[:,sl,h-1]
   summary.append(dict(group=group,h=h,model=name,rel=x[:,:,0].mean(),avg20=z[:,sl,:,0].mean(),peak=x[:,:,2].mean(),maxmass=z[:,sl,:,1].max(),minh=z[:,sl,:,3].min(),seeds=' '.join(f'{v:.7f}' for v in x[:,:,0].mean(1))))
  for a,b in [('raw_adaptive','two_raw_proj'),('raw_adaptive','two_hard_proj'),('two_raw_proj','raw_proj'),('two_hard_proj','raw_proj'),('raw_adaptive','raw_constant'),('raw_adaptive','raw_linearplus'),('raw_adaptive','raw_unconstrained'),('raw_adaptive','raw_proj'),('raw_adaptive','raw_memoryless'),('raw_adaptive','soft_proj'),('raw_proj','raw_finalonly'),('hard_proj','raw_proj')]:
   x=A[a][:,sl,h-1,0];y=A[b][:,sl,h-1,0]
   delta=x-y;z=delta.mean(0);rng=np.random.default_rng(2326)
   idx=rng.integers(0,len(z),(5000,len(z)))
   q=z[idx].mean(1)
   paired.append(dict(group=group,h=h,a=a,b=b,delta=delta.mean(),reduction_pct=100*(1-x.mean()/y.mean()),lo=np.quantile(q,.025),hi=np.quantile(q,.975),seeds_won=int((delta.mean(1)<0).sum()),pairs_won=int((z<0).sum())))
for name,table in [('history_comparison',summary),('history_differences',paired)]:
 with open(out/(name+'.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.family':'DejaVu Sans'})
fig,axs=plt.subplots(1,3,figsize=(13,4.3))
for ax,(group,sl) in zip(axs,groups.items()):
 for name,label,c,ls in [('raw_proj','Single frame + projection','#626975','-'),('raw_constant','Linear correction (6 terms)','#9980bd','--'),('raw_adaptive','State-dependent correction','#007c78','-'),('two_raw_proj','Two frames + projection','#ca5900','-')]:
  v=A[name][:,sl,:,0].mean(1);xs=np.arange(1,21)
  ax.plot(xs,100*v.mean(0),label=label,color=c,ls=ls,lw=2)
  ax.fill_between(xs,100*v.min(0),100*v.max(0),color=c,alpha=.09)
 ax.set_title(group,loc='left',fontweight='bold')
 ax.set_xticks([1,5,10,15,20]);ax.set_xlabel('Forecast step')
 ax.grid(axis='y',color='#dae0e4',lw=.7);ax.set_ylim(bottom=0)
axs[0].set_ylabel('Mean relative depth error (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=9)
fig.suptitle('Shallow-water forecasts with frozen Fourier operators',fontweight='bold',x=.045,ha='left',y=.99)
fig.text(.045,.89,'Each panel uses 96 held-out trajectories. Shading spans the four training seeds. Vertical scales vary by panel.',color='#485063')
fig.tight_layout(rect=[.012,.08,.99,.89])
fig.savefig(out/'horizon.png',dpi=170)
fig.savefig(out/'horizon.pdf')
