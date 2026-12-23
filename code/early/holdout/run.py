from pathlib import Path
import numpy as np,json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('/kaggle/input');out=Path('/kaggle/working')
assert out.is_dir()
d=next(root.rglob("confirm_0.npz")).parent
e=next(root.rglob('balanced_fno_raw_0.npz')).parent
src=np.load(next(root.rglob('sw_independent.npy')),mmap_mode='r')
challenge=np.load(next(root.rglob('challenge.npy')),mmap_mode='r')
initial=set(a.tobytes() for a in src[:,0])
files=[np.load(d/f'confirm_{i}.npz') for i in range(4)]
A={k:np.stack([r[k] for r in files]) for k in files[0].files}
for arch in ['fno','dup']:
 for j in ['none','proj']:
  A['alt_'+arch+'_'+j]=np.stack([np.load(e/f'balanced_{arch}_raw_{i}.npz')[j] for i in range(4)])
assert all(np.isfinite(z).all() and z.shape==(4,384,20,4) for z in A.values())
groups=['Circle','Higher jump','Ellipse','Two disks'];desc=[];diff=[];qa={}
for g,name in enumerate(groups):
 sl=slice(g*96,(g+1)*96);frames=challenge[sl,0]
 qa[name]=dict(distinct=len(set(a.tobytes() for a in frames)),matches_previous=sum(a.tobytes() in initial for a in frames))
 for h in range(1,21):
  for k,z in A.items():
   x=z[:,sl,h-1]
   desc.append(dict(group=name,step=h,model=k,relative=x[:,:,0].mean(),avg20=z[:,sl,:,0].mean(),peak=x[:,:,2].mean(),maxmass=z[:,sl,:,1].max(),minh=z[:,sl,:,3].min(),seeds=' '.join(f'{v:.8g}' for v in x[:,:,0].mean(1))))
  if h in (2,5,10,20):
   for a,b in [('two_proj','fno_proj'),('two_proj','copy_proj'),('two_adaptive','two_proj'),('two_adaptive','two_constant'),('two_adaptive','two_linearplus'),('two_adaptive','two_memoryless'),('two_hard','two_proj'),('two_proj','two_none'),('fno_adaptive','fno_proj'),('fno_adaptive','fno_constant'),('alt_fno_proj','two_proj'),('alt_fno_proj','alt_dup_proj'),('alt_fno_proj','alt_fno_none')]:
    x=A[a][:,sl,h-1,0];y=A[b][:,sl,h-1,0]
    delta=x-y;q=delta.mean(0);rng=np.random.default_rng(231226)
    ix=rng.integers(0,len(q),(5000,len(q)));bs=q[ix].mean(1)
    diff.append(dict(group=name,step=h,a=a,b=b,delta=delta.mean(),reduction=100*(1-x.mean()/y.mean()),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),wins=int((delta.mean(1)<0).sum()),trajectories=int((q<0).sum()),peak_reduction=100*(1-A[a][:,sl,h-1,2].mean()/A[b][:,sl,h-1,2].mean()),avg20_reduction=100*(1-A[a][:,sl,:,0].mean()/A[b][:,sl,:,0].mean())))
for name,rows in [('challenge_summary',desc),('challenge_deltas',diff)]:
 with open(out/(name+'.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
json.dump(qa,open('overlap.json','w'),indent=2)
json.dump([json.loads((d/f'confirm_{i}.json').read_text()) for i in range(4)],open('tuning.json','w'))
fig,axes=plt.subplots(2,2,figsize=(11,7.6))
for i,(name,ax) in enumerate(zip(groups,axes.ravel())):
 sl=slice(i*96,(i+1)*96)
 for k,c,l,ls in [('copy_proj','#747881','Current frame twice','--'),('two_proj','#0f5096','Two frames','-'),('two_adaptive','#c44e20','Two frames + adaptive','-.'),('alt_fno_proj','#00806d','Two frames, balanced training','-')]:
  yy=A[k][:,sl,:,0].mean(1)*100
  ax.plot(np.arange(1,21),yy.mean(0),color=c,label=l,ls=ls,lw=2)
  ax.fill_between(np.arange(1,21),yy.min(0),yy.max(0),alpha=.08,color=c)
 ax.set_title(name,loc='left',weight='bold')
 ax.set_xticks([1,2,5,10,15,20]);ax.set_ylim(bottom=0);ax.grid(axis='y',color='#d9dce2',lw=.6)
 if i%2==0:ax.set_ylabel('Relative depth error (%)')
 if i>1:ax.set_xlabel('Forecast step')
 for spine in ax.spines.values():spine.set_visible(False)
fig.suptitle('Does correction add value once history is available?',x=.05,y=.987,ha='left',weight='bold',size=16)
fig.text(.05,.931,'All four methods enforce the same mass constraint. Each panel has 96 new trajectories. Shading spans four seeds.',color='#404c57')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=4,fontsize=9)
fig.tight_layout(rect=[.01,.05,.99,.915])
fig.savefig('challenge.pdf');fig.savefig('challenge.png',dpi=140)
