import os,zipfile,csv,json
from pathlib import Path
import numpy as np
assert os.environ.get('COLAB_RELEASE_TAG')
out=Path('/content/scores5');os.chdir(out)
def save(name,rows):
 with open(name+'.csv','w') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
files=[dict(np.load(f'long{s}.npz')) for s in range(4)]
def read(k):
 if k in ['quarter','half']:return np.full((4,3,96),1 if k=='quarter' else 2)
 return np.stack([v[k] for v in files])
A=read('actual')
print('maxreplay',read('replay').max())
tms=[20,30,40]
labels=['ring','rectangle','gaussian','slot','diamond','double']
mnames=['quarter','half','off','prior','guard','frozen','minimax','one','global2','binary','field','margin','near8','near32']
ref=['Hfield','Hpeak','Lfield','Lpeak']
rng=np.random.default_rng(552149)
allrows=[];activity=[];flags=[]
for group,idx in [('all',np.arange(96)),('familiar',np.arange(64)),('novel',np.arange(64,96))]+[(l,np.arange(16*i,16*i+16)) for i,l in enumerate(labels)]:
 n=len(idx)
 samples=rng.integers(0,16,(4000,n))+16*(np.arange(n)//16)
 for j,t in enumerate(tms):
  V=A[:,j][:,idx]
  O=V[:,:,0];P=V[:,:,4];D=P-O
  bad=D.max(-1)>0
  good=D.max(-1)<0
  pf=D[:,:,[0,2]]
  for name in mnames:
   if group not in ['all','novel','familiar'] and name not in ['off','guard','prior']:continue
   I=read(name)[:,j][:,idx]
   C=np.take_along_axis(V,I[:,:,None,None],axis=2).squeeze(2)
   drift=np.take_along_axis(read('drift')[:,j][:,idx],I[:,:,None],axis=2).max()
   bottom=np.take_along_axis(read('bottom')[:,j][:,idx],I[:,:,None],axis=2).min()
   closed=I==0; delta=C-O;d=delta.mean(0);db=D.mean(0)
   benefit=np.maximum(-D,0)
   saved=np.minimum(benefit,np.maximum(-delta,0))
   harm=np.maximum(delta,0)/O.mean((0,1))
   rates=lambda x:float(x.mean())
   def cond(a,b):return float(a[b].mean()) if b.any() else None
   activity.append(dict(group=group,step=t,method=name,off=rates(closed),partial=rates((I>0)&(I<4)),full=rates(I==4),gain=(I/4*read('priorgain')[:,j,None]).mean(),opposite=int((d[:,0]*d[:,2]<0).sum()),bothfield=int((d[:,[0,2]].max(-1)<0).sum()),anyworse=int((d.max(-1)>0).sum()),allbetter=int((d.max(-1)<0).sum()),miss=cond(~closed,bad),falseoff=cond(closed,good),badcount=int(bad.sum()),goodcount=int(good.sum()),residual=rates(delta.max(-1)>0),harm=harm.mean(),kept=(saved/O.mean((0,1))).sum()/(benefit/O.mean((0,1))).sum(),mass=drift,minimum=bottom))
   if group=='all' and name=='guard':
    for i in range(96):
     flags.append(dict(step=t,case=i,shape=labels[i//16],off=closed[:,i].mean(),mean_gain=(I[:,i]/4*read('priorgain')[:,j]).mean(),**{k:d[i,a] for a,k in enumerate(ref)}))
   for k,met in enumerate(ref):
    base=O[:,:,k].mean()
    diff=d[:,k];contrast=diff-db[:,k]
    if group in ['all','novel','familiar']:
     lo,hi=np.quantile(diff[samples].mean(1),[.025,.975])
     l2,h2=np.quantile(contrast[samples].mean(1),[.025,.975])
    else:lo=hi=l2=h2=None
    allrows.append(dict(group=group,step=t,method=name,metric=met,base=base,mean=C[:,:,k].mean(),pct=100*(1-C[:,:,k].mean()/base),lo=lo,hi=hi,vsprior=100*(1-C[:,:,k].mean()/P[:,:,k].mean()),priorlo=l2,priorhi=h2,wins=int((delta[:,:,k].mean(1)<0).sum()),worse=int((diff>0).sum())))
save('effects',allrows);save('activity',activity);save('cases',flags)
for t in tms:
 for m in ['prior','guard','frozen','minimax']:
  r=[round(x['pct'],2) for x in allrows if x['group']=='all' and x['step']==t and x['method']==m]
  q=next(x for x in activity if x['group']=='all' and x['step']==t and x['method']==m)
  print(t,m,r,round(q['off'],2),q['opposite'])
import matplotlib.pyplot as plt
fig,axs=plt.subplots(2,2,figsize=(10,6.3),layout='constrained')
for ax,k,title in zip(axs.flat,ref,['HLL96 / Field','HLL96 / Peak','LLF96 / Field','LLF96 / Peak']):
 ax.axhline(0,color='black',lw=.8)
 for m,label,col in [('prior','Previous schedule','#b65730'),('guard','Local guard','#12736c'),('frozen','Step-20 guard','#546594'),('minimax','Minimax','#92712e')]:
  s=[q for q in allrows if q['group']=='all' and q['metric']==k and q['method']==m]
  ax.plot(tms,[q['pct'] for q in s],label=label,color=col,marker='o',ls='--' if m=='frozen' else '-')
 ax.set_xticks(tms);ax.set_title(title)
 ax.spines[['top','right']].set_visible(False)
for ax in axs[:,0]:ax.set_ylabel('Error reduction (%)')
for ax in axs[1]:ax.set_xlabel('Forecast step')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.065),ncol=3,frameon=False)
fig.savefig('performance.png',dpi=115,bbox_inches='tight');fig.savefig('performance.pdf',bbox_inches='tight')
with zipfile.ZipFile('/content/long.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in out.glob('*'):
  if p.is_file() and not p.name.startswith("raw"):z.write(p,p.name)
 z.write('/content/audit5.json','audit5.json')
print('DONE')