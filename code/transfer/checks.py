from pathlib import Path
import numpy as np,csv,json,zipfile,os
assert Path('/content').is_dir() and os.environ.get('COLAB_RELEASE_TAG')
out=Path('/content/scores');os.chdir(out)
metrics=[dict(np.load(f'metrics{s}.npz')) for s in range(4)]
gains=[json.load(open(f'gains{s}.json')) for s in range(4)]
def save(name,rows):
 with open(name+'.csv','w') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
rows=[]
for tag in ['local','linear5']:
 for j,t in enumerate([2,5,10,20]):
  for k in [8,16,32,48]:
   recomputed=[];raw=[]
   for seed in range(4):
    z=np.load(f'policy_{tag}_{seed}.npz')
    h=z['features'][j];L=z['loss'][j]
    dist=((h[96:,None]-h[None,:96])**2).sum(-1)
    ids=dist.argsort(axis=1)[:,:k]
    def choose(L):
     R=L/L[:,:1].clip(min=1e-12)
     return np.where((R<=1.0000001).all(-1),R.mean(-1),1e8).argmin(1)/4
    s=choose(L[ids].mean(1))
    if k==16:assert np.allclose(s,gains[seed][tag+'_state'][j])
    recomputed.extend(np.minimum(s,choose(L.mean(0)[None])))
    raw.extend(s)
   for m,v in [('state',raw),('safe',recomputed)]:
    g=np.asarray(v);b=np.array([u[tag+'_'+m][j] for u in gains]).ravel()
    rows.append(dict(method=tag+'_'+m,step=t,k=k,mean=g.mean(),off=(g==0).mean(),changed=(g!=b).mean(),absdiff=abs(g-b).mean()))
save('stability',rows)
rows=[];rng=np.random.default_rng(20261224)
I=rng.integers(24,size=(4000,96))+np.arange(96)//24*24
for ref in ['blind96','low96']:
 def get(k):return np.stack([m[ref+'__'+k] for m in metrics])
 for a,b in [('local','two'),('linear5','two'),('local','linear5')]+[(tag+'_'+mode,base) for tag in ['local','linear5'] for mode in ['pooled','time','state','safe'] for base in ['two',tag]]+[('local_'+p,'linear5_'+p) for p in ['pooled','time','state','safe']]+[('local_safe','local_time'),('local_safe','local_state')]:
  A=get(a);B=get(b)
  for j,t in enumerate([2,5,10,20,'avg']):
   x,y=[v.mean(2) if j==4 else v[:,:,j] for v in [A,B]]
   d=x[:,:,:2]-y[:,:,:2];D=d.mean(0)
   lo,hi=np.quantile(D[I].mean(1),[.025,.975],axis=0)
   g=100*(1-x.mean((0,1))[:2]/y.mean((0,1))[:2])
   rows.append(dict(ref=ref,a=a,b=b,t=t,rel=x[:,:,0].mean(),peak=x[:,:,1].mean(),fieldgain=g[0],peakgain=g[1],lo=lo[0],hi=hi[0],plo=lo[1],phi=hi[1],both=int((D.max(1)<0).sum()),peakworse=int((D[:,1]>0).sum()),fieldworse=int((D[:,0]>0).sum()),tradeoff=int(((D[:,0]<0)&(D[:,1]>0)).sum()),seedwins=int((d.mean(1).max(1)<0).sum()),mass=A[:,:,:,3].max(),minh=A[:,:,:,4].min()))
save('tradeoffs',rows)
import matplotlib.pyplot as plt
fig,axs=plt.subplots(2,2,figsize=(10,6.8),layout='constrained')
for i,ref in enumerate(['blind96','low96']):
 for j,(key,title) in enumerate([('fieldgain','Field'),('peakgain','Peak')]):
  ax=axs[i,j];ax.axhline(0,lw=.9,color='black')
  for name,label,c in zip(['local','local_time','local_state','local_safe','linear5_safe'],['Full','Time','State','Min(time,state)','Linear min'],['#ca5428','#337fb0','#ba8e1e','#08765f','#704c96']):
   r=[q for q in rows if q['a']==name and q['b']=='two' and q['ref']==ref and q['t']!='avg']
   ax.plot([q['t'] for q in r],[q[key] for q in r],label=label,color=c,marker='o',ls='--' if name=='linear5_safe' else '-')
  ax.set_xticks([2,5,10,20]);ax.set_title(('HLL96' if i==0 else 'LLF96')+' / '+title)
  ax.spines[['right','top']].set_visible(False)
  if j==0:ax.set_ylabel('Error reduction (%)')
  if i:ax.set_xlabel('Forecast step')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.07),ncol=5,frameon=False)
fig.savefig('policy.png',dpi=135,bbox_inches='tight');fig.savefig('policy.pdf',bbox_inches='tight')
with zipfile.ZipFile('/content/full.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in out.glob('*'):
  if p.is_file():z.write(p,p.name)
print('COMPLETE',len(rows))
