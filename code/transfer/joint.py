from pathlib import Path
import numpy as np,csv,json,os,zipfile
assert os.environ.get('COLAB_RELEASE_TAG')
out=Path('/content/scores');os.chdir(out)
def save(name,rows):
 with open(name+'.csv','w') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
metrics=[dict(np.load(f'metrics{s}.npz')) for s in range(4)]
L=[]
for s in range(4):
 p={k:np.load(f'policy_{k}_{s}.npz') for k in ['linear5','local']}
 for mode in ['time','state']:
  yy={r:[] for r in ['blind96','low96']}
  for j,t in enumerate([2,5,10,20]):
   vals=[];choices=[]
   for k in p:
    ls=p[k]['loss'][j]
    V=ls[p[k]['neighbors'][j]].mean(1) if mode=='state' else np.repeat(ls.mean(0)[None],96,axis=0)
    ratio=V/V[:,:1].clip(min=1e-12)
    score=np.where((ratio<=1.0000001).all(-1),ratio.mean(-1),1e8)
    vals.append(score.min(1));choices.append(score.argmin(1))
    gains=np.array(json.load(open(f'gains{s}.json'))[k+'_'+mode][j])
    assert np.allclose(choices[-1]/4,gains)
   winner=np.asarray(vals).argmin(0)
   strength=np.asarray(choices)[winner,np.arange(96)]/4
   for i in range(96):L.append(dict(seed=s,mode=mode,step=t,case=i,gain=strength[i],direction='off' if strength[i]==0 else ['linear5','local'][winner[i]]))
   for r in yy:
    opts=[metrics[s][r+'__'+k+'_'+mode][:,j] for k in p]
    yy[r].append(np.asarray(opts)[winner,np.arange(96)])
  for r in yy:metrics[s][r+'__joint_'+mode]=np.stack(yy[r],1)
save('decisions',L)
freq=[]
for mode in ['time','state']:
 for t in [2,5,10,20]:
  ss=[v for v in L if v['mode']==mode and v['step']==t]
  freq.append(dict(mode=mode,t=t,mean=np.mean([v['gain'] for v in ss]),**{k:sum(v['direction']==k for v in ss) for k in ['off','linear5','local']}))
save('directions',freq)

rows=[];rng=np.random.default_rng(20261224)
I=rng.integers(24,size=(4000,96))+np.arange(96)//24*24
for ref in ['blind96','low96']:
 def get(k):return np.stack([m[ref+'__'+k] for m in metrics])
 for a,b in [('joint_'+m,b) for m in ['time','state'] for b in ['two','linear5','local','linear5_'+m,'local_'+m]]:
  A=get(a);B=get(b)
  for j,t in enumerate([2,5,10,20,'avg']):
   x,y=[v.mean(2) if j==4 else v[:,:,j] for v in [A,B]]
   d=x[:,:,:2]-y[:,:,:2];D=d.mean(0)
   lo,hi=np.quantile(D[I].mean(1),[.025,.975],axis=0)
   g=100*(1-x.mean((0,1))[:2]/y.mean((0,1))[:2])
   rows.append(dict(ref=ref,a=a,b=b,t=t,rel=x[:,:,0].mean(),peak=x[:,:,1].mean(),fieldgain=g[0],peakgain=g[1],lo=lo[0],hi=hi[0],plo=lo[1],phi=hi[1],both=int((D.max(1)<0).sum()),peakworse=int((D[:,1]>0).sum()),fieldworse=int((D[:,0]>0).sum()),tradeoff=int(((D[:,0]<0)&(D[:,1]>0)).sum()),seedwins=int((d.mean(1).max(1)<0).sum()),mass=A[:,:,:,3].max(),minh=A[:,:,:,4].min()))
save('joint',rows)

import matplotlib.pyplot as plt
fig,axs=plt.subplots(2,2,figsize=(10,6.8),layout='constrained')
orig=list(csv.DictReader(open('tradeoffs.csv')))
for i,ref in enumerate(['blind96','low96']):
 for j,(key,title) in enumerate([('fieldgain','Field'),('peakgain','Peak')]):
  ax=axs[i,j];ax.axhline(0,lw=.9,color='black')
  for name,label,c in zip(['local','linear5','local_state','joint_time','joint_state'],['Full nonlinear','Full linear','State nonlinear','Joint time','Joint state'],['#ce6338','#5987b1','#753fa0','#254050','#108267']):
   r=[q for q in [*orig,*rows] if q['a']==name and q['b']=='two' and q['ref']==ref and q['t']!='avg']
   ax.plot([int(q['t']) for q in r],[float(q[key]) for q in r],label=label,color=c,marker='o',ls='--' if name.startswith('joint') else '-')
  ax.set_xticks([2,5,10,20]);ax.set_title(('HLL96' if i==0 else 'LLF96')+' / '+title)
  ax.spines[['right','top']].set_visible(False)
  if j==0:ax.set_ylabel('Error reduction (%)')
  if i:ax.set_xlabel('Forecast step')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.08),ncol=5,frameon=False)
fig.savefig('joint.png',dpi=115,bbox_inches='tight');fig.savefig('joint.pdf',bbox_inches='tight')
with zipfile.ZipFile('/content/final3.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in out.glob('*'):
  if p.is_file():z.write(p,p.name)
print(freq)
