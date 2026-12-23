import numpy as np,os,zipfile,json,hashlib,csv
from pathlib import Path
assert os.environ.get("COLAB_RELEASE_TAG")
os.chdir('/content/roe')
root=Path('/content/swinputs')
for path,digest in json.load(open('manifest.json')).items():
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
def save(n,rows):
 with open(n+'.csv','w') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
f=[dict(np.load(f'freeze{i}.npz')) for i in range(4)]
def read(k):return np.stack([a[k] for a in f])
C=read('cand')
H=np.load('initial.npy')
R=np.load('roe96.npy').transpose(1,0,2,3)
r144=np.load('roe144.npy').transpose(1,0,2,3)
sub=np.array([96+i*16+l for i in range(6) for l in range(2)])
def scores(c,r):
 x=c.astype(float)
 err=np.sqrt(((x-r)**2).mean((-2,-1))/(r**2).mean((-2,-1)))
 bias=x.max((-2,-1))-r.max((-2,-1))
 return np.stack([err,np.abs(bias),bias],-1)
A=scores(C,R[:,:,None])
B=scores(C[:,:,sub],r144[:,:,None])
E=scores(R[:,sub],r144)
mass=np.abs(C.mean((-1,-2),dtype=float)/H.mean((-1,-2))[None,None,:,None]-1)
print('drift',mass.max(),'min',C.min(),flush=True)
assert mass.max()<1.e-6 and C.min()>0
T=np.stack([np.load(root/f'long{i}.npz')['actual'] for i in range(4)])
steps=[20,30,40]
keys=['off','prior','quarter','half','guard','global2','binary','margin','minimax','frozen','one','near8','near32','field']
names=['ring','rectangle','gaussian','slot','diamond','double']
def ix(k):
 if k in ['quarter','half']:return np.full((4,3,192),1 if k=='quarter' else 2)
 return read(k)
def take(a,i):
 return np.take_along_axis(a,i[...,None,None],axis=3).squeeze(3)
def pct(a,b):return 100*(1-a/b)
rng=np.random.default_rng(641078)
I=rng.integers(16,size=(5000,96))+np.arange(96)//16*16
rows=[];pairs=[];joint=[];checks=[];detail=[];sens=[]
for j,step in enumerate(steps):
 for method in keys:
  idx=ix(method)
  pred=take(A,idx)[:,j]
  for label,ii in [('paired',slice(0,96)),('fresh',slice(96,192))]:
   y=pred[:,ii];base=A[:,j,ii,0];mean=y.mean((0,1))
   d=y-base
   for k,metric in enumerate(['field','peak']):
    v=d[:,:,k].mean(0)
    lo,hi=np.quantile(v[I].mean(1),[.025,.975])
    rows.append(dict(set=label,t=step,method=method,metric=metric,base=base[:,:,k].mean(),mean=mean[k],pct=pct(mean[k],base[:,:,k].mean()),bias=mean[2],lo=lo,hi=hi,winseed=int((d[:,:,k].mean(1)<0).sum()),better=int((v<0).sum()),worse=int((v>0).sum()),off=(idx[:,j,ii]==0).mean(),both=int((d[:,:,:2].mean(0).max(1)<0).sum())))
   if method=='guard':
    for basekey in ['prior','quarter','half','global2','margin','binary','one','frozen']:
     comp=take(A,ix(basekey))[:,j,ii]
     for k,metric in enumerate(['field','peak']):
      v=(y-comp)[:,:,k].mean(0)
      lo,hi=np.quantile(v[I].mean(1),[.025,.975])
      pairs.append(dict(set=label,t=step,base=basekey,metric=metric,pct=pct(mean[k],comp[:,:,k].mean()),diff=v.mean(),lo=lo,hi=hi))
   if label=='fresh':
    for l,shape in enumerate(names):
     s=slice(l*16,l*16+16)
     g=pct(y[:,s,:2].mean((0,1)),base[:,s,:2].mean((0,1)))
     detail.append(dict(t=step,shape=shape,method=method,field=g[0],peak=g[1],off=(idx[:,j,ii][:,s]==0).mean()))
  prev=take(T,idx[:,:,:96])[:,j]
  a=np.concatenate([prev,pred[:,:96,:2]],-1);o=np.concatenate([T[:,j,:,0],A[:,j,:96,0,:2]],-1)
  delta=(a-o).mean(0)
  g=pct(a.mean((0,1)),o.mean((0,1)))
  fdelta=delta[:,::2]
  joint.append(dict(t=step,method=method,**dict(zip(['Hfield','Hpeak','Lfield','Lpeak','Rfield','Rpeak'],g)),allfield=(fdelta.max(-1)<0).sum(),all6=(delta.max(-1)<0).sum(),anyworse=(delta.max(-1)>0).sum(),mixed=((fdelta.max(-1)>0)&(fdelta.min(-1)<0)).sum(),worst_field=a[:,:,::2].mean(0).max(-1).mean()))
  b=take(B,idx[:,:,sub])[:,j]
  r=pred[:,sub]
  for k,metric in enumerate(['field','peak']):
   sens.append(dict(t=step,method=method,metric=metric,r96=pct(r[:,:,k].mean(),A[:,j,sub,0,k].mean()),r144=pct(b[:,:,k].mean(),B[:,j,:,0,k].mean()),discrepancy=E[j,:,k].mean()))
save('effects',rows);save('paired',pairs);save('families',detail);save('joint',joint);save('mesh',sens)
np.savez_compressed('losses.npz',roe=A,coarse=T,subset=B,drift=mass,**{m:ix(m) for m in keys})
for r in rows:
 if r['method'] in ['guard','prior','half'] and r['set']=='fresh':print(r['t'],r['metric'],r['method'],round(r['pct'],3),r['better'],r['worse'])
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(10,4.5))
fig.subplots_adjust(bottom=.27,wspace=.24,top=.79,left=.09,right=.98)
for ax,metric in zip(axs,['field','peak']):
 for n,label,col,mark in [('prior','Full schedule','#c35828','o'),('half','Half','#5870a3','s'),('guard','Frozen risk rule','#007264','D')]:
  values=[v for v in rows if v['method']==n and v['metric']==metric and v['set']=='fresh']
  x=np.array(steps)+dict(prior=-.8,half=0,guard=.8)[n]
  y=np.array([v['pct'] for v in values])
  L=np.array([-100*v['hi']/v['base'] for v in values])
  H=np.array([-100*v['lo']/v['base'] for v in values])
  ax.errorbar(x,y,yerr=[y-L,H-y],fmt=mark+'-',color=col,label=label,capsize=4)
 ax.axhline(0,color='black',lw=.8);ax.set_xticks(steps);ax.set_xlabel('Step')
 ax.set_title('Relative depth error' if metric=='field' else 'Peak-height error')
 ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Reduction vs projection alone (%)')
fig.suptitle('Unseen Roe reference  /  96 new initial fields',fontsize=15)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.savefig('transfer.png',dpi=122);fig.savefig('transfer.pdf')
with zipfile.ZipFile('/content/summary.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in Path.cwd().glob('*'):
  if p.suffix in ['.csv','.json','.pdf','.png'] or p.name=='losses.npz':z.write(p,p.name)
print('SAVED')

