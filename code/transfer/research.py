import os,sys,time,json,math,hashlib
from pathlib import Path
import numpy as np
import torch
import zipfile
assert Path('/content').is_dir() and os.environ.get('COLAB_RELEASE_TAG')
ROOT=Path('/content/swinputs')
out=Path('/content/scores');out.mkdir(exist_ok=True)
with zipfile.ZipFile('/content/inputs.zip') as z:z.extractall(ROOT)
sys.path.insert(0,str(ROOT));os.chdir(out)
from operators import FNO2d,ConvNeXtNO2d
torch.set_num_threads(2)
device='cpu';coarse=False
hist=dup=params=ROOT
def make(arch):
 if arch in ['two','copy']:return FNO2d(2,1,width=32,modes1=10,modes2=10,n_layers=4)
 if coarse:return FNO2d(1,1,width=16,modes1=4,modes2=4,n_layers=3)
 if arch=='fno':return FNO2d(1,1,width=32,modes1=10,modes2=10,n_layers=4)
 return ConvNeXtNO2d(1,1,dim=32,depth=4,padding_mode='circular')
def load(arch,mode,seed):
 src={'two':hist,'copy':dup,'fno':params}[arch]
 stem=f'fno_{mode}_{seed}'
 net=make(arch)
 net.load_state_dict(torch.load(src/(stem+'.pt'),map_location='cpu',weights_only=True))
 net=net.to(device).eval()
 info=json.loads((src/(stem+'.json')).read_text())
 mu,sd=info['mu'],info['sd']
 def ff(x,prev):
  inp=torch.stack([x,prev],1) if arch=='two' else torch.stack([x,x],1) if arch=='copy' else x[:,None]
  return x+sd*net((inp-mu)/sd)[:,0]
 return ff
avg=lambda x:x.mean((-1,-2),keepdim=True)
def project(x,m):
 # Euclidean projection with exact simplex fallback on dry cells.
 y=x.double();z=y-avg(y)+m
 if z.amin()<0:
  u=y.flatten(1).sort(1,descending=True).values
  c=(u.cumsum(1)-m.flatten(1)*u.shape[1])/torch.arange(1,u.shape[1]+1,device=device)
  tau=c.gather(1,(u>c).sum(1,keepdim=True)-1)
  z=(y-tau[:,:,None]).relu()
 return z.float()
def lap(x):
 if coarse:
  a=torch.nn.functional.pad(x[:,None],(1,1,1,1),mode='replicate')[:,0]
  return (a[:,1:-1,2:]+a[:,1:-1,:-2]+a[:,2:,1:-1]+a[:,:-2,1:-1]-4*x)*.25
 return (x.roll(1,1)+x.roll(-1,1)+x.roll(1,2)+x.roll(-1,2)-4*x)*.25
def design(x,prev,p,kind):
 e=x-avg(x);a=p-x;v=x-prev;l=lap(x)
 terms=[l,lap(l)]
 if kind!='physics':terms.extend([a,lap(a)])
 if kind!='memoryless':terms.extend([v,lap(v)])
 if kind=='linearplus':
  terms.extend([lap(lap(l)),lap(lap(a)),lap(lap(v)),lap(lap(lap(l))),lap(lap(lap(a))),lap(lap(lap(v))),lap(lap(lap(lap(l))))])
 elif kind!='constant':
  terms.extend([e*l,lap(e**2),e**2*l])
  if kind!='physics':terms.extend([e*a,e*lap(a)])
  if kind!='memoryless':terms.extend([e*v,e*lap(v)])
 return torch.stack([u-avg(u) for u in terms],-1)
def solve(net,kind):
 # Ridge correction around projected neural prediction, or around persistence for physics.
 A=B=None
 for t in range(1,25):
  x=fit[:,t];prev=fit[:,t-1];y=fit[:,t+1]
  p=project(net(x,prev),avg(x.double())) if kind!='physics' else x
  z=design(x,prev,p,kind).flatten(0,2).double()
  err=(y-p).reshape(-1,1).double()
  if A is None:A=z.T@z;B=z.T@err
  else:A+=z.T@z;B+=z.T@err
 D=A.diag().clamp(min=1.e-10)
 return torch.linalg.solve(A+.001*torch.diag(D),B).flatten().float()
def forecast(net,x,steps,kind,coef=None,gain=1.):
 initial=x;m=avg(x.double());prev=x;v=[];ys=[]
 for t in range(steps):
  raw=net(x,prev) if kind!='physics' else x
  p=project(raw,m)
  if kind=='unconstrained':
   if t==0:u=raw
   else:u=raw+gain*(design(x,prev,p,'adaptive')@coef)
  elif kind=='none':u=raw
  elif kind in ['proj','once']:u=p if kind=='proj' or t==steps-1 else raw
  elif kind=='rescale':
   z=raw.relu().double()
   u=(z*m/avg(z).clamp(min=1e-12)).float()
  elif t==0:u=p
  else:
   delta=design(x,prev,p,kind)@coef
   u=project(p+gain*delta,m)
  if t==9:v.append((raw-p).square().mean((1,2)).sqrt())
  prev,x=x,u
  ys.append(x)
 return torch.stack(ys,1),v[0]
def rel(y,t):return ((y-t).square().mean((-1,-2))/t.square().mean((-1,-2))).sqrt()
def tune(net,kind):
 beta=solve(net,kind)
 grid=[0.,.25,.5,.75,1.]
 losses=[]
 for g in grid:
  y,_=forecast(net,val[:,0],20,kind,beta,g)
  s=rel(y,val[:,1:21]).mean()
  losses.append(float(s) if torch.isfinite(s) else 1e20)
 return beta,grid[int(np.argmin(losses))],losses
def metrics(y,seq):
 t=seq[:,1:21]
 assert torch.isfinite(y).all()
 drift=abs(avg(y.double())/avg(seq[:,:1].double())-1).flatten(2).squeeze(-1)
 peak=abs(y.amax((-1,-2))-t.amax((-1,-2)))
 return torch.stack([rel(y,t).double(),drift,peak.double(),y.amin((-1,-2)).double()],-1).cpu().numpy()

def decide(loss):
 # loss [cases, gains, 2]; ratios of group means
 a=loss.mean(0)
 r=a/a[:1].clamp_min(1e-12)
 ok=(r<=1.0000001).all(-1)
 return int(r.mean(-1).masked_fill(~ok,1e8).argmin())
def summary(p,init,d):
 a=p-avg(p)
 norm=lambda x:x.square().mean((-1,-2)).sqrt()
 return torch.stack([init.amax((-1,-2))-1,avg(init).flatten()-1,norm(a),a.amax((-1,-2)),norm(lap(p)),norm(d)],1)
def gate(y,dirs,dev,seed,tag):
 grid=torch.arange(5,dtype=torch.double)/4
 allc=[];losses=[];ind=[];features=[]
 for j,t in enumerate(steps):
  p=y[48:,j];d=dirs[48:,j]
  truth=dev[:,t].double()
  cand=torch.stack([p if not g else project(p+g*d,avg(init[48:].double())).double() for g in grid],1)
  loss=torch.stack([rel(cand[:96],truth[:,None]),(cand[:96].amax((-1,-2))-truth[:,None].amax((-1,-2))).abs()],-1)
  h=summary(p,init[48:].double(),d)
  h=(h-h[:96].mean(0))/h[:96].std(0).clamp_min(1e-8)
  idx=torch.cdist(h[96:],h[:96]).topk(16,largest=False).indices
  ind.append(idx);losses.append(loss);allc.append(cand[96:]);features.append(h)
 const=decide(torch.cat(losses))
 results={};ledger={}
 for mode in ['pooled','time','state','safe']:
  ys=[];gs=[]
  for j,L in enumerate(losses):
   t=decide(L)
   ids=[const if mode=='pooled' else t if mode=='time' else decide(L[i]) if mode=='state' else min(t,decide(L[i])) for i in ind[j]]
   ys.append(allc[j][torch.arange(96),ids])
   gs.append(grid[ids].tolist())
  results[tag+'_'+mode]=torch.stack(ys,1)
  ledger[tag+'_'+mode]=gs
 np.savez_compressed(out/f'policy_{tag}_{seed}.npz',loss=torch.stack(losses).numpy(),neighbors=torch.stack(ind).numpy(),features=torch.stack(features).numpy())
 return results,ledger
steps=[2,5,10,20]
def read(n):return torch.tensor(np.load(next(ROOT.rglob(n+'.npy'))),device=device)
train=read('hll48')[torch.arange(144,device=device)%36<12]
refs={k:read(k) for k in ['blind96','low96']}
dev=read('hll48')[torch.arange(144)%36>=12]
init=torch.cat([train[:,0],dev[:,0],refs['blind96'][:,0]])
assert torch.equal(init[144:],refs['low96'][:,0])
assert len(set(v.tobytes() for v in init.cpu().numpy()))==240
def features(x):
 a=x-avg(x)
 low=torch.nn.functional.avg_pool2d(torch.nn.functional.pad(a[:,None],(2,2,2,2),mode='circular'),5,stride=1)[:,0]
 high=a-low
 return torch.stack([v-avg(v) for v in [a,high,a*a,a*high,high*high]],-1).double()

@torch.no_grad()
def run(seed):
 net=load('two','raw',seed)
 y=forecast(net,init,20,'proj')[0][:,[t-1 for t in steps]].double()
 preds={'two':y[144:]};book={}
 fits=json.load(open(next(ROOT.rglob(f'fits{seed}.json'))))
 for tag in ['scale','bands','local','linear5']:
  ys=[];dirs=[]
  for j,t in enumerate(steps):
   p=y[:,j]
   if tag=='linear5':
    a=p-avg(p)
    def high(k):return a-torch.nn.functional.avg_pool2d(torch.nn.functional.pad(a[:,None],(k//2,)*4,mode='circular'),k,stride=1)[:,0]
    z=torch.stack([a]+[high(k) for k in [3,5,9,15]],-1)
    X=z[:48].reshape(-1,5)
    b=(train[:,t].double()-p[:48]).flatten()
    A=X.T@X
    coef=torch.linalg.solve(A+.001*torch.diag(A.diag().clamp_min(1e-10)),X.T@b)
    fits.append(['matched','linear',t,coef.tolist()])
   else:
    coef=torch.tensor(next(row[3] for row in fits if row[:3]==['hll48',tag,t]),device=device,dtype=torch.double)
    z=features(p)[...,:len(coef)]
   dirs.append(z@coef)
   ys.append(project(p+z@coef,avg(init.double()))[144:].double())
  preds[tag]=torch.stack(ys,1)
  if tag in ['local','linear5']:
   more,log=gate(y,torch.stack(dirs,1),dev,seed,tag);preds.update(more);book.update(log)
 json.dump(book,open(out/f'gains{seed}.json','w'))
 result={}
 for k,v in refs.items():
  truth=v[:,steps].double()
  for name,y in preds.items():
   bias=y.amax((-2,-1))-truth.amax((-2,-1))
   m=(avg(y)/avg(init[144:].double())[:,None]-1).abs().flatten(2)[:,:,0]
   metrics=torch.stack([rel(y,truth),bias.abs(),bias,m,y.amin((-2,-1))],-1)
   assert torch.isfinite(metrics).all() and metrics[:,:,-1].min()>0 and m.max()<1e-5
   result[k+'__'+name]=metrics.cpu().numpy()
  result[k+'__vslinear']=result[k+'__local']
  for method in ['pooled','time','state','safe']:
   result[k+'__matched_'+method]=result[k+'__local_'+method]
   result[k+'__fixed_'+method]=result[k+'__local_'+method]
 np.savez_compressed(out/f'metrics{seed}.npz',**result)
 json.dump(fits,open(out/f'blindfits{seed}.json','w'))
 print(seed,'OK',flush=True)
for seed in range(4):run(seed)

import numpy as np,csv,json
f=[np.load(f'metrics{i}.npz') for i in range(4)]
rng=np.random.default_rng(110762)
rows=[]; audit=[]
for group,ix in zip(['ring','rectangle','smooth','slot','all'],[slice(i,i+24) for i in range(0,96,24)]+[slice(None)]):
 n=96 if group=='all' else 24
 draws=(rng.integers(24,size=(4000,n))+np.arange(n)//24*24)
 for key in f[0].files:
  ref,name=key.split('__')
  base='linear5_'+name[8:] if name.startswith('matched_') else 'local' if name.startswith('fixed_') else 'linear5' if name=='vslinear' else 'two'
  a=np.stack([u[key][ix] for u in f])
  b=np.stack([u[ref+'__'+base][ix] for u in f])
  for j,t in enumerate([2,5,10,20]):
   x=a[:,:,j];y=b[:,:,j]
   d=x[:,:,:2]-y[:,:,:2]
   lo,hi=np.quantile(d.mean(0)[draws].mean(1),[.025,.975],axis=0)
   gain=100*(1-x.mean((0,1))[:2]/y.mean((0,1))[:2])
   rows.append(dict(group=group,ref=ref,step=t,name=name,base=base,rel=x[:,:,0].mean(),peak=x[:,:,1].mean(),bias=x[:,:,2].mean(),mass=x[:,:,3].max(),minh=x[:,:,4].min(),relgain=gain[0],peakgain=gain[1],lo=lo[0],hi=hi[0],plo=lo[1],phi=hi[1],wins=int((d.mean(1)[:,0]<0).sum()),pwins=int((d.mean(1)[:,1]<0).sum())))
with open('blind.csv','w') as h:
 w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
for ax,key,title in zip(axs,['relgain','peakgain'],['Depth field','Peak height']):
 for i,(k,name) in enumerate([('blind96','linear5'),('blind96','local'),('low96','linear5'),('low96','local')]):
  v=[r[key] for r in rows if r['ref']==k and r['name']==name and r['step']==20 and r['group']!='all']
  ax.bar(np.arange(4)+(i-1.5)*.2,v,width=.19,label=['HLL linear','HLL nonlinear','LLF linear','LLF nonlinear'][i],color=['#84bcb5','#14685c','#e6a171','#ac4820'][i])
 ax.axhline(0,color='k',lw=.8);ax.set_xticks(range(4),['Ring','Rectangle','Gaussian','Slotted'])
 ax.set_title(title);ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Error reduction vs projected two-frame model (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
fig.suptitle('Transfer of five-coefficient corrections to unseen shapes at step 20')
fig.savefig('blind.pdf');fig.savefig('blind.png',dpi=145)

led=[json.load(open(f'gains{i}.json')) for i in range(4)]
with open('frequency.csv','w') as h:
 w=csv.writer(h);w.writerow(['method','step','off','quarter','half','threequarter','full','mean'])
 for k in led[0]:
  for j,t in enumerate([2,5,10,20]):
   g=np.array([l[k][j] for l in led])
   w.writerow([k,t,*[(g==p).mean() for p in [0,.25,.5,.75,1]],g.mean()])
for r in rows:
 if r['group']=='all' and r['ref']=='blind96' and r['name'] in ['local','linear5','local_time','local_safe','local_state','local_pooled']:print(r['name'],r['step'],round(r['relgain'],2),round(r['peakgain'],2))
import zipfile
with zipfile.ZipFile('/content/gateResults.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in out.glob('*'):
  if p.is_file():z.write(p,p.name)
print('OK')
