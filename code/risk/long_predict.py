import os,sys,time,json,math,hashlib
from pathlib import Path
import numpy as np
import torch
import zipfile
assert Path('/content').is_dir() and os.environ.get('COLAB_RELEASE_TAG')
ROOT=Path('/content/swinputs')
out=Path('/content/scores5');out.mkdir(exist_ok=True)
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
with zipfile.ZipFile('/content/frozen.zip') as z:z.extractall(ROOT)
steps=[20,30,40]
def read(k):return torch.tensor(np.load(k+'.npy'),device=device)
sol=[read('/content/'+k) for k in ['hll_long','llf_long']]
old=[v[:96] for v in sol];new=[v[96:] for v in sol]
init=sol[0][:,0];assert torch.equal(init,sol[1][:,0])
def features(p,h,d):
 a=p-avg(p)
 norm=lambda x:x.square().mean((-1,-2)).sqrt()
 return torch.stack([h.amax((-1,-2))-1,avg(h).flatten()-1,norm(a),a.amax((-1,-2)),norm(lap(p)),norm(d)],1)
def loss(c,t):
 return torch.stack([torch.stack([rel(c,v[:,None]),abs(c.amax((-2,-1))-v[:,None].amax((-2,-1)))],-1) for v in t],2).reshape(len(c),5,4)
def predict(seed):
 net=load('two','raw',seed)
 # save only selected horizons
 ys=[]
 for batch in init.split(32):
  ys.append(forecast(net,batch,40,'proj')[0][:,[t-1 for t in steps]].double())
 y=torch.cat(ys)
 fits=json.load(open(ROOT/f'blindfits{seed}.json'))
 schedule=json.load(open(ROOT/f'gains{seed}.json'))['linear5_time']
 prev=np.load(ROOT/f'metrics{seed}.npz')
 m=avg(init.double())
 rec={};replay=[]
 for j,t in enumerate(steps):
  h=3;t0=20
  p=y[:,j]
  a=p-avg(p)
  def high(k):return a-torch.nn.functional.avg_pool2d(torch.nn.functional.pad(a[:,None],(k//2,)*4,mode='circular'),k,stride=1)[:,0]
  z=torch.stack([a]+[high(k) for k in [3,5,9,15]],-1)
  beta=torch.tensor(next(i[3] for i in fits if i[:3]==['matched','linear',t0]),dtype=torch.double)
  assert len(set(schedule[h]))==1
  d=z@beta
  F=features(p,init.double(),d)
  c=torch.stack([p]+[project(p+(i/4)*schedule[h][0]*d,m).double() for i in range(1,5)],1)
  dev=loss(c[:96],[v[:,t].double() for v in old])
  baseF=F[:96]
  if j==0:
   replay.append(float(abs(dev[:,4,:2].numpy()-prev['blind96__linear5_time'][:,3,:2]).max()))
   fdev=dev;fref=baseF
  X=(F[96:]-baseF.mean(0))/baseF.std(0).clamp_min(1e-8)
  Z=(baseF-baseF.mean(0))/baseF.std(0).clamp_min(1e-8)
  ids=torch.cdist(X,Z).argsort(1)
  def choose(k=16,cols=(0,1,2,3),bonus=0,binary=False,worst=False,fr=False):
   if fr:
    fi=torch.cdist((F[96:]-fref.mean(0))/fref.std(0).clamp_min(1e-8),(fref-fref.mean(0))/fref.std(0).clamp_min(1e-8)).argsort(1)
    sample=fdev[fi[:,:k]][:,:,:,list(cols)]
   else:sample=dev[ids[:,:k]][:,:,:,list(cols)]
   delta=sample-sample[:,:,:1]
   ratio=(delta.mean(1)+bonus*delta.std(1)/np.sqrt(k))/sample[:,:,:1].mean(1).clamp_min(1.e-10)
   score=ratio.mean(-1).masked_fill((ratio>0).any(-1),1e6)
   if worst:score=ratio.max(-1).values
   if binary:score[:,1:4]=1e6
   return score.argmin(1)
  methods=dict(off=torch.zeros(96,dtype=torch.long),prior=torch.full((96,),4,dtype=torch.long),guard=choose(),frozen=choose(fr=True),minimax=choose(worst=True),one=choose(cols=(0,1)),global2=choose(96),binary=choose(binary=True),field=choose(cols=(0,2)),margin=choose(bonus=1),near8=choose(8),near32=choose(32))
  # Only after freezing decisions, evaluate on the two new references.
  actual=loss(c[96:],[v[:,t].double() for v in new])
  drift=(avg(c[96:])/m[96:,None]-1).abs().flatten(2).squeeze(-1)
  bottom=c[96:].amin((-1,-2))
  assert actual.isfinite().all() and drift.max()<1e-6 and bottom.min()>0
  for name,value in dict(**methods,actual=actual,drift=drift,bottom=bottom,dev=dev,ids=ids,features=X).items():
   rec.setdefault(name,[]).append(value.numpy())
  rec.setdefault('priorgain',[]).append(schedule[h][0])
 print(seed,'replay',max(replay),flush=True)
 assert max(replay)<1e-3
 np.savez_compressed(out/f'long{seed}.npz',replay=replay,**{k:np.stack(v) for k,v in rec.items()})
with torch.no_grad():
 for seed in range(4):predict(seed)
print('INFERENCE OK')