import os,sys,time,json,math,hashlib
from pathlib import Path
import numpy as np
import torch
import zipfile
assert Path('/content').is_dir() and os.environ.get('COLAB_RELEASE_TAG')
ROOT=Path('/content/swinputs')
out=Path('/content/roe');out.mkdir(exist_ok=True)
with zipfile.ZipFile('/content/bundle.zip') as z:z.extractall(ROOT)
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
steps=[20,30,40]
def field(seed):
 rng=np.random.default_rng(seed)
 y,x=(np.mgrid[:48,:48]+.5)/48
 def draw(k):
  u=rng.uniform
  a,b=u(.32,.68,2);r=u(.12,.23);A=u(.35,1.35)
  t=u(0,np.pi);v=(x-a)*np.cos(t)+(y-b)*np.sin(t);w=(y-b)*np.cos(t)-(x-a)*np.sin(t)
  d=v*v+w*w
  if k==0:return 1+A*((d<r*r)&(d>(r*u(.35,.68))**2))
  if k==1:return 1+A*((abs(v)<r)&(abs(w)<r*u(.38,.85)))
  if k==2:return 1+A*np.exp(-d/(r*r*.45))
  if k==4:return 1+A*(abs(v)+abs(w)<r)
  if k==5:return 1+A*(((v-.72*r)**2+w*w<(.62*r)**2)|((v+.72*r)**2+w*w<(.62*r)**2))
  return 1+A*((d<r*r)&((v<0)|(abs(w)>r*.25)))
 H=np.stack([draw(k) for k in range(6) for _ in range(16)])
 return H
def prevset():
 rng=np.random.default_rng(3140721)
 y,x=(np.mgrid[:48,:48]+.5)/48
 def draw(k):
  u=rng.uniform
  a,b=u(.32,.68,2);r=u(.12,.23);A=u(.35,1.35)
  t=u(0,np.pi);v=(x-a)*np.cos(t)+(y-b)*np.sin(t);w=(y-b)*np.cos(t)-(x-a)*np.sin(t)
  d=v*v+w*w
  if k==0:return 1+A*((d<r*r)&(d>(r*u(.35,.68))**2))
  if k==1:return 1+A*((abs(v)<r)&(abs(w)<r*u(.38,.85)))
  if k==2:return 1+A*np.exp(-d/(r*r*.45))
  if k==4:return 1+A*(abs(v)+abs(w)<r)
  if k==5:return 1+A*(((v-.72*r)**2+w*w<(.62*r)**2)|((v+.72*r)**2+w*w<(.62*r)**2))
  return 1+A*((d<r*r)&((v<0)|(abs(w)>r*.25)))
 H=np.stack([draw(k) for k in range(6) for _ in range(20)])
 assert len(np.unique(H,axis=0))==120
 return H
oldH=field(58394702)
fresh=field(87264310)
H=np.concatenate([oldH,fresh])
np.save(out/'initial.npy',H)
devH=np.load(ROOT/'blind96.npy')[:,0]
init=torch.tensor(np.concatenate([devH,H.astype('f4')]))
allH=np.concatenate([init.numpy(),prevset().astype('f4'),np.load(ROOT/'hll48.npy')[:,0]])
assert len(np.unique(allH,axis=0))==len(allH)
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
 prev=np.load(ROOT/f'long{seed}.npz')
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
  dev=torch.tensor(prev['dev'][j])
  baseF=F[:96]
  if j==0:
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
  methods=dict(off=torch.zeros(192,dtype=torch.long),prior=torch.full((192,),4,dtype=torch.long),guard=choose(),frozen=choose(fr=True),minimax=choose(worst=True),one=choose(cols=(0,1)),global2=choose(96),binary=choose(binary=True),field=choose(cols=(0,2)),margin=choose(bonus=1),near8=choose(8),near32=choose(32))
  for key in ['guard','frozen','global2','binary','margin','one','minimax']:
   assert np.array_equal(methods[key][:96].numpy(),prev[key][j]),key
  for name,val in methods.items():rec.setdefault(name,[]).append(val.numpy())
  rec.setdefault('cand',[]).append(c[96:].float().numpy())
 np.savez(out/f'freeze{seed}.npz',**{k:np.stack(v) for k,v in rec.items()})
 print('frozen, archived decisions matched',seed,flush=True)
with torch.no_grad():
 for seed in range(4):predict(seed)
import hashlib
json.dump({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('freeze*.npz')},open(out/'manifest.json','w'))
print('FROZEN')