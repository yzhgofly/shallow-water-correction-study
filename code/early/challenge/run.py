"""Independent shallow-water test. All computation on a private Kaggle CPU."""
import os
assert os.path.isdir('/kaggle/working')
import numpy as np,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path('/kaggle/working')
def flux(q,axis):
 h,a,b=q
 u=a/h;v=b/h
 vel=u if axis==2 else v
 p=h*h*.5
 F=np.stack([h*vel,a*vel+(p if axis==2 else 0),b*vel+(p if axis==1 else 0)])
 s=abs(vel)+np.sqrt(h)
 return .5*(F+np.roll(F,-1,axis=axis+1)-np.maximum(s,np.roll(s,-1,axis=axis))*(np.roll(q,-1,axis=axis+1)-q))
def run(batch):
 N=48
 idx=np.arange(batch*16,batch*16+16)
 r=np.random.default_rng(561923+batch)
 def sample(l,u):return r.uniform(l,u,(16,1,1))
 y,x=np.mgrid[:N,:N];x=(x+.5)/N;y=(y+.5)/N
 cx=sample(.3,.7);cy=sample(.3,.7)
 radius=sample(.085,.20);amp=sample(.25,.95)
 if idx[0]>=96:amp=sample(1.05,1.55)
 if idx[0]>=192:amp=sample(.25,.95)
 ratio=sample(1.45,1.95) if idx[0]>=192 else np.ones_like(amp)
 if idx[0]>=288:
  amp=sample(.25,.95);radius=sample(.065,.115)
 h=1+amp*((x-cx)**2/ratio+(y-cy)**2*ratio<radius**2)
 if idx[0]>=288:
  h=1+amp*((x-.23)**2+(y-cy)**2<radius**2)+sample(.25,.95)*((x-.72)**2+(y-cx)**2<sample(.065,.115)**2)
 q=np.stack([h,h*0,h*0]);a=[h.astype('f4')];mx=0.;mn=1.;mass=h.sum((1,2));drift=0.
 for t in range(100):
  h,u,v=q
  mx=max(mx,float(np.max((abs(u/h)+abs(v/h)+2*np.sqrt(h))*.14)))
  fx=flux(q,2);fy=flux(q,1)
  q=q-.14*((fx-np.roll(fx,1,axis=3))+(fy-np.roll(fy,1,axis=2)))
  mn=min(mn,float(q[0].min()))
  drift=max(drift,float(np.max(abs(q[0].sum((1,2))/mass-1))))
  if t%4==3:a.append(q[0].astype('f4'))
 assert mn>0 and mx<1 and drift<1e-11
 return np.stack(a,axis=1),np.concatenate([cx,cy,radius,amp,ratio],axis=1).squeeze(2),[mx,mn,drift]
with ProcessPoolExecutor(max_workers=3) as ex:
 data,params,tests=zip(*ex.map(run,range(24)))
np.save(ROOT/'challenge.npy',np.concatenate(data))
np.save(ROOT/'params.npy',np.concatenate(params))
json.dump(dict(n=384,grid=48,g=1,boundary="periodic",solver="local Lax-Friedrichs",time_step_over_dx=.14,steps_per_frame=4,frames=26,max_cfl=float(np.max(tests,0)[0]),min_depth=float(np.min(tests,0)[1]),max_mass_drift=float(np.max(tests,0)[2])),open(ROOT/'checks.json','w'))
