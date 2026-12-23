from pathlib import Path
import numpy as np,json
from numba import njit,prange,set_num_threads
assert Path('/kaggle/working').is_dir()
set_num_threads(min(3,__import__('numba').get_num_threads()))
@njit
def mm(a,b):
 return 0. if a*b<=0 else (a if abs(a)<abs(b) else b)
@njit
def rhs(q,order):
 n=len(q)
 d=np.zeros_like(q)
 L=np.empty(3);R=np.empty(3)
 for i in range(n):
  for j in range(n):
   for k in range(2):
    x=1-k;y=k
    a=(i+x)%n;b=(j+y)%n
    for c in range(3):
     l=q[i,j,c];r=q[a,b,c]
     if order:
      L[c]=l+.5*mm(l-q[i-x,j-y,c],r-l)
      R[c]=r-.5*mm(r-l,q[(a+x)%n,(b+y)%n,c]-r)
     else:L[c]=l;R[c]=r
    u=L[1+k]/L[0];v=R[1+k]/R[0]
    sl=min(0.,u-np.sqrt(L[0]),v-np.sqrt(R[0]))
    sr=max(0.,u+np.sqrt(L[0]),v+np.sqrt(R[0]))
    if not order:sr=max(sr,-sl);sl=-sr
    for c in range(3):
     f=u*L[c];g=v*R[c]
     if c==1+k:f+=.5*L[0]**2;g+=.5*R[0]**2
     flux=.14*(sr*f-sl*g+sl*sr*(R[c]-L[c]))/(sr-sl)
     d[i,j,c]-=flux;d[a,b,c]+=flux
 return d
@njit(parallel=True)
def solve(H,r,order):
 n=r*48
 z=np.empty((len(H),21,48,48),np.float64)
 checks=np.zeros((len(H),3))
 for p in prange(len(H)):
  q=np.zeros((n,n,3))
  for i in range(n):
   for j in range(n):q[i,j,0]=H[p,i//r,j//r]
  z[p,0]=H[p]
  checks[p,0]=1.
  for t in range(80*r):
   w=q+rhs(q,order)
   if order:
    checks[p,0]=min(checks[p,0],w[:,:,0].min())
    q=.5*(q+w+rhs(w,order))
   else:q=w
   h=q[:,:,0]
   checks[p,0]=min(checks[p,0],h.min())
   checks[p,1]=max(checks[p,1],abs(h.mean()/H[p].mean()-1))
   checks[p,2]=max(checks[p,2],.14*((np.abs(q[:,:,1])+np.abs(q[:,:,2]))/h+2*np.sqrt(h)).max())
   if (t+1)%(4*r)==0:
    for i in range(48):
     for j in range(48):z[p,(t+1)//(4*r),i,j]=h[i*r:(i+1)*r,j*r:(j+1)*r].mean()
 return z,checks
rng=np.random.default_rng(897432)
y,x=(np.mgrid[:48,:48]+.5)/48
def draw(k):
 u=rng.uniform
 a,b=u(.3,.7,2);r=u(.085,.20);A=u(1.05,1.55) if k==1 else u(.25,.95)
 E=u(1.45,1.95) if k==2 else 1
 if k==3:return 1+A*((x-.23)**2+(y-a)**2<u(.065,.115)**2)+u(.25,.95)*((x-.72)**2+(y-b)**2<u(.065,.115)**2)
 return 1+A*((x-a)**2/E+(y-b)**2*E<r*r)
H=np.stack([draw(k) for k in range(4) for _ in range(36)])
assert len(np.unique(H,axis=0))==144
info={}
for name,r,o in [('llf48',1,False),('hll48',1,True),('hll96',2,True)]:
 z,b=solve(np.concatenate([H,np.ones_like(H[:1])]),r,o)
 print(name,b.min(0),b.max(0),flush=True)
 assert np.isfinite(z).all() and b[:,0].min()>0 and b[:,1].max()<1e-10 and b[:,2].max()<1 and (z[-1]==1).all()
 info[name]=[b[:,0].min(),b[:,1].max(),b[:,2].max()]
 np.save(name+'.npy',z[:-1].astype('f4'))
 json.dump(info,open('audit.json','w'))
