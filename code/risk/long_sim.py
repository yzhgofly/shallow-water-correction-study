import os
assert os.environ.get("COLAB_RELEASE_TAG")
os.chdir('/content')
from pathlib import Path
import numpy as np,json
from numba import njit,prange,set_num_threads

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
 z=np.empty((len(H),41,48,48),np.float64)
 checks=np.zeros((len(H),3))
 for p in prange(len(H)):
  q=np.zeros((n,n,3))
  for i in range(n):
   for j in range(n):q[i,j,0]=H[p,i//r,j//r]
  z[p,0]=H[p]
  checks[p,0]=1.
  for t in range(160*r):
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
rng=np.random.default_rng(58394702)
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
dev=np.load('/content/swinputs/blind96.npy')[:,0].astype(float)
H=np.concatenate([dev,H])
assert len(np.unique(H.astype('f4'),axis=0))==192
seen=np.concatenate([np.load('/content/swinputs/hll48.npy')[:,0],np.load('/content/hll_new.npy')[:,0]])
assert len(np.unique(np.concatenate([seen,H.astype('f4')]),axis=0))==len(seen)+192
info={}
for name,r,o in [('hll_long',2,True),('llf_long',2,False)]:
 z,b=solve(H,r,o)
 assert np.isfinite(z).all() and b[:,0].min()>0 and b[:,1].max()<1e-10 and b[:,2].max()<1
 info[name]=[b[:,0].min(),b[:,1].max(),b[:,2].max()]
 print(name,info[name],flush=True)
 np.save(name+'.npy',z.astype('f4'))
 json.dump(info,open('audit5.json','w'))

