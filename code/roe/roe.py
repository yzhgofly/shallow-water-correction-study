"""Third reference. No risk labels, model parameters or actions enter this solver."""
import os,json,time
from pathlib import Path
assert os.environ.get('COLAB_RELEASE_TAG')
import numpy as np
import numba as nb
from numba import njit,prange
nb.set_num_threads(min(3,nb.get_num_threads()))
work=Path('/content/roe')
assert (work/'manifest.json').is_file()
os.chdir(work)
@njit(inline='always')
def slope(a,b):
 if a*b<=0.:return 0.
 if a>0.:return min(2*a,2*b,.5*(a+b))
 return max(2*a,2*b,.5*(a+b))
@njit(inline='always')
def reg(x,e):
 a=abs(x)
 return a if a>=e else .5*(e+a*a/e)
@njit(inline='always')
def face(h,u,v,H,U,V):
 # Primitive arguments: depth, normal speed, tangential speed
 l=np.sqrt(h);r=np.sqrt(H)
 s=1./(l+r);un=(l*u+r*U)*s;ut=(l*v+r*V)*s
 c=np.sqrt(.5*(h+H)); dh=H-h
 jump=l*r*(U-u)/c
 left=.5*(dh-jump)*reg(un-c,.1*c)
 right=.5*(dh+jump)*reg(un+c,.1*c)
 shear=l*r*(V-v)*abs(un)
 mass=.5*(h*u+H*U-left-right)
 mom=.5*(h*u*u+H*U*U+.5*(h*h+H*H)-(un-c)*left-(un+c)*right)
 tan=.5*(h*u*v+H*U*V-ut*(left+right)-shear)
 return mass,mom,tan
@njit
def inc(Q,W,D,S):
 n=len(Q)
 mn=1.e30;mx=0.
 for i in range(n):
  for j in range(n):
   h=Q[i,j,0];u=Q[i,j,1]/h;v=Q[i,j,2]/h
   mn=min(mn,h);mx=max(mx,.14*(abs(u)+abs(v)+2*np.sqrt(h)))
   W[i,j,0]=h;W[i,j,1]=u;W[i,j,2]=v
   for l in range(3):D[i,j,l]=0.
 for k in range(2):
  for i in range(n):
   for j in range(n):
    a=i+k if i+k<n else 0;b=j+1-k if j+1-k<n else 0
    for l in range(3):
     S[i,j,l]=.5*slope(W[i,j,l]-W[i-k,j-1+k,l],W[a,b,l]-W[i,j,l])
  for i in range(n):
   for j in range(n):
    a=i+k if i+k<n else 0;b=j+1-k if j+1-k<n else 0
    h=W[i,j,0]+S[i,j,0];H=W[a,b,0]-S[a,b,0]
    f,g,z=face(h,W[i,j,1+k]+S[i,j,1+k],W[i,j,2-k]+S[i,j,2-k],H,W[a,b,1+k]-S[a,b,1+k],W[a,b,2-k]-S[a,b,2-k])
    D[i,j,0]-=.14*f;D[a,b,0]+=.14*f
    D[i,j,1+k]-=.14*g;D[a,b,1+k]+=.14*g
    D[i,j,2-k]-=.14*z;D[a,b,2-k]+=.14*z
 return mn,mx
@njit(parallel=True)
def integrate(A,r,u,v):
 n=48*r
 out=np.zeros((len(A),3,48,48))
 audit=np.zeros((len(A),5))
 for p in prange(len(A)):
  Q=np.zeros((n,n,3));W=Q.copy();S=Q.copy();D=Q.copy();Y=Q.copy()
  for i in range(n):
   for j in range(n):
    h=A[p,i//r,j//r];Q[i,j,0]=h;Q[i,j,1]=h*u;Q[i,j,2]=h*v
  h0=Q[:,:,0].sum()
  audit[p,0]=A[p].min()
  for t in range(160*r):
   for stage in range(3):
    a,b=inc(Q if stage==0 else Y,W,D,S)
    audit[p,0]=min(audit[p,0],a);audit[p,1]=max(audit[p,1],b)
    for i in range(n):
     for j in range(n):
      for l in range(3):
       if stage==0:Y[i,j,l]=Q[i,j,l]+D[i,j,l]
       elif stage==1:Y[i,j,l]=.75*Q[i,j,l]+.25*(Y[i,j,l]+D[i,j,l])
       else:Q[i,j,l]=(Q[i,j,l]+2*(Y[i,j,l]+D[i,j,l]))/3.
   audit[p,2]=max(audit[p,2],abs(Q[:,:,0].sum()/h0-1))
   audit[p,3]=max(audit[p,3],abs(Q[:,:,1].sum()/h0-u))
   audit[p,4]=max(audit[p,4],abs(Q[:,:,2].sum()/h0-v))
   if (t+1)%(40*r)==0 and t+1>=80*r:
    m=(t+1)//(40*r)-2
    for i in range(n):
     for j in range(n):out[p,m,i//r,j//r]+=Q[i,j,0]/(r*r)
 return out,audit
H=np.load('initial.npy')
def check(a,z):
 assert np.isfinite(z).all() and z.min()>0 and a[:,0].min()>0 and a[:,1].max()<1 and a[:,2:].max()<1e-10
 return [float(a[:,0].min()),*a[:,1:].max(0).tolist()]
x=(np.arange(48)+.5)/48
wave=np.cos(2*np.pi*x)[None,:]*np.ones((48,1))
z,a=integrate(np.stack([np.ones((48,48)),H[2],H[2].T,1+1.e-6*wave]),2,0.,0.)
zz,aa=integrate(np.ones((1,48,48)),2,.3,-.17)
exact=np.cos(2*np.pi*np.array([20,30,40])*.56/48)[:,None,None]*wave
test=dict(still=float(abs(z[0]-1).max()),uniform=float(abs(zz-1).max()),sym=float(abs(z[1]-z[2].transpose(0,2,1)).max()),wave_rms=float(np.mean(((z[3]-1)/1.e-6-exact)**2)**.5))
print(test,flush=True)
assert max(test['still'],test['uniform'],test['sym'])<1e-10 and test['wave_rms']<.04
for key,r,arr in [('roe96',2,H),('roe144',3,H[96:].reshape(6,16,48,48)[:,:2].reshape(-1,48,48))]:
 chunks=[];tests=[]
 for b in range(0,len(arr),24):
  q,a=integrate(arr[b:b+24],r,0.,0.)
  check(a,q);chunks.append(q);tests.append(a)
  print(key,b+len(q),flush=True)
 q=np.concatenate(chunks);a=np.concatenate(tests)
 test[key]=check(a,q)
 np.save(key+'.npy',q);np.save(key+'audit.npy',a)
 json.dump(test,open('verification.json','w'))
print(test,flush=True)

