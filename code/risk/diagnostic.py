import os,zipfile,csv,json
from pathlib import Path
import numpy as np
assert os.environ.get('COLAB_RELEASE_TAG')
out=Path('/content/scores');os.chdir(out)
files=[dict(np.load(f'raw{s}.npz')) for s in range(4)]
def read(k):return np.stack([v[k] for v in files])
def save(n,rows):
 with open(n+'.csv','w') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
r=np.random.default_rng(91234);u=[];b=[];srows=[]
for j,t in enumerate([2,5,10,20,30]):
 A=read('actual')[:,j]
 base=A[:,:,0].mean((0,1))
 D=(A-A[:,:,:1])/base
 pos=D[:,:,1:]
 for tag,ds in [('field',pos[:,:,:,[0,2]]),('joint',pos)]:
  ok=(ds.max(3)<0)
  b.append(dict(step=t,target=tag,available=ok.any(-1).mean(),full=ok[:,:,-1].mean(),partial_only=(ok.any(-1)&~ok[:,:,-1]).mean(),conflict=(((ds[:,:,:,0]<0)&(ds[:,:,:,2 if tag=='joint' else 1]>0))|((ds[:,:,:,0]>0)&(ds[:,:,:,2 if tag=='joint' else 1]<0))).all(-1).mean()))
 for m in ['guard','margin','near8','near32','binary']:
  ids=read(m)[:,j]
  y=np.take_along_axis(D,ids[:,:,None,None],axis=2).squeeze(2)
  true=y.mean((0,1))
  for scope in ['pooled','shape']:
   groups=1 if scope=='pooled' else 6
   length=120//groups
   z=D.reshape(4,groups,length,5,4)
   freq=(ids.reshape(4,groups,length,1)==np.arange(5)).mean(2)
   expected=(z.mean(2)*freq[:,:,:,None]).sum(2).mean((0,1))
   # Identical shuffling of the seed-vector of decisions keeps each trajectory clustered.
   null=[]
   for itr in range(20):
    perm=r.random((100,groups,length)).argsort(2)+np.arange(groups)[None,:,None]*length
    chosen=ids[:,perm.reshape(100,120)]
    null.append(D[np.arange(4)[:,None,None],np.arange(120)[None,None,:],chosen].mean((0,2,3)))
   null=np.concatenate(null)
   u.append(dict(method=m,step=t,scope=scope,observed=-100*true.mean(),random_expected=-100*expected.mean(),advantage=100*(expected-true).mean(),lower_tail=(1+np.sum(null<=true.mean()+1.e-12))/(1+len(null)),**dict(zip(['Hfield','Hpeak','Lfield','Lpeak'],100*(expected-true)))))
 for q in range(5):
  srows.append(dict(step=t,scale=q/4,**dict(zip(['Hfield','Hpeak','Lfield','Lpeak'],-100*D[:,:,q].mean((0,1))))))
save('assignment',u);save('availability',b);save('constant',srows)
for q in u:
 if q['method']=='guard' and q['step']>=20:print(q)
with zipfile.ZipFile('/content/final4.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in out.glob('*'):
  if p.is_file():z.write(p,p.name)
 z.write('/content/audit4.json','audit4.json')
print('DONE')

