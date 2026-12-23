from pathlib import Path
import numpy as np,csv,os,zipfile
assert os.environ.get('COLAB_RELEASE_TAG')
out=Path('/content/scores5');os.chdir(out)
data=[dict(np.load(f'long{s}.npz')) for s in range(4)]
def stack(k):return np.stack([v[k] for v in data])
rng=np.random.default_rng(360217)
idx=rng.integers(16,size=(4000,96))+16*(np.arange(96)//16)
rows=[]
for j,t in enumerate([20,30,40]):
 A=stack('actual')[:,j]
 norm=A[:,:,0].mean((0,1))
 def select(n):
  if n in ['off','quarter','half','prior']:return A[:,:,[0,1,2,4][['off','quarter','half','prior'].index(n)]]
  return np.take_along_axis(A,stack(n)[:,j,:,None,None],axis=2).squeeze(2)
 for target in ['guard','minimax','margin','global2','half','quarter','frozen']:
  x=select(target)
  for base in ['off','quarter','half','prior','frozen','global2','guard']:
   if base==target:continue
   y=select(base)
   a=(x-y).mean(0)
   damage=lambda u:np.maximum((u-A[:,:,0])/norm,0).mean((0,2))
   cost=(damage(x)-damage(y))[:,None]
   d=np.column_stack([a,(a/norm).mean(1),cost])
   lo,hi=np.quantile(d[idx].mean(1),[.025,.975],axis=0)
   for k,key in enumerate(['Hfield','Hpeak','Lfield','Lpeak','normalized','damage']):
    rows.append(dict(step=t,method=target,base=base,metric=key,change=d[:,k].mean(),lo=lo[k],hi=hi[k],better=int((d[:,k]<0).sum()),worse=int((d[:,k]>0).sum())))
with open('contrast.csv','w') as h:
 w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
with zipfile.ZipFile('/content/contrast.zip','w',zipfile.ZIP_DEFLATED) as z:z.write('contrast.csv')
print('OK',len(rows))
