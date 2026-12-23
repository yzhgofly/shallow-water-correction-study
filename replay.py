"""Verify published decision indices and the fresh Roe score rows."""
import csv
from pathlib import Path
import numpy as np
from importlib.util import spec_from_file_location, module_from_spec
p=Path(__file__).resolve().parent
spec=spec_from_file_location('guard_controller',p/'code/risk/controller.py')
guard=module_from_spec(spec)
spec.loader.exec_module(guard)
for folder,stem in [('guard','raw'),('long','long')]:
    for seed in range(4):
        with np.load(p/f'tables/{folder}/{stem}{seed}.npz',allow_pickle=False) as f:
            for k in range(len(f['guard'])):
                pred=guard.select_scale(f['dev'][k],f['ids'][k])
                np.testing.assert_array_equal(pred,f['guard'][k])
r=p/'tables/roe'
with np.load(r/'losses.npz',allow_pickle=False) as f:
    A=f['roe']
    chosen=np.take_along_axis(A,f['guard'][...,None,None],axis=3).squeeze(3)
    with (r/'effects.csv').open() as h:
        rows=[v for v in csv.DictReader(h) if v['method']=='guard' and v['set']=='fresh']
    assert len(rows)==6
    for v in rows:
        j=[20,30,40].index(int(v['t']))
        m=['field','peak'].index(v['metric'])
        x=chosen[:,j,96:,m].mean()
        b=A[:,j,96:,0,m].mean()
        np.testing.assert_allclose([x,b,100*(1-x/b)],[float(v[a]) for a in ('mean','base','pct')],atol=1.e-9)
        print(v['t'],v['metric'],round(100*(1-x/b),3))
print('Verified decisions and six primary-cohort rows.')
