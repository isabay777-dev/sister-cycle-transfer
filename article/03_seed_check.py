"""Post hoc disjoint stream check. No compiled library required for the rank calculation in this replay."""
from pathlib import Path
import sys
from inputs import NULLS, OUT, REF
sys.path.insert(0,'src')
sys.path.insert(0,'v2/src')
import backend
import numpy as np, pandas as pd
from models import fit,complete,window
from simulate import generate
from metrics import weights
from metrics import ranks as fast
m=[fit(generate(327011,100,'iid')),fit(generate(327013,100,'dependent'))]
gold=[NULLS[a].to_numpy() for a in ['iid','transfer']]
buf=[]
for j in range(2000):
    s=337011+j
    v,q=window(generate(s,24,'iid'),48)
    W=weights(q.tree,199,np.random.default_rng(np.random.SeedSequence([11223344,s,991])))
    for i,model in enumerate(m):
        y=complete(model,v,'Joint',12,np.random.default_rng(s+100105))
        r=fast(y,W).mean(0)
        assert np.isfinite(r).all() and abs(r[0]-gold[i][j])<1e-10
        l,h=np.quantile(r[1:],[.025,.975])
        buf.append((j,i,l,h,l>0 or h<0,h-l))
z=pd.DataFrame(buf,columns=['run','transfer','lo','hi','miss','width'])
print(z.groupby('transfer').agg({'miss':['sum','mean'],'width':'mean'}))
z.to_csv(OUT/'03_rebootstrap.csv',index=False)
pd.testing.assert_frame_equal(z,pd.read_csv(REF/'article/03_rebootstrap.csv'),check_exact=False,atol=1e-10,rtol=0)
print('PASS all 4,000 interval results and all point estimates')
