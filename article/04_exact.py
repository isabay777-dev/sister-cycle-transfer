"""Exploratory paired comparison in the nine supported recording groups.
Run from the software root, passing the verified derived data directory.
The product of the joint table's actual margins removes its bin association.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
sys.path.insert(0, str(Path('src').resolve()))
from models import complete, window, NAMES, NS, binof
from metrics import ranks, weights
base = Path(sys.argv[1])
tr = pd.read_csv(base/'audit/records.csv')
tr = tr[tr.series.str.startswith('rep') & (tr.g <= 5) & (tr.birth <= 72 + 1e-6) & (tr[['x','y']] <= 40).all(axis=1)]
assert len(tr) == 339
bins = binof(tr[['x','y']].to_numpy())
m = np.bincount(bins.ravel(), minlength=20) + .1
m /= m.sum()
counts = np.bincount(bins[:,0]*20+bins[:,1], minlength=400).reshape(20,20)
J = .9*(counts+counts.T)/(2*len(tr)) + .1*np.outer(m,m)
from types import SimpleNamespace
from models import fractional
def fast(y,w):
    return np.concatenate([ranks(y,u) for u in np.array_split(w,max(1,len(w)//50))],axis=1)
m=J.sum(1)
assert np.allclose(m,J.sum(0)) and np.isclose(m.sum(),1)
out=[]
for panel in ['mammal','tt','lfct']:
    src=pd.read_csv('reference/windows/'+panel+'.csv')
    if panel=='mammal':
        d=pd.read_csv(base/'alternative/au565.csv').rename(columns={'generation':'g'})
        src=src[src.panel=='AU565']
        group='tree'
    else:
        d=pd.concat([pd.read_csv(f) for f in sorted((base/'v2/bulk').glob(panel+'_*_hours.csv'))])
        d=d[d.last_frame_h>=88]
        group='movie'
    for r in src[(src.variant=='main')&(src.method=='Joint')].itertuples():
        v,q=window(d[d.series==r.series],48)
        truth=q[['x','y']].to_numpy(float)
        valid=(truth<=40).all(1)
        hidden=valid[:,None]&~np.isfinite(v.obs)
        W=weights(q[group],999,np.random.default_rng(r.seed))
        T=fast(truth[None,valid],W[:,valid])[0]
        res=dict(series=r.series,unit=group,groups=q[group].nunique(),candidates=len(q),verified=valid.sum(),
                 visible=np.isfinite(v.obs).all(1).sum(),hidden_cells=hidden.sum(),T=T[0])
        V={}
        for label,tab in [('joint',J),('product',np.outer(m,m))]:
            model=SimpleNamespace(m=m,joint=tab,shared=None)
            L=fractional(v.age)
            L[np.isfinite(v.obs).all(1)]=1
            np.testing.assert_allclose(L@tab.T,np.einsum('ij,kj->ik',L,tab),rtol=1e-12,atol=0)
            y=complete(model,v,'Joint',64,np.random.default_rng(r.seed+105))
            P=fast(y,W[:1]).mean()
            V[label]=fast(y[:,valid],W[:,valid]).mean(axis=0)
            res['P_'+label]=P
            res['V_'+label]=V[label][0]
            if hidden.any():
                l,h=np.quantile(y[:,hidden],[.05,.95],axis=0)
                res['coverage90_'+label]=((truth[hidden]>=l)&(truth[hidden]<=h)).mean()
                res['mae_h_'+label]=abs(truth[hidden]-y[:,hidden].mean(0)).mean()
        assert abs(r.target-T[0])<1e-9 and abs(r.estimate-res['P_joint'])<1e-9 and abs(r.matched-res['V_joint'])<1e-9
        for key,values in [('V_diff',V['joint']-V['product']),('abs_err_diff',abs(V['joint']-T)-abs(V['product']-T))]:
            res[key]=values[0]
            res[key+'_lo'],res[key+'_hi']=np.nanquantile(values[1:],[.025,.975])
            res[key+'_B']=np.isfinite(values[1:]).sum()
        out.append(res)
assert len(out)==9
pd.DataFrame(out).to_csv(sys.stdout,sep='\t',index=False,float_format='%.9g')
