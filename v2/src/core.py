"""Portable two-fit benchmark using only NumPy, pandas and local Python code."""
import backend
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path('../src').resolve()))
from simulate import generate, SCENARIOS
from models import fit,window,complete,NAMES
from metrics import ranks,weights

def compare(n):
    assert n in (12,2000)
    base=327011
    models={arm:fit(generate(base+SCENARIOS.index(arm),100,arm))
            for arm in ('iid','dependent')}
    rows=[]
    for j in range(n):
        seed=base+10000+j
        d=generate(seed,24,'iid')
        v,q=window(d,48)
        W=weights(q.tree,199,np.random.default_rng(seed+100000))
        def estimate(arm,method,boot=False):
            rng=np.random.default_rng(seed+100100+NAMES.index(method))
            yh=complete(models[arm],v,method,12,rng)
            # Validity checks apply to every completion, including partially observed pairs.
            if method!='Observed':
                assert np.isfinite(yh).all()
                assert ((yh>v.age[None,:,None])|np.isfinite(v.obs)).all()
                mask=np.isfinite(v.obs)
                np.testing.assert_equal(yh[:,mask],np.broadcast_to(v.obs[mask],yh[:,mask].shape))
            return ranks(yh,W if boot else W[:1]).mean(0)
        a=estimate('iid','Joint')
        b=estimate('dependent','Joint',True)
        l,h=np.quantile(b[1:],[.025,.975])
        rows.append(dict(run=j,iid=a[0],transfer=b[0],change=b[0]-a[0],lo=l,hi=h,
                         excludes_zero=(l>0 or h<0),
                         observed=estimate('iid','Observed')[0],
                         independent=estimate('dependent','Independent')[0]))
        if j%500==499:print('completed',j+1,flush=True)
    z=pd.DataFrame(rows)
    z.to_csv('results/paired_movies.csv',index=False)
    print(z[['iid','transfer','change','observed','independent']].mean().to_string())
    print('Monte Carlo SE of paired change',z.change.sem())
    print('Joint intervals excluding zero after transfer',int(z.excludes_zero.sum()),'of',n)
    if n==2000:
        got=[z.iid.mean(),z.transfer.mean(),z.change.mean(),z.change.sem(),z.observed.mean(),z.independent.mean()]
        expected=[-.00416423026,.2986108255,.3027750558,.0004756834763,.08091864614,-.005340685513]
        np.testing.assert_allclose(got,expected,rtol=0,atol=1e-8)
        assert z.excludes_zero.sum()==1986
    else:
        np.testing.assert_allclose(z.loc[0,['transfer','lo','hi']].to_numpy(float),
                                   [.393494573829,.269578849178,.503430197023],atol=1e-8,rtol=0)
        print('The twelve-movie run is a diagnostic. Use main for the reported contrast.')
if __name__=='__main__':compare(int(sys.argv[1]))
