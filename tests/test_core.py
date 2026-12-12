"""Independent arithmetic, leakage and invariance checks. No raw files required."""
import sys
import unittest
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from simulate import generate
from models import fit,complete,window
from metrics import weights,ranks

class TestCore(unittest.TestCase):
    def test_midrank_resampling(self):
        rng=np.random.default_rng(13)
        y=rng.integers(2,9,size=(42,2))
        w=weights(np.arange(42)//3,12,rng)
        estimates=ranks(y[None],w)[0]
        for i,c in enumerate(w):
            a=np.repeat(y,c,axis=0)
            b=pd.Series(a.ravel()).rank(method='average').to_numpy().reshape(-1,2)
            r=np.vstack([b,b[:,::-1]])
            self.assertAlmostEqual(estimates[i],np.corrcoef(r.T)[0,1],places=12)
    def test_no_lookahead(self):
        t=generate(337011,24,'iid')
        d=t[t.birth<=48].copy()
        for col in ['x','y','xdeath','ydeath','xloss','yloss']:
            d.loc[d.birth+d[col]>48,col]=np.nan
        d=d.sample(frac=1,random_state=1)
        a,_=window(t,48)
        b,_=window(d,48)
        for key,value in vars(a).items():np.testing.assert_equal(value,getattr(b,key))
        c,_=window(d.rename(columns={'x':'y','y':'x'}),48)
        m=fit(generate(327013,100,'dependent'))
        def draw(v):return complete(m,v,'Joint',12,np.random.default_rng(437116))
        z=draw(a)
        np.testing.assert_equal(z,draw(b))
        np.testing.assert_equal(np.sort(z,axis=2),np.sort(draw(c),axis=2))
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue(((z>a.age[None,:,None])|np.isfinite(a.obs)).all())
        self.assertTrue((z<=40).all())
        np.testing.assert_allclose(m.joint,m.joint.T)
    def test_language_shapes(self):
        for batch,name in product(['main','probe'],['LFM','Qwen','DeepSeek','Ministral','Gemma']):
            p=np.loadtxt(root/'reference'/'adapter'/(batch+'_'+name+'.tsv'))
            self.assertEqual(p.shape,(64,8))
            self.assertTrue(np.isfinite(p).all())
            self.assertTrue((p>=0).all())
            np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-13,rtol=0)
    def test_reference_populations(self):
        p=pd.read_csv(root/'reference'/'paired_transfer.tsv',sep='\t')
        self.assertEqual(p.method.nunique(),19)
        self.assertTrue((p.valid==2000).all())
        q=pd.read_csv(root/'reference'/'coverage.tsv',sep='\t')
        x=q.query("method=='Joint' and scenario=='transfer'").set_index('analysis')
        self.assertEqual(tuple(x.loc['primary',['excluded','valid']]),(198,200))
        self.assertEqual(tuple(x.loc['precision',['excluded','valid']]),(1986,2000))
        self.assertAlmostEqual(p[p.method=='Joint'].paired_change.iloc[0],.3027750558)
if __name__=='__main__':unittest.main()
