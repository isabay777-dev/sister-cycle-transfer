"""Exploratory check from the extracted release root with the derived data directory as argument. Audit the influence of already complete pairs."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0,'src')
from models import NS,complete,window
base=Path(sys.argv[1])
train=pd.read_csv(base/'audit/records.csv')
train=train[(train.series.str.startswith('rep'))&(train.g<=5)&(train.birth<=72+1e-6)&train[['x','y']].le(40).all(axis=1)]
assert len(train)==339
t=train[['x','y']].to_numpy()
bins=np.ceil(t/2-1e-9).astype(int)-1
hist=np.bincount(bins.ravel(),minlength=20)+.1
hist/=hist.sum()
J=np.zeros((20,20))
for x,y in bins:J[x,y]+=1;J[y,x]+=1
fit=NS(m=hist,shared=None,joint=.9*J/J.sum()+.1*np.outer(hist,hist))
def rho(t):
    if t.shape[-2]<30:return np.nan
    r=rankdata(t.reshape(-1,t.shape[-2]*2),axis=1)-t.shape[-2]-.5
    return np.mean(2*np.sum(r[:,::2]*r[:,1::2],axis=1)/np.sum(r*r,axis=1))
assert np.isclose(np.median(t),16.8)
tab=[]
for raw,score in [('v2/bulk/tt_u2os_hours.csv','tt'),('alternative/au565.csv','mammal'),('v2/bulk/lfct_MCF10A_hours.csv','lfct')]:
    d=pd.read_csv(base/raw).rename(columns={'generation':'g'})
    scores=pd.read_csv('reference/windows/'+score+'.csv')
    for s,t in d.groupby('series'):
        sel=scores.query("method=='Joint' and variant=='main' and series==@s")
        if not len(sel): continue
        row=sel.iloc[0]
        v,q=window(t,48)
        y=q[['x','y']].to_numpy()
        pts=complete(fit,v,'Joint',64,np.random.default_rng(int(row.seed)+105))
        ok=(y<=40).all(axis=1)
        seen=np.isfinite(v.obs).all(axis=1)
        new=ok&~seen
        assert abs(rho(pts[:,ok])-row.matched)<1e-8
        assert abs(rho(y[ok])-row.target)<1e-8
        for label,l in [('all',ok),('new',new)]:
            tab.append(dict(s=s,subset=label,n=l.sum(),nfounder=q.tree[l].nunique(),median=np.median(y[l]) if l.sum() else np.nan,target=rho(y[l]),joint=rho(pts[:,l])))

pd.DataFrame(tab).to_csv(sys.stdout,index=False,sep='\t')
