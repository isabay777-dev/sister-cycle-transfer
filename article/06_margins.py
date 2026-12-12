"""Exploratory paired comparison in the largest unlabeled block.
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
p = J.sum(1)
product = np.outer(p,p)
assert np.allclose(product.sum(0),J.sum(0),atol=1e-14,rtol=0)
d = pd.read_csv(base/'v2/bulk/tt_u2os_hours.csv')
v,q = window(d[(d.series=='TT_UnknownB') & (d.last_frame_h>=88)],48)
seed = 412059
truth = q[['x','y']].to_numpy()
def predict(table):
    return complete(NS(joint=table,shared=None,m=p),v,'Joint',64,np.random.default_rng(seed+100+NAMES.index('Joint')))
a,b = predict(J),predict(product)
W = weights(q.movie,999,np.random.default_rng(seed))
assert q.movie.nunique()==71 and len(q)==3870
def stat(y,idx):
    return np.concatenate([ranks(y[:,idx],w[:,idx]).mean(0) for w in np.array_split(W,20)])
def report(group,key,z,n):
    assert np.isfinite(z).all()
    print(group,key,n,z[0],*np.quantile(z[1:],[.025,.975]),sep='\t')
print('cohort','quantity','pairs','estimate','lo','hi',sep='\t')
valid = (truth<=40).all(1)
for g,idx in [('verified',valid),('new',valid & np.isnan(v.obs).any(1))]:
    x,y,t = stat(a,idx),stat(b,idx),stat(truth[None],idx)
    assert abs(x[0] - (.767901822543 if g=='verified' else .733367704404)) < 1e-10
    for k,h in [('product',y),('joint-product',x-y),('product-target',y-t),('joint-target',x-t)]:
        report(g,k,h,idx.sum())
