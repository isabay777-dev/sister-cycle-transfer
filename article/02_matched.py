"""Post hoc paired series check. Run at project or extracted software root.
python3 -B path/to/02_matched.py DERIVED > output.tsv
The derived directory contains audit/records.csv and v2/bulk/tt_u2os_hours.csv.
The working directory contains src/models.py. No model is tuned or selected.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
sys.path.insert(0,str(Path('src').resolve()))
from models import complete,window,NAMES,NS,binof
from metrics import ranks,weights
base=Path(sys.argv[1])
tr=pd.read_csv(base/'audit/records.csv')
tr=tr[tr.series.str.startswith('rep') & (tr.g<=5) & (tr.birth<=72+1e-6) & (tr[['x','y']]<=40).all(axis=1)]
assert len(tr)==339
b=binof(tr[['x','y']].to_numpy())
m=np.bincount(b.ravel(),minlength=20)+.1
m/=m.sum()
J=np.bincount(b[:,0]*20+b[:,1],minlength=400).reshape(20,20)
model=NS(joint=.9*(J+J.T)/(2*len(tr))+.1*np.outer(m,m),shared=None,m=m)
tt=pd.read_csv(base/'v2/bulk/tt_u2os_hours.csv')
v,q=window(tt[(tt.series=='TT_UnknownB') & (tt.last_frame_h>=88)],48)
seed=412059
truth=q[['x','y']].to_numpy()
pred=complete(model,v,'Joint',64,np.random.default_rng(seed+100+NAMES.index('Joint')))
W=weights(q.movie,999,np.random.default_rng(seed))
assert q.movie.nunique()==71 and len(q)==3870
def calc(dataset,idx):
    return np.concatenate([ranks(dataset[:,idx],w[:,idx]).mean(0) for w in np.array_split(W,20)])
def report(key,z,n):
    print(key,n,np.isfinite(z[1:]).sum(),z[0],*np.nanquantile(z[1:],[.025,.975]),sep='\t',flush=True)
print('measure','pairs','resamples','estimate','lo','hi',sep='\t')
idx=(truth<=40).all(1)
V=calc(pred,idx)
T=calc(truth[None],idx)
assert np.isclose(V[0],.767901822543,atol=1e-10,rtol=0) and np.isclose(T[0],.585335353789,atol=1e-10,rtol=0)
report('V',V,idx.sum())
report('T',T,idx.sum())
report('V-T',V-T,idx.sum())
# Keys 1 and 2 refer to the number of missing durations. Key 3 combines both groups, reranked together.
for k in [1,2,3]:
    ix=idx & ((np.isnan(v.obs).sum(1)==k) if k<3 else np.isnan(v.obs).any(1))
    actual=calc(truth[None],ix)
    guessed=calc(pred,ix)
    report(('hidden'+str(k) if k<3 else 'any_hidden')+'_later',actual,ix.sum())
    report(('hidden'+str(k) if k<3 else 'any_hidden')+'_predicted',guessed,ix.sum())
    report(('hidden'+str(k) if k<3 else 'any_hidden')+'_difference',guessed-actual,ix.sum())
P=calc(pred,np.ones(len(q),bool))
report('P',P,len(q))
report('P-T',P-T,len(q))
report('P-V',P-V,len(q))
assert np.max(np.abs(np.quantile((P-T)[1:],[.025,.975])-[.207114013882,.27907522548]))<1e-10
