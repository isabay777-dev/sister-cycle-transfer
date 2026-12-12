"""Resolve display inputs from fixed aggregates or the output of reproduce.py all."""
from pathlib import Path
import os
import pandas as pd
REF=Path(__file__).resolve().parents[1]/'reference'
OUT=Path(os.environ['SCT_OUT'])
V=Path(os.environ['SCT_ALL'])/'v2' if os.environ.get('SCT_ALL') else None
E=Path(os.environ['SCT_EMPIRICAL'])/'v2' if os.environ.get('SCT_EMPIRICAL') else None
R=V/'results' if V else REF
WINDOWS=E/'results' if E else (R if V else REF/'windows')
LIMIT=V/'limit.tsv' if V else REF.parent/'supplement/limit.tsv'
NULLS=pd.read_csv(REF/'article/joint_simulations.csv',index_col='seed')
BATCHES=pd.read_csv(REF/'article/refit_means.csv',index_col='batch')
if V:
    def sim(tag):
        t=pd.read_csv(R/f'sim_{tag}.csv').query('method=="Joint"')
        return t.set_index('seed').estimate.rename(tag)
    a=pd.concat([sim('iid'),sim('transfer')],axis=1)
    b=pd.read_csv(V/'refit_movies.csv').groupby('batch')[list(BATCHES)].mean()
    pd.testing.assert_frame_equal(a,NULLS,check_exact=False,rtol=0,atol=1e-10)
    pd.testing.assert_frame_equal(b,BATCHES,check_exact=False,rtol=0,atol=1e-10)
    NULLS,BATCHES=a,b
assert len(NULLS)==2000 and len(BATCHES)==100
assert NULLS.index.tolist()==list(range(337011,339011))
assert not NULLS.isna().any().any() and not BATCHES.isna().any().any()
