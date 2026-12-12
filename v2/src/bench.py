import backend
import time,sys,resource
from pathlib import Path
from extended import *
from score import fast
from simulate import generate,SCENARIOS
def interval(x):
    a=x[np.isfinite(x)]
    return np.quantile(a,[.025,.975]) if len(a) else (np.nan,np.nan)
def evaluate(m,d,H,seed,M,B,cap=5,group='tree',extra=False):
    v,q=window(d,H,cap)
    truth=q[['x','y']].to_numpy(float)
    valid=(truth<=40).all(1)
    n=sum(valid)
    if not len(q):return []
    trees=q.tree[valid].nunique()
    W=weights(q[group],B,np.random.default_rng(seed))
    target=fast(truth[None,valid],W[:,valid])[0]
    seen=np.isfinite(v.obs)
    hidden=valid[:,None]&~seen
    raw_weight=ipw(v)
    out=[]
    start=time.perf_counter()
    for tag,yh in predict(m,v,H,M,seed):
        ok=np.isfinite(yh[0]).all(1)
        w=W if tag!='IPCW' else W*raw_weight
        sy=fast(yh[:,ok],w[:,ok])
        estimate=sy.mean(0)
        if tag=='IPCW':estimate[W[:,ok].sum(1)<5]=np.nan
        if tag=='Observed':base=estimate.copy()
        bias=estimate-target
        delta=abs(bias)-abs(base-target)
        r=dict(method=tag,verified=int(n),roots=trees,candidates=len(q),visible=int(seen.all(1).sum()),used=int(ok.sum()),
               used_roots=q.tree[ok].nunique() if extra else np.nan,
               supported=bool(n>=30 and trees>=10 and np.isfinite(estimate[0])),target=target[0],estimate=estimate[0],
               bias=bias[0],error=abs(bias[0]),vs_observed=delta[0],draws=len(yh),resamples=B)
        if B:
            r['lo'],r['hi']=interval(estimate[1:])
            r['n_boot']=np.isfinite(estimate[1:]).sum()
        if extra:
            usable=valid&ok
            r['matched']=fast(yh[:,usable],w[:1,usable]).mean()
            r['matched_error']=abs(r['matched']-target[0])
            r['delta_lo'],r['delta_hi']=interval(delta[1:])
            r['bias_lo'],r['bias_hi']=interval(bias[1:])
            r['target_lo'],r['target_hi']=interval(target[1:])
            r['paired_boot']=np.isfinite(delta[1:]).sum()
            r['half_gap']=abs(sy[:M//2,0].mean()-sy[M//2:,0].mean()) if len(yh)>1 else 0
            if len(yh)>1 and hidden.any():
                pred=yh[:,hidden];real=truth[hidden]
                l,h=np.quantile(pred,[.05,.95],axis=0)
                r['coverage90']=np.mean((l<=real)&(real<=h))
                r['cell_mae_scaled']=np.mean(abs(pred.mean(0)-real))
        r['seconds']=time.perf_counter()-start
        start=time.perf_counter()
        out.append(r)
    return out

def simulate(scenario,N):
    train_name='dependent' if scenario=='transfer' else scenario
    test='iid' if scenario=='transfer' else scenario
    m=train(train_name,generate(327011+SCENARIOS.index(train_name),100,train_name))
    t=time.perf_counter()
    rows=[]
    for j in range(N):
        s=327011+10000*(1+SCENARIOS.index(test))+j
        d=generate(s,24,test)
        for r in evaluate(m,d,48,s+100000,12,199 if j<200 else 0):
            rows.append(dict(scenario=scenario,run=j,seed=s,**r))
        if j in [9,199,999,1999]: print(scenario,j+1,'elapsed_s',round(time.perf_counter()-t,2),flush=True)
    output=Path(('results/' if N==2000 else 'audit/')+'sim_'+scenario+'.csv')
    pd.DataFrame(rows).to_csv(output,index=False,float_format='%.12g')
    print('DONE',scenario,len(rows),'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
if __name__=='__main__':
    for scenario in sys.argv[2:]:simulate(scenario,int(sys.argv[1]))

