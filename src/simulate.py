import numpy as np, pandas as pd, math, time, sys
from models import fit,window
from metrics import evaluate,NAMES

def generate(seed,n,scenario):
    rng=np.random.default_rng(seed)
    root=np.arange(n); birth=rng.uniform(0,16,n)
    founder=rng.normal(size=n)
    mother=np.full(n,np.nan)
    ids=np.ones(n,int)
    df=[]
    for g in range(2,6):
        z=rng.normal(size=(len(root),2))
        if scenario=='dependent':
            z=z*np.sqrt(.35)+rng.normal(size=(len(root),1))*np.sqrt(.65)
        if scenario=='founder':
            z=z*np.sqrt(.65)+founder[root,None]*np.sqrt(.35)
        y=6+28/(1+np.exp(-.9*z))
        loss=np.full_like(y,np.nan)
        if scenario=='informative':
            lost=(rng.random(y.shape)<.65)&(y>21)&(rng.random((len(y),1))<.6)
            loss[lost]=y[lost]*rng.uniform(.25,.9,lost.sum())
            y[lost]=np.nan
        df.append(pd.DataFrame(dict(tree=root,id=ids,parent=ids//2,g=g,birth=birth,mom=mother,
                  x=y[:,0],y=y[:,1],xdeath=np.nan,ydeath=np.nan,xloss=loss[:,0],yloss=loss[:,1])))
        keep=np.isfinite(y.ravel())
        birth=(birth[:,None]+y).ravel()[keep]
        mother=y.ravel()[keep]
        ids=(ids[:,None]*2+np.arange(2)).ravel()[keep]
        root=np.repeat(root,2)[keep]
    return pd.concat(df,ignore_index=True)
SCENARIOS=['iid','transfer','dependent','founder','informative']
def run(N=200):
    out=[]; start=time.perf_counter()
    trained={}
    for i,label in enumerate(SCENARIOS):
        train='dependent' if label=='transfer' else label
        if train not in trained:trained[train]=fit(generate(327011+SCENARIOS.index(train),100,train))
        test='iid' if label=='transfer' else label
        pop=0 if test=='iid' else (6/math.pi*math.asin(.65/2) if test=='dependent' else np.nan)
        for j in range(N):
            seed=327011+10000*(1+SCENARIOS.index(test))+j
            d=generate(seed,24,test)
            for r in evaluate(trained[train],d,48,seed+100000,M=12,B=199,fast=True):
                out.append(dict(scenario=label,run=j,seed=seed,pop=pop,**r))
        print(label,len(out),round(time.perf_counter()-start,2),'seconds',flush=True)
    o=pd.DataFrame(out)
    o['width']=o.hi-o.lo
    o['covered']=((o.lo<=o['pop'])&(o.hi>=o['pop'])).astype(float).where(o['pop'].notna()&o.width.notna())
    o['later_covered']=((o.lo<=o.target)&(o.hi>=o.target)).astype(float).where(o.width.notna())
    o['failed']=o.estimate.isna()
    o['excess_vs_observed']=o.estimate-o.groupby(['scenario','run']).estimate.transform('first')
    name='results/simulation' if N==200 else 'audit/pilot'
    o.to_csv(name+'_movies.csv',index=False)
    s=o.groupby(['scenario','method'],sort=False).agg(n=('run','size'),failed=('failed','sum'),mean=('estimate','mean'),sd=('estimate','std'),target=('target','mean'),bias=('bias','mean'),mae=('abs_error','mean'),excess=('excess_vs_observed','mean'),coverage=('covered','mean'),width=('width','mean'),later_inside=('later_covered','mean'),seconds=('seconds','sum'))
    s['mcse_bias']=o.groupby(['scenario','method']).bias.std()/np.sqrt(s.n-s.failed)
    s.to_csv(name+'.csv')
    print(s.round(3).to_string())
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 200)
