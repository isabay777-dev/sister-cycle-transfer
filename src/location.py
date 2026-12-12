"""Post-test simulation only. Does a longer cycle distribution break independent draws?"""
from metrics import *
def movie(seed,n,offset):
    rng=np.random.default_rng(seed)
    root=np.arange(n);birth=rng.uniform(0,16,n)
    mother=np.full(n,np.nan); ids=np.ones(n,int)
    dfs=[]
    for g in range(2,6):
        z=rng.normal(size=(len(root),2))
        y=6+28/(1+np.exp(-(.9*z+offset)))
        dfs.append(pd.DataFrame(dict(tree=root,id=ids,parent=ids//2,g=g,birth=birth,mom=mother,
            x=y[:,0],y=y[:,1],xdeath=np.nan,ydeath=np.nan,xloss=np.nan,yloss=np.nan)))
        birth=(birth[:,None]+y).ravel()
        mother=y.ravel()
        ids=(ids[:,None]*2+np.arange(2)).ravel()
        root=np.repeat(root,2)
    return pd.concat(dfs,ignore_index=True)
def run():
    rows=[]
    for i in range(20):
        s=327011+500000+1000*i
        standard=fit(movie(s,100,0))
        for shift in range(4):
            matched=fit(movie(s,100,shift))
            for j in range(10):
                d=movie(s+j+1,24,shift)
                v,q=window(d,48)
                def coef(model,name):
                    y=complete(model,v,name,24,np.random.default_rng(s+101+j))
                    return ranks(y,np.ones((1,len(q)))).mean()
                true=ranks(q[['x','y']].to_numpy(float)[None],np.ones((1,len(q))))[0,0]
                rows.append(dict(shift=shift,median=6+28/(1+np.exp(-shift)),fit=i,movie=j,verified=len(q),
                    target=true,hidden=np.isnan(v.obs).mean(),raw=coef(standard,'Observed'),
                    standard=coef(standard,'Independent'),matched=coef(matched,'Independent')))
    x=pd.DataFrame(rows)
    x['delta']=x.standard-x.matched
    assert (x.delta[x['shift']==0]==0).all()
    x.to_csv('results/location_runs.csv',index=False)
    s=x.groupby('shift').agg(median=('median','mean'),n=('target','size'),min_verified=('verified','min'),mean_target=('target','mean'),
        hidden=('hidden','mean'),n_raw=('raw','count'),observed=('raw','mean'),standard=('standard','mean'),matched=('matched','mean'),delta=('delta','mean'))
    s['mcse']=x.groupby(['shift','fit']).delta.mean().groupby('shift').std()/np.sqrt(20)
    s.to_csv('results/location.csv')
    print(s.round(4))
if __name__=='__main__':run()
