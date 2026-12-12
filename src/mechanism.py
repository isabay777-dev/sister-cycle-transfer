from simulate import generate
from metrics import *
def rowstat(m,v,name,seed):
    yy=complete(m,v,name,24,np.random.default_rng(seed))
    return float(ranks(yy,np.ones((1,len(v.g)))).mean())
def run():
    rows=[]
    for i in range(20):
        s=327011+400000+i*1000
        d=generate(s,100,'dependent')
        d=d[d.birth<=72].copy()
        paired=fit(d)
        d[['x','y']]=np.random.default_rng(s+1).permutation(d[['x','y']].values.ravel()).reshape(-1,2)
        shuffled=fit(d)
        np.testing.assert_array_equal(paired.m,shuffled.m)
        for j in range(10):
            test=generate(s+10+j,24,'iid')
            for H in (32,48,64,80):
                v,q=window(test,H)
                for k,name in enumerate(['Independent','Joint','Shared']):
                    seed=s+100+10*j+k
                    a=rowstat(paired,v,name,seed);b=rowstat(shuffled,v,name,seed)
                    if k==0:assert a==b
                    rows.append(dict(fit=i,movie=j,H=H,method=name,paired=a,shuffled=b,diff=a-b,hidden=np.isnan(v.obs).mean(),
                        both_hidden=np.isnan(v.obs).all(axis=1).mean(),fully_visible=np.isfinite(v.obs).all(axis=1).mean()))
    a=pd.DataFrame(rows)
    a.to_csv('results/mechanism_runs.csv',index=False)
    b=a.groupby(['H','method','fit']).mean(numeric_only=True).reset_index()
    summary=b.groupby(['H','method']).agg(paired=('paired','mean'),shuffled=('shuffled','mean'),diff=('diff','mean'),
        sd_fit=('diff','std'),minimum=('diff','min'),maximum=('diff','max'),hidden=('hidden','mean'),both_hidden=('both_hidden','mean'),fully_visible=('fully_visible','mean'))
    summary['mcse']=summary.sd_fit/np.sqrt(20)
    summary.to_csv('results/mechanism.csv')
    print(summary.round(4).to_string())
if __name__=='__main__':run()
