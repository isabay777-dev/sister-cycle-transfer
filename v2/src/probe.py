from bench import *
import os
def train_set(i):
    seed=327011+400000+1000*i
    d=generate(seed,100,'dependent')
    d=d[d.birth<=72].copy()
    b=d.copy()
    b[['x','y']]=np.random.default_rng(seed+1).permutation(d[['x','y']].to_numpy().ravel()).reshape(-1,2)
    return d,b
def setup():
    lines=[];meta=[]
    for i in range(4):
        for k,d in enumerate(train_set(i)):
            for bin_,row in enumerate(counts(d)):
                for reverse in [False,True]:
                    v=row[::-1] if reverse else row
                    fields=' '.join(chr(65+j)+'='+str(n) for j,n in enumerate(v))
                    lines.append('Predict one random categorical draw from these past frequencies. '+fields+'. Reply with a single letter A to H. Draw=')
                    meta.append([i,k,bin_,int(reverse),sum(row)])
    assert len(lines)==128
    Path('perturb/models/prompts.txt').write_text('\n'.join(lines)+'\n')
    pd.DataFrame(meta,columns=['fit','shuffled','bin','reverse','n']).to_csv('perturb/models/prompts.tsv',sep='\t',index=False)
def run():
    # Reuse exactly the same adapter. Local fold slots index consecutive paired and shuffled prompt blocks.
    os.chdir('perturb')
    rows=[]
    for i in range(4):
        seed=327011+400000+1000*i
        fits=[train(FOLDS[2*i+k],d) for k,d in enumerate(train_set(i))]
        np.testing.assert_array_equal(fits[0].ref.m,fits[1].ref.m)
        for j in range(100):
            d=generate(seed+10+j,24,'iid')
            for H in [32,48,64,80]:
                v,q=window(d,H)
                ww=np.ones((1,len(q)))
                acc=[]
                for m in fits:
                    coefs={}
                    for tag,y in predict(m,v,H,24,seed+20000+10000*i+50*j):
                        ok=np.isfinite(y[0]).all(1)
                        w=ww if tag!='IPCW' else ww*ipw(v)
                        coefs[tag]=fast(y[:,ok],w[:,ok]).mean()
                    acc.append(coefs)
                assert acc[0]['Independent']==acc[1]['Independent']
                for tag in METHODS:
                    a,b=[r[tag] for r in acc]
                    rows.append(dict(fit=i,run=j,H=H,method=tag,paired=a,shuffled=b,diff=a-b,hidden=np.isnan(v.obs).mean(),both_hidden=np.isnan(v.obs).all(1).mean()))
        print('probe completed',i,len(rows),flush=True)
    p=pd.DataFrame(rows)
    p.to_csv('results/contrasts.csv',index=False,float_format='%.12g')
    a=p.groupby(['method','H','fit'],sort=False).agg(n=('diff','count'),paired=('paired','mean'),shuffled=('shuffled','mean'),diff=('diff','mean'),hidden=('hidden','mean'),both_hidden=('both_hidden','mean')).reset_index()
    a.to_csv('results/by_fit.csv',index=False)
    a.groupby(['method','H'],sort=False).agg(n=('n','sum'),paired=('paired','mean'),shuffled=('shuffled','mean'),diff=('diff','mean'),minimum=('diff','min'),maximum=('diff','max'),hidden=('hidden','mean'),both_hidden=('both_hidden','mean')).to_csv('../results/probe.csv')
if __name__=='__main__':setup() if 'setup' in sys.argv else run()
