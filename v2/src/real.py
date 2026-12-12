"""Apply locked fits to series, track support and stratified pairing controls."""
from bench import *
from scipy.stats import rankdata
def stage(q):
    r=rankdata(q[['x','y']].to_numpy()).reshape(-1,2)-(len(q)+.5)
    group=q.groupby(['tree','g']).ngroup().to_numpy()
    u=np.bincount(group,weights=r.sum(1))
    ss=np.bincount(group,weights=(r*r).sum(1))
    k=2*np.bincount(group)
    return ((u*u-ss)/(k-1)).sum()/ss.sum()
def cpg():
    d=pd.read_csv('../external/pairs.csv').rename(columns={'generation':'g'})
    out=[]
    for s,t in d.groupby('series'):
        t=t.copy()
        assert t.id.is_unique
        t['mom']=t.birth-t.parent.map(t.set_index('id').birth)
        assert t.mom[t.g>2].gt(0).all()
        for tag in 'xy':
            for col,fate in [('death','died'),('loss','lost')]:
                t[tag+col]=(t[tag+'_end']-t.birth).where(t[tag+'_fate']==fate)
        out.append(t)
    return pd.concat(out,ignore_index=True)
def dose():
    d=pd.read_csv('plates/pairs.csv')
    d['series']=d.series.str.split('_',n=1).str[1]
    return d
def ce():
    t=pd.read_csv('other/pairs.csv')
    qc=pd.read_csv('other/clock_qc.tsv',sep='\t')
    t=t.merge(qc[['tree','strict_H90']],on='tree',validate='many_to_one',how='left')
    assert t.strict_H90.notna().all()
    for a in ['birth','mom','x','y','xdeath','ydeath','xloss','yloss']:
        t[a]=t[a]*(2/3)
    return t
def main(part):
    t0=time.perf_counter()
    rows=[];screen=[]
    def run(m,d,panel,horizons,prefix,variant='main',group='tree',dev=None):
        is_ce=panel=='embryo'
        for i,(s,t) in enumerate(d.groupby('series')):
            if dev and s!=dev:continue
            for h in horizons:
                H=h*(2/3) if is_ce else h
                cap=8 if is_ce else 5
                seed=327011+prefix+i*1000+h
                v,q=window(t,H,cap)
                a=q[q[['x','y']].le(40).all(axis=1)]
                assert not ((~q[['x','y']].le(40).all(axis=1))&np.isfinite(v.obs).all(1)).any()
                keep=len(a)>=30 and a.tree.nunique()>=10
                meta=dict(panel=panel,series=s,variant=variant,H=h,unit='min' if is_ce else 'h',seed=seed,cluster=group,
                    groups=q[group].nunique(),groups_verified=a[group].nunique(),birth_rows=len(t),all_trees=t.tree.nunique(),
                    qualified=keep,stage_pairing=stage(a) if is_ce and keep else np.nan)
                screen.append(dict(**meta,candidates=len(q),verified=len(a),roots=a.tree.nunique(),visible=np.isfinite(v.obs).all(1).sum()))
                if not keep:continue
                assert q.mom.dropna().gt(0).all(), (s,q.mom.min())
                rec=evaluate(m,t,H,seed,16 if is_ce else 64,99 if is_ce else 999,cap=cap,group=group,extra=True)
                assert len(rec)==19
                for r in rec:
                    rows.append(dict(**meta,**r))
                print(s,h,variant,len(a),round(time.perf_counter()-t0,2),'s',flush=True)
        pd.DataFrame(screen).to_csv('results/'+part+'_screen.csv',index=False)
        pd.DataFrame(rows).to_csv('results/'+part+'.csv',index=False,float_format='%.12g')
    for fold,t in training():
        if fold!='all':
            if part=='mammal':
                d=pd.read_csv('../audit/records.csv')
                reps=d[d.series.str.startswith('rep')]
                assert fold not in set(t.series)
                run(train(fold,t),reps,'development',[48,60,72],0,dev=fold)
            continue
        m=train('all',t)
        if part=='mammal':
            run(m,d[~d.series.str.startswith('rep')],'shift',[48,60,72],10000)
            run(m,pd.read_csv('../alternative/au565.csv').rename(columns={'generation':'g'}),'AU565',[48],20000)
            run(m,cpg(),'CpG',[48,60,72],30000)
            run(m,dose(),'treatment',[48],40000)
            run(m,dose(),'treatment',[48],40000,'field','source')
            for label in ['pairs','strict']:
                d=pd.read_csv('bulk/'+label+'.csv')
                d=d[d.last_frame_h>=76]
                panel='tracker_'+('raw' if label=='pairs' else 'strict')
                run(m,d,panel,[36],50000)
                run(m,d,panel,[36],50000,'movie','movie')
        elif part=='embryo':
            d=ce()
            run(m,d,'embryo',[60,75,90],60000,group='source_group')
            run(m,d,'embryo',[90],60000,'embryo_bootstrap','tree')
            run(m,d[d.strict_H90==1],'embryo',[90],60000,'clock_qc','source_group')
        else:raise ValueError(part)
        break
    print('DONE',part,len(rows),'peak_rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':main(sys.argv[1])
