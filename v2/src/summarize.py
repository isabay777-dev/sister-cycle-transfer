"""Tables and denominators. One weight per cut within series, then per series."""
from pathlib import Path
import pandas as pd, numpy as np, math
def write(a,name):
    a.to_csv('results/'+name+'.tsv',sep='\t',index=False,float_format='%.10g',na_rep='NA')
def se(x):return x.std()/np.sqrt(x.count()) if x.count()>1 else np.nan
def sim():
    rows=[];intervals=[];pairs=[]
    tests={}
    for arm in ('iid','transfer','dependent','founder','informative'):
        a=pd.read_csv('results/sim_'+arm+'.csv')
        assert len(a)==38000 and not a.duplicated(['run','method']).any()
        if arm in ('iid','transfer'):tests[arm]=a
        a['base']=a.groupby('run').estimate.transform('first')
        a['excess']=a.estimate-a.base
        a['abs_estimate']=a.estimate.abs()
        pop={'iid':0,'transfer':0,'dependent':6/math.pi*math.asin(.65/2)}.get(arm,np.nan)
        for m,t in a.groupby('method',sort=False):
            x=t.estimate
            rows.append(dict(scenario=arm,method=m,n=x.count(),failed=x.isna().sum(),mean=x.mean(),mean_abs=t.abs_estimate.mean(),mean_mcse=se(x),sd=x.std(),target=t.target.mean(),population=pop,excess=t.excess.mean(),n_excess=t.excess.count(),bias=t.bias.mean(),mae=t.error.mean(),mae_mcse=se(t.error),mae_minus_observed=t.vs_observed.mean(),abs_mean_flag=abs(x.mean())>=.10 if pop==0 else np.nan,abs_excess_flag=abs(t.excess.mean())>=.10 if pop==0 else np.nan))
        sets={'primary':a[a.run<200]}
        p=Path('results/intervals_'+arm+'.csv')
        if p.is_file():sets['precision']=pd.read_csv(p)
        for label,df in sets.items():
            for m,t in df.groupby('method',sort=False):
                u=t[t.lo.notna()&t.hi.notna()]
                k=len(u)
                miss=((u.lo>pop)|(u.hi<pop)).sum() if np.isfinite(pop) else np.nan
                f=miss/k if k else np.nan
                intervals.append(dict(scenario=arm,analysis=label,method=m,attempted=len(t),valid=k,excluded=miss,exclusion_rate=f,coverage=1-f,mcse=np.sqrt(f*(1-f)/k) if k else np.nan,width=(u.hi-u.lo).mean(),min_valid_resamples=u.n_boot.min(),population=pop))
    b=tests['iid'].merge(tests['transfer'],on=['method','seed','run'],suffixes=('_iid','_tr'),validate='one_to_one')
    assert len(b)==38000
    np.testing.assert_equal(b.target_iid.values,b.target_tr.values)
    for m,t in b.groupby('method',sort=False):
        diff=t.estimate_tr-t.estimate_iid
        pairs.append(dict(method=m,valid=diff.count(),iid=t.estimate_iid.mean(),transfer=t.estimate_tr.mean(),paired_change=diff.mean(),change_mcse=se(diff),p025_change=diff.quantile(.025),p975_change=diff.quantile(.975)))
    write(pd.DataFrame(pairs),'paired_transfer')
    write(pd.DataFrame(rows),'simulation')
    write(pd.DataFrame(intervals),'coverage')
def real():
    panels=[tag for tag in ['mammal','embryo','lfct','tt'] if Path('results/'+tag+'.csv').is_file()]
    a=pd.concat([pd.read_csv('results/'+tag+'.csv') for tag in panels],ignore_index=True)
    q=pd.concat([pd.read_csv('results/'+tag+'_screen.csv') for tag in panels],ignore_index=True)
    assert not a.duplicated(['panel','series','variant','H','method']).any()
    assert (a.groupby(['panel','series','variant','H']).size()==19).all()
    assert np.isfinite(a.target).all()
    assert (a.supported==(a.estimate.notna()&(a.used>=5)&(a.verified>=30)&(a.roots>=10))).all()
    a['separate']=np.where(a.panel.isin(['embryo','tt','treatment','lfct']),a.series,a.panel)
    rows=[]
    for (label,variant,m),t in a.groupby(['separate','variant','method'],sort=False):
        ok=t.supported.all()
        def score(k):
            return t.groupby('series')[k].mean().mean() if ok and np.isfinite(t[k]).all() else np.nan
        rows.append(dict(panel=label,variant=variant,method=m,windows=len(t),supported=t.supported.sum(),paired=t.vs_observed.count(),
                         mae=score('error'),signed=score('bias'),matched_mae=score('matched_error'),vs_observed=score('vs_observed'),
                         max_half_gap=t.half_gap.max(),min_boot=t.n_boot.min(),min_paired_boot=t.paired_boot.min()))
    result=pd.DataFrame(rows)
    write(result,'empirical')
    write(a[~a.supported][['panel','series','variant','H','method','verified','roots','used','used_roots','n_boot']],'unsupported')
    write(q,'screen')
    z=a[(a.panel=='embryo')&(a.method=='Observed')].copy()
    z['excess_stage']=z.target-z.stage_pairing
    write(z[['series','variant','H','verified','roots','groups_verified','visible','target','target_lo','target_hi','stage_pairing','excess_stage','estimate']],'stage')
    main=result[result.variant=='main']
    wide=main.pivot(index='method',columns='panel',values='mae').reindex(main.method.unique()).reset_index()
    write(wide,'errors')
    q=q[q.variant=='main'].sort_values('H').drop_duplicates(['panel','series'],keep='last')
    write(q,'last_cut')
    print(q.groupby('panel')[['verified','visible','roots','qualified']].sum())
def archive():
    names={'eLife':'../audit/records.csv','AU565':'../alternative/au565.csv','CpG':'../external/pairs.csv','AU565 treatments':'plates/pairs.csv',
           'MDCK tracker':'bulk/pairs.csv','MDCK filtered subset':'bulk/strict.csv','AB embryo':'other/pairs.csv'}
    for p in [*sorted(Path('bulk').glob('lfct_*_hours.csv')),*sorted(Path('bulk').glob('tt_*_hours.csv'))]:names[p.stem]=str(p)
    rows=[]
    for source,path in names.items():
        d=pd.read_csv(path)
        assert not d.duplicated(['series','tree','id']).any()
        n=d[['x','y']].notna().sum(1)
        rows.append(dict(source=source,path=path,series=d.series.nunique(),roots=len(d[['series','tree']].drop_duplicates()),births=len(d),both=n.eq(2).sum(),one=n.eq(1).sum(),neither=n.eq(0).sum()))
    write(pd.DataFrame(rows),'archive')
