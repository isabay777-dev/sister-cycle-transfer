"""Independent arithmetic on saved records only. No prediction code is imported."""
from pathlib import Path
from scipy.stats import rankdata
import pandas as pd,numpy as np,itertools
def correlation(q):
    r=rankdata(q[['x','y']].to_numpy()).reshape(-1,2)
    return np.corrcoef(np.r_[r[:,0],r[:,1]],np.r_[r[:,1],r[:,0]])[0,1]
def expected(q):
    # Alternate calculation. Leave one duration out and average the rank of all available partners.
    b=pd.DataFrame(np.repeat(q[['tree','g']].to_numpy(),2,axis=0),columns=['tree','g'])
    b['rank']=rankdata(q[['x','y']].to_numpy())-len(q)-.5
    c=b.groupby(['tree','g'])['rank']
    mean=(c.transform('sum')-b['rank'])/(c.transform('size')-1)
    return (b['rank']*mean).sum()/(b['rank']**2).sum()
def check():
    d0=pd.read_csv('../audit/records.csv')
    sets={'development':d0,'shift':d0,'AU565':pd.read_csv('../alternative/au565.csv'),'CpG':pd.read_csv('../external/pairs.csv'),
        'treatment':pd.read_csv('plates/pairs.csv'),'tracker_raw':pd.read_csv('bulk/pairs.csv'),'tracker_strict':pd.read_csv('bulk/strict.csv'),'embryo':pd.read_csv('other/pairs.csv')}
    sets['treatment']['series']=sets['treatment'].series.str.split('_',n=1).str[1]
    for key in ('lfct','tt'):
        if Path('results/'+key+'.csv').is_file():sets[key]=pd.concat([pd.read_csv(f) for f in Path('bulk').glob(key+'_*_hours.csv')])
    a=pd.concat([pd.read_csv('results/'+k+'.csv') for k in ['mammal','embryo','lfct','tt'] if Path('results/'+k+'.csv').is_file()])
    z=a[a.method=='Observed']
    strict=pd.read_csv('other/clock_qc.tsv',sep='\t').query('strict_H90==1').tree
    checks=[]
    for row in z.itertuples():
        data=sets[row.panel]
        d=data[data.series==row.series].rename(columns={'generation':'g'})
        cap=60 if row.unit=='min' else 40
        if row.variant=='clock_qc':d=d[d.tree.isin(strict)]
        if 'last_frame_h' in d:d=d[d.last_frame_h>=row.H+cap]
        q=d[(d.g<=(8 if cap==60 else 5))&(d.birth<=row.H+1e-6)&(d.x<=cap)&(d.y<=cap)]
        visible=q[q.birth+q[['x','y']].max(axis=1)<=row.H+1e-6]
        assert (len(q),q.tree.nunique(),len(visible))==(row.verified,row.roots,row.visible),row
        r=correlation(q)
        err=abs(r-row.target)
        assert err<1e-10,(row.series,err)
        if cap==60:assert abs(expected(q)-row.stage_pairing)<1e-10
        if len(visible)>=5:assert abs(row.estimate-correlation(visible))<1e-10
        else:assert pd.isna(row.estimate)
        checks.append([row.panel,row.series,row.variant,row.H,len(q),len(visible),err])
    x=pd.DataFrame(checks,columns=['panel','series','variant','H','later','visible','target_abs_delta'])
    x.to_csv('audit/independent.tsv',sep='\t',index=False)
    print('Independent raw-record counts, doubled midranks, available-case estimates and stage expectations passed',len(x),'windows. Max target error',x.target_abs_delta.max())
    if not Path('results/intervals_iid.csv').exists():return
    for label in ['iid','transfer','dependent']:
        t=pd.read_csv('results/intervals_'+label+'.csv')
        pop=6*np.arcsin(.65/2)/np.pi if label=='dependent' else 0.
        tt=t.assign(miss=lambda d:(d.lo>pop)|(d.hi<pop))
        assert tt.lo.notna().all() and tt.hi.notna().all() and len(t)==38000
        c=pd.read_csv('results/coverage.tsv',sep='\t')
        v=c[(c.scenario==label)&(c.analysis=='precision')].set_index('method')
        np.testing.assert_array_equal(tt.groupby('method').miss.sum(),v.sort_index().excluded)
        print(label,'conditional interval totals checked',len(tt))
if __name__=='__main__':check()
