from real import *
def main(arm):
    assert arm in ('lfct','tt')
    files=sorted(Path('bulk').glob(arm+'_*_hours.csv'))
    assert files
    d=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    assert not d.duplicated(['series','tree','id']).any()
    for fold,data in training():
        if fold=='all':
            m=train(fold,data)
            break
    rows=[];screen=[]
    for i,(s,tt) in enumerate(d.groupby('series')):
        seed=327011+(70000 if arm=='lfct' else 80000)+1000*i+48
        t=tt[tt.last_frame_h>=88].copy()
        if not len(t):
            screen.append(dict(panel=arm,series=s,variant='main',birth_rows=len(tt),qualified=False))
            continue
        assert t.mom.dropna().gt(0).all()
        v,q=window(t,48)
        a=q[q[['x','y']].le(40).all(axis=1)]
        keep=len(a)>=30 and a.tree.nunique()>=10
        assert not ((~q[['x','y']].le(40).all(axis=1))&np.isfinite(v.obs).all(1)).any()
        for group,variant in [('tree','main'),('movie','movie')]:
            meta=dict(panel=arm,series=s,variant=variant,H=48,unit='h',seed=seed,cluster=group,groups=q[group].nunique(),groups_verified=a[group].nunique(),
                birth_rows=len(t),all_trees=t.tree.nunique(),qualified=keep,stage_pairing=np.nan)
            screen.append(dict(**meta,candidates=len(q),verified=len(a),roots=a.tree.nunique(),visible=np.isfinite(v.obs).all(1).sum()))
            if not keep:continue
            for r in evaluate(m,t,48,seed,64,999,group=group,extra=True):
                rows.append(dict(**meta,**r))
            print(s,len(a),a.tree.nunique(),variant,flush=True)
    pd.DataFrame(screen).to_csv('results/'+arm+'_screen.csv',index=False)
    if rows:pd.DataFrame(rows).to_csv('results/'+arm+'.csv',index=False,float_format='%.12g')
    print('DONE',arm,len(rows))
if __name__=='__main__':main(sys.argv[1])
