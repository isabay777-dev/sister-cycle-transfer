"""Strict validation of public Cyton2 event logs and feasibility summaries only.
Run in external/. Source data are not redistributed. Lifetimes are in hours.
"""
import csv
from pathlib import Path
from hashlib import sha256
from collections import Counter
from scipy.io import loadmat
import numpy as np

def write(path,rows,sep='\t'):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter=sep,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def read(series,path):
    d=loadmat(path,simplify_cells=True)
    family=d['family']
    v=d['values']
    n=len(family)
    assert v.shape==(n,13) and len(set(d['cellNames']))==n
    def idx(k):
        if np.isnan(k): return None
        assert int(k)==k and 1<=k<=n
        return int(k)-1
    moms=[idx(f['mother']) for f in family]
    daughters=[(idx(f['childL']),idx(f['childR'])) for f in family]
    # Independent checks against the event matrix from the same release.
    assert (np.isfinite(v[:,6:9]).sum(axis=1)==1).all()
    b=v[:,1]
    e=np.nansum(v[:,6:9],axis=1)
    scale=30 if series.startswith('cpg') else 240
    assert np.allclose(e*scale,np.rint(e*scale),rtol=0,atol=1e-7)
    assert np.allclose(b*scale,np.rint(b*scale),rtol=0,atol=1e-7)
    et=np.rint(e*scale).astype(int)
    bt=np.rint(b*scale).astype(int)
    gen=v[:,11].astype(int)
    st=v[:,12].astype(int)
    assert np.array_equal(gen,v[:,11]) and np.array_equal(st,v[:,12])
    fates=[f['fate'] for f in family]
    roots=[]
    for i,f in enumerate(family):
        assert np.isclose(b[i],f['start'],rtol=0,atol=1e-8)
        assert np.isclose(e[i]-b[i],f['duration'],rtol=0,atol=1e-8)
        assert v[i,{'divided':6,'died':7,'lost':8}[fates[i]]]==e[i]
        assert et[i]>bt[i] or (et[i]==bt[i] and fates[i]=='lost' and scale==240)
        assert bt[i]>=0
        if moms[i] is None:
            assert gen[i]==0 and bt[i]==0
        else:
            p=moms[i]
            assert i in daughters[p] and fates[p]=='divided'
            assert st[i]==st[p] and gen[i]==gen[p]+1 and bt[i]==et[p]
        a,c=daughters[i]
        if fates[i]=='divided':
            assert a is not None and c is not None and a!=c
            assert moms[a]==moms[c]==i
        else: assert a is None and c is None
        r=i
        seen=set()
        while moms[r] is not None:
            assert r not in seen
            seen.add(r)
            r=moms[r]
        assert gen[i]==len(seen)
        roots.append(r)
    # Each identifier is research-local, unique within a series. No record IDs as features.
    def dt(i):return (et[i]-bt[i])/scale if fates[i]=='divided' else ''
    pairs=[]
    for i,(x,y) in enumerate(daughters):
        if x is None: continue
        pairs.append(dict(series=series,tree=roots[i]+1,generation=gen[i]+2,
            birth=et[i]/scale,x=dt(x),y=dt(y),id=i+1,
            parent='' if moms[i] is None else moms[i]+1,
            x_id=x+1,y_id=y+1,x_fate=fates[x],y_fate=fates[y],
            x_end=et[x]/scale,y_end=et[y]/scale,condition=st[i]))
    assert len(pairs)*2+len(set(roots))==n
    if series.startswith('cpg'):
        assert len(set(roots))=={'cpg3':108,'cpg4':88}[series]
        assert set(st)=={0}
    flow=dict(series=series,cells=n,roots=len(set(roots)),binary=len(pairs),died=fates.count('died'),
        lost=fates.count('lost'),zero_lost=sum(bt==et),negative=sum(et<bt),
        first_exit=min(e),last_division=np.nanmax(v[:,6]),last_death=np.nanmax(v[:,7]),last_loss=np.nanmax(v[:,8]),
        conditions=len(set(st)),both_divide=len([r for r in pairs if r['x'] and r['y']]),
        both_divide_roots=len({r['tree'] for r in pairs if r['x'] and r['y']}),
        one_divides=len([r for r in pairs if bool(r['x'])!=bool(r['y'])]))
    return pairs,flow

def design(rows,h):
    allrows=[r for r in rows if 2<=r['generation']<=5 and r['birth']<=h]
    eligible=[r for r in allrows if r['x'] and r['y'] and max(r['x'],r['y'])<=40]
    visible=[r for r in eligible if max(r['x_end'],r['y_end'])<=h]
    def ntrees(rows):return len(set(r['tree'] for r in rows))
    return dict(series=rows[0]['series'],H=h,birth_pairs=len(allrows),birth_trees=ntrees(allrows),
        both_divide_age40=len(eligible),informative_trees=ntrees(eligible),
        both_visible=len(visible),visible_trees=ntrees(visible),
        exactly_one_visible=sum(min(r['x_end'],r['y_end'])<=h<max(r['x_end'],r['y_end']) for r in eligible),
        neither_visible=sum(h<min(r['x_end'],r['y_end']) for r in eligible),
        latest_required_hour=h+40)

if __name__=='__main__':
    rows=[]; flow=[]; checks=[]; excluded=[]
    with open('raw_manifest.tsv') as f:
        for line in csv.DictReader(f,delimiter='\t'):
            path=Path(line['path'])
            assert sha256(path.read_bytes()).hexdigest()==line['sha256']
            if path.suffix!='.mat': continue
            pairs,counts=read(path.stem,path)
            flow.append(counts)
            if path.stem.startswith('cpg'):
                rows.extend(pairs)
                checks.extend(design(pairs,h) for h in [48,60,72,84])
            else: excluded.extend(pairs)
    assert len(flow)==6 and len(rows)==1407
    write('pairs.csv',rows,',')
    write('tcell_screen_only.csv',excluded,',')
    write('flow.tsv',flow)
    write('feasibility.tsv',checks)
    print('Validated six event files and binary relationships.')
