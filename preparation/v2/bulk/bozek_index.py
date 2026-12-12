"""Reconstruct binary lineage components from the complete image-level division index."""
import collections,json,hashlib
from pathlib import Path
from bozek_fetch import name,chunk
import pandas as pd
import numpy as np
def index():
    pre,a=(name(0).read_bytes()+name(chunk).read_bytes()).split(b', "annotations": [',1)
    return json.loads(pre+b'}'),len(pre)+len(b', "annotations": [')
def visit(vid,v,ims):
    assert sorted(i['frame_id'] for i in ims)==list(range(49,235))
    assert all(i['file_name'].split('/')[0]==v['name'] for i in ims)
    records=[(i['frame_id'],int(k),tuple(map(int,x))) for i in ims for q in i['divisions'] or [] for k,x in q.items()]
    parents=collections.defaultdict(list);births=collections.defaultdict(list)
    neighbors=collections.defaultdict(set)
    for f,c,d in records:
        parents[c].append((f,d))
        for k in d:
            births[k].append((c,f))
            neighbors[k].add(c);neighbors[c].add(k)
    defects=collections.defaultdict(set)
    for c,items in parents.items():
        if len(items)>1:defects[c].add('repeated_mother')
        for f,d in items:
            if len(d)!=2:defects[c].add('nonbinary')
            if any(pf>=f for p,pf in births[c]):defects[c].add('nonforward')
    for k,ps in births.items():
        if len(ps)>1:defects[k].add('multiple_parents')
    bad=set(defects);pending=list(bad)
    while pending:
        c=pending.pop()
        for n in neighbors[c]-bad:pending.append(n);bad.add(n)
    keep={c:(f,d) for f,c,d in records if c not in bad}
    root={};gen={};rows=[]
    prefix='TT_'+v['name']+'_'
    key=lambda c:prefix+str(c)
    if v['dose'] is None:
        assert 47<=vid<=127 or 200<=vid<=270
        series='TT_UnknownA' if vid<=127 else 'TT_UnknownB'
    else:series='TT_'+v['dose']
    for c,(f,d) in sorted(keep.items(),key=lambda x:x[1][0]):
        if births[c]:
            (p,pf),=births[c];root[c]=root[p];gen[c]=gen[p]+1
            assert c in keep[p][1] and f>pf
        else:
            p=None;root[c]=c;gen[c]=1
        r=dict(series=series,tree=key(root[c]),g=gen[c]+1,birth=(f-49)/2,x=None,y=None,
               xdeath=None,ydeath=None,xloss=None,yloss=None,id=key(c),parent=key(p) if p is not None else None,
               mom=(f-pf)/2 if p is not None else None,movie='TT_'+v['name'],video_id=vid,frame=f,
               last_frame_h=92.5,mother_cell=c)
        for s,k in zip(('x','y'),sorted(d)):
            assert births[k]==[(c,f)]
            r[s+'id']=key(k);r[s+'cell']=k
            if k in keep:
                r[s]=(keep[k][0]-f)/2;r[s+'status']='division'
                assert r[s]>0
            else:
                r[s+'status']='unresolved_index_only'
        rows.append(r)
    info=dict(series=series,movie='TT_'+v['name'],video_id=vid,declared_cells=v['cells'],frame_start=49,frame_end=234,
              entries=len(records),binary=sum(len(q)==2 for f,c,q in records),
              flagged_cells=len(defects),removed=len(records)-len(rows),retained=len(rows),roots=len(set(root.values())))
    warnings=[dict(movie='TT_'+v['name'],video_id=vid,cell=c,defect=k) for c,flags in defects.items() for k in sorted(flags)]
    return rows,info,warnings
def flow(df):
    summary=[]
    for k,d in list(df.groupby('series'))+[('ALL',df)]:
        a=d[d.birth<=48]; b=a[a[['x','y']].le(40).all(axis=1)]
        visible=b[b[['x','y']].max(axis=1)<=48-b.birth]
        summary.append(dict(series=k,movies=d.movie.nunique(),roots=d.tree.nunique(),pairs=len(d),
            both=d[['x','y']].notna().all(axis=1).sum(),one=d[['x','y']].notna().sum(axis=1).eq(1).sum(),
            under8=d[['x','y']].lt(8).sum().sum(),h48=len(a),verified=len(b),verified_trees=b.tree.nunique(),
            verified_movies=b.movie.nunique(),visible=len(visible),visible_trees=visible.tree.nunique()))
    return pd.DataFrame(summary)
def main():
    z,n=index();ims=collections.defaultdict(list)
    for i in z['images']:ims[i['video_id']].append(i)
    rows=[];meta=[];defects=[]
    for v in z['videos']:
        vid=v['id']
        if not ims[vid]:
            assert v['cells'] is None
            continue
        a,b,c=visit(vid,v,ims[vid]);rows+=a;meta.append(b);defects+=c
    d=pd.DataFrame(rows)
    assert d.id.is_unique and d.parent.dropna().isin(d.id).all()
    for side in ('x','y'):
        yes=d[side].notna()
        assert yes.eq(d[side+'id'].isin(d.id)).all()
        assert np.array_equal(d.loc[yes,side+'id'].map(d.set_index('id').birth),d.loc[yes,'birth']+d.loc[yes,side])
    d.to_csv('tt_index.csv',index=False)
    pd.DataFrame(meta).to_csv('tt_index_audit.tsv',sep='\t',index=False)
    pd.DataFrame(defects).to_csv('tt_defects.tsv',sep='\t',index=False)
    a=flow(d);print(a.to_string(index=False));a.to_csv('tt_index_flow.tsv',sep='\t',index=False)
if __name__=='__main__':main()
