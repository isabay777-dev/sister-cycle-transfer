"""Validate paired MDCK tracker splits and retain a separately screened sensitivity panel."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,re,csv,zipfile,os
import numpy as np, pandas as pd
from scipy.io import loadmat
Z=zipfile.ZipFile('mdck.tail')
U=('x','y')
def hour(frame):return frame/15
def identifiers(i):
    name=Z.infolist()[i].filename
    date,condition,member=name.split('/')[-3:]
    if date=='17_09_25':cond='WW'+condition[0]
    elif '90%' in condition:cond='WS'
    elif 'Tet+' in condition:cond='SCRpos'
    elif 'Tet-' in condition:cond='SCRneg'
    else:cond='WT'
    ch='small' if member.startswith('10%') else ('large' if member.startswith('90%') else 'single')
    field=re.search(r'tracks (\d+)\.mat$',member)[1]
    experiment='MDCK_'+date.replace('_','')+'_'+cond
    return name,date,experiment+'_'+ch,experiment+'_f'+field
def parse(path):
    i=int(path.stem)
    name,date,series,movie=identifiers(i)
    ns=f'MDCK{i:02d}_'
    mat=loadmat(path,simplify_cells=True)
    assert [v.strip() for v in mat['track_labels']]==['x','y','frm','ID','parentID','rootID','class_label']
    assert [v.strip() for v in mat['class_labels']]==['interphase','prometaphase','metaphase','anaphase','apoptosis']
    d=mat['tracks'][:,2:]
    assert np.isfinite(d[:,[0,1,3,4]]).all()
    assert (d[np.isfinite(d)]%1==0).all() and np.nanmin(d)>=0
    t=pd.DataFrame(np.nan_to_num(d,nan=-1).astype('i8'),columns='frm cell p root state'.split())
    assert not t.duplicated(['cell','frm']).any()
    assert t.state.between(0,4).all()
    frames=len(mat['cell_count'])
    assert t.frm.min()>=0 and t.frm.max()<frames
    t=t.sort_values(['cell','frm'])
    r=t.groupby('cell').agg(a=('frm','min'),b=('frm','max'),n=('frm','size'),p=('p','first'),root=('root','first'),last=('state','last'),first=('state','first'),np=('p','nunique'),nr=('root','nunique'))
    assert r.np.max()==r.nr.max()==1
    byid=dict(zip(r.index,r.itertuples()))
    kids=defaultdict(list)
    root={};gen={};mismatches=set()
    for k in sorted(byid,key=lambda k:byid[k].a):
        row=byid[k]
        if row.p<0:
            root[k]=k;gen[k]=1
        else:
            assert 1<=row.a-byid[row.p].b<=4
            kids[row.p].append(k)
            root[k]=root[row.p]
            gen[k]=gen[row.p]+1
        if row.root!=root[k]:mismatches.add(root[k])
    fates={k:set(np.atleast_1d(v).astype(int)) for k,v in mat['fates'].items()}
    assert set(kids)==fates['P_div']
    assert all(len(v)==2 for v in kids.values())
    assert not set(kids).intersection(fates['P_FP']|fates['P_apop'])
    assert not set(j for v in kids.values() for j in v).intersection(fates['P_FP'])
    # Per-event screening depends on local split evidence and preceding segment only.
    # A row enters the strict panel only if this event and all ancestors pass.
    panel={}; tests={}
    for k in sorted(kids,key=lambda k:byid[k].b):
        row=byid[k]
        a,b=[byid[j] for j in kids[k]]
        flags=dict(root_ok=root[k] not in mismatches,
                   adjacent=a.a==b.a==row.b+1,
                   marker=(row.last in (1,2,3) or (a.first==3 and b.first==3)),
                   no_conflict=4 not in (row.last,a.first,b.first),
                   age_ok=row.p<0 or row.b-byid[row.p].b>=120)
        tests[k]={kk:int(v) for kk,v in flags.items()}
        panel[k]=all(flags.values()) and (row.p<0 or panel[row.p])
    rows=[]
    for k in sorted(kids):
        mother=byid[k];p=mother.p
        birth=mother.b+1
        q=dict(series=series,tree=ns+str(root[k]),g=gen[k]+1,birth=hour(birth),
               x=None,y=None,xdeath=None,ydeath=None,xloss=None,yloss=None,
               id=ns+str(k),parent=ns+str(p) if p>=0 else None,
               mom=hour(mother.b-byid[p].b) if p>=0 else None,
               date=date,movie=movie,source=path.name,frame=birth,last_frame_h=hour(frames-1),
               raw_root=mother.root,parent_state=mother.last,panel=int(panel[k]),**tests[k])
        # Numeric ID ordering has no biological direction. Use symmetric scoring.
        for side,j in zip(U,sorted(kids[k])):
            cell=byid[j]
            assert cell.b>=birth
            age=hour(cell.b+1-birth)
            assert age>0
            status='division' if j in kids else ('P_apop' if j in fates['P_apop'] else ('last_frame' if cell.b==frames-1 else 'unresolved'))
            if status=='division':q[side]=age
            elif status=='P_apop':q[side+'death']=age
            elif status=='unresolved':q[side+'loss']=age
            q[side+'status']=status
            q[side+'id']=ns+str(j)
            q[side+'extra_lag']=cell.a-birth
            q[side+'gaps']=cell.b-cell.a+1-cell.n
            q[side+'first_state']=cell.first
            q[side+'panel']=int(panel[j]) if j in kids else None
        rows.append(q)
    return rows,dict(series=series,date=date,movie=movie,member=name,source=path.name,
         frames=frames,first=t.frm.min(),last=t.frm.max(),last_frame_h=hour(frames-1),observations=len(t),
         tracks=len(r),n_P_div=len(kids),n_P_apop=len(fates['P_apop']),n_P_FP=len(fates['P_FP']),
         roots=len(set(root[k] for k in kids)),root_discrepancy_trees=len(mismatches),
         root_discrepancy_splits=sum(root[k] in mismatches for k in kids),max_g=max(gen.values()))
def flow(d):
    out=[]
    for series,y in list(d.groupby('series'))+[('ALL',d)]:
        for h in [0,24,32,36,39,48]:
            t=y if not h else y[(y.birth<=h)&(y.last_frame_h>=h+40)]
            v=t[t[['x','y']].notna().all(axis=1)] if not h else t[t[['x','y']].le(40).all(axis=1)]
            incomplete=v[v[['x','y']].max(axis=1)>h-v.birth] if h else v
            out.append(dict(series=series,cut=h,movies=t.movie.nunique(),dates=t.date.nunique(),pairs=len(t),
              trees=t.tree.nunique(),verified=len(v),verified_trees=v.tree.nunique(),verified_movies=v.movie.nunique(),
              verified_incomplete=len(incomplete) if h else '',both_ge8=v[['x','y']].ge(8).all(axis=1).sum(),
              raw_x_y_lt8=t[['x','y']].lt(8).sum().sum(),divisions=t[['x','y']].notna().sum().sum(),
              one=t[['x','y']].notna().sum(axis=1).eq(1).sum(),none=t[['x','y']].isna().all(axis=1).sum(),
              tracker_apop=t[['xdeath','ydeath']].notna().sum().sum(),loss=t[['xloss','yloss']].notna().sum().sum()))
    return pd.DataFrame(out)
def main():
    rows=[];audit=[]
    paths=sorted(Path('mdck').glob('[0-9][0-9].mat'))
    for path in paths:
        a,b=parse(path)
        rows+=a;audit.append(b)
    d=pd.DataFrame(rows)
    assert d.id.is_unique and pd.DataFrame(audit).groupby('movie').frames.nunique().max()==1
    assert sorted(p.stem for p in paths)==[f'{i:02d}' for i,m in enumerate(Z.infolist()) if 'track' in m.filename.lower()]
    ma=pd.read_csv('mdck_manifest.tsv',sep='\t')
    assert ma.sha256.nunique()==len(ma) or ma.loc[ma.path.str.endswith('.mat'),'sha256'].is_unique
    for row in ma.itertuples():assert hashlib.sha256(Path(row.path).read_bytes()).hexdigest()==row.sha256
    pd.DataFrame(audit).to_csv('mdck_audit.tsv',sep='\t',index=False)
    strict=d[d.panel==1].copy()
    for side in U:
        mask=strict[side+'panel']==0
        strict.loc[mask,side+'status']='unconfirmed_split'
        strict.loc[mask,side+'loss']=strict.loc[mask,side]
        strict.loc[mask,side]=np.nan
    for tag,data in [('pairs',d),('strict',strict)]:
        assert data[data.g>2].parent.isin(data.id).all()
        assert set(data.parent.dropna())<=set(data.id)
        for side in U:
            good=data[side].notna()
            assert (good==data[side+'id'].isin(data.id)).all()
            keyed=data.set_index('id')
            assert np.allclose(data.loc[good,side+'id'].map(keyed.birth),data.loc[good,'birth']+data.loc[good,side])
            assert np.allclose(data.loc[good,side+'id'].map(keyed.mom),data.loc[good,side])
        data.to_csv(tag+'.csv',index=False)
        stats=flow(data);stats.to_csv(tag+'_flow.tsv',sep='\t',index=False)
        print(tag,stats.tail(6).to_string(index=False))
if __name__=='__main__':main()
