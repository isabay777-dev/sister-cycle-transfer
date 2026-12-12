"""Read v2 workbooks with no changes to the input. All times in hours."""
from pathlib import Path
import hashlib, zipfile, csv, math
import pandas as pd
import numpy as np
import openpyxl
from collections import Counter

def read():
    records=[]
    for f in csv.DictReader(open('initial_manifest.tsv'),delimiter='\t'):
        p=Path('data/source')/f['filename']
        assert p.stat().st_size==int(f['bytes']) and hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256']
        assert zipfile.ZipFile(p).testzip() is None
        w=openpyxl.load_workbook(p,read_only=True,data_only=True)
        for sheet in w:
            rows=sheet.values
            names=[str(n).strip() if n else None for n in next(rows)]
            assert len(set(names)-{None})==len([n for n in names if n])
            for index, vals in enumerate(rows,2):
                assert not any(v is not None for n,v in zip(names,vals) if not n)
                d={k: (float('nan') if v is None or str(v).strip().lower()=='nan' else float(v)) for k,v in zip(names,vals) if k}
                if not d or all(math.isnan(v) for v in d.values()):continue
                a=dict(series=sheet.title,row=index,tree=int(d['Lineage ID']),g=int(d['Generation']),birth=d['Birth time'],
                       id=int(d['Mother ID']),parent=int(d['Grandmother ID']),mom=d['Mother cycle length'],gm=d['Grandmother cycle length'])
                for i,t in enumerate('xy',1):
                    for key,suffix in zip(('','death','loss','id'),('cycle length','time to death','time to cell loss','ID')):
                        a[t+key]=d[f'Sibling {i} '+suffix]
                    a[t+'id']=int(a[t+'id'])
                records.append(a)
    return pd.DataFrame(records).round(8)

def verify(table):
    checks=[]; issues=[]; flows=[]; windows=[]
    inv=pd.read_csv('initial_inventory.tsv',sep='\t').set_index('series')
    for name,df in table.groupby('series',sort=False):
        i=inv.loc[name]
        both=(df.x.gt(0)&df.y.gt(0))
        assert [len(df),df.tree.nunique(),sum(both),sum(~both)]==list(i.iloc[1:])
        events=Counter();deltas=[];births=[];loss=[];cd=[];c=Counter()
        for tr,h in df.groupby('tree'):
            cells={};splits={};roots=0
            def flag(r,problem):
                issues.append((name,tr,r.row,r.id,problem));c[problem]+=1
            for r in h.itertuples():
                if r.id in splits: flag(r,'duplicate mother')
                splits[r.id]=r
                if not r.birth>=0: flag(r,'birth')
                births.append(r.birth)
                for t in 'xy':
                    k=getattr(r,t+'id')
                    if k in cells:flag(r,'duplicate sister')
                    cells[k]=(r,getattr(r,t))
                    ev={v:getattr(r,t+v) for v in ('','death','loss') if np.isfinite(getattr(r,t+v))}
                    if len(ev)!=1:flag(r,'ambiguous event')
                    for key,time in ev.items():
                        if time<=0:flag(r,'nonpositive '+key)
                        events[key]+=1
                        deltas.append(time)
                        if key=='loss':loss.append(round(r.birth+time,5))
                        if key=='':cd.append(r.birth+time)
            for r in h.itertuples():
                if r.id not in cells:
                    roots+=1
                    if r.g!=2:flag(r,'orphan')
                    continue
                s,length=cells[r.id]
                c['linked']+=1
                if s.g+1!=r.g:flag(r,'generation')
                if not abs(s.birth+length-r.birth)<1e-6:flag(r,'timing')
                if not abs(r.mom-length)<1e-6:flag(r,'copied mother length')
                if s.id!=r.parent:flag(r,'grandmother ID')
                if not np.isclose(s.mom,r.gm,equal_nan=True):flag(r,'copied grandmother length')
                seen=set();k=r.id
                while k in cells:
                    if k in seen:flag(r,'cycle');break
                    seen.add(k);k=cells[k][0].id
            for k,(r,l) in cells.items():
                if np.isfinite(l) and k not in splits:flag(r,'division without child row')
            c['roots']+=roots
            if roots!=1:flag(r,'root count')
        frame_candidates=[j for j in range(1,16) if np.max(np.abs((z:=np.array(births+deltas)*60/j)-z.round()))<1e-5]
        checks.append(dict(series=name,rows=len(df),trees=df.tree.nunique(),both=sum(both),divisions=events[''],death=events['death'],loss=events['loss'],
                           observed_max_div_h=round(max(cd),5),loss_peaks=str(Counter(loss).most_common(4)),grid_minutes=max(frame_candidates,default=0),**c))
        for g,h in df.groupby('g'):
            n=h[['x','y']].notna().sum(axis=1)
            flows.append(dict(series=name,g=g,trees=h.tree.nunique(),rows=len(h),both=sum(n==2),one=sum(n==1),neither=sum(n==0),trees_both=h.tree[n==2].nunique(),
                              deaths=h[['xdeath','ydeath']].count().sum(),losses=h[['xloss','yloss']].count().sum(),
                              ambiguous=sum(h[[t,t+'death',t+'loss']].count(axis=1).ne(1).sum() for t in 'xy')))
        for cut in (48,60,72,84,96):
            h=df.loc[(df.g<=5)&(df.birth<=cut)]
            ok=h[['x','y']].gt(0).all(axis=1)
            obs=h[['x','y']].add(h.birth,axis=0).le(cut+1e-6)
            windows.append(dict(series=name,h=cut,rows=len(h),later_pairs=sum(ok),later_trees=h.tree[ok].nunique(),observed=obs.all(axis=1).sum(),trees_obs=h.tree[obs.all(axis=1)].nunique(),one=obs.sum(axis=1).eq(1).sum(),neither=obs.sum(axis=1).eq(0).sum()))
    for name,rows in [('checks',checks),('flow',flows),('windows',windows),('issues',pd.DataFrame(issues,columns=['series','tree','row','id','issue']))]:
        pd.DataFrame(rows).to_csv('audit/'+name+'.csv',index=False)
if __name__=='__main__':
    data=read()
    data.to_csv('audit/records.csv',index=False)
    verify(data)
