"""Process manually curated TrackMate graphs. Retain units in frames where clocks are unresolved."""
from pathlib import Path
import re,csv,zlib,datetime,zipfile,hashlib,sys
from collections import defaultdict
import pandas as pd,numpy as np

def times(line):
    name='lfct_mcftail' if line=='MCF10A' else 'ranges/'+line+'.central'
    d=defaultdict(list)
    for v in zipfile.ZipFile(name).infolist():
        if not v.filename.lower().endswith(('.tif','.tiff')) or v.filename.startswith('__'):continue
        scale,_,channel,field=v.filename.split('/')[1:5]
        field=re.sub(r'^FLD(?=\d)','FLD_',field)
        if channel.lower()!='phase_contrast':continue
        n=int(re.search(r'(\d+)\.tiff?$',v.filename,re.I)[1])
        d[(scale,field)].append((n,datetime.datetime(*v.date_time)))
    return d

def one(line,v,clocks):
    raw=Path(v.path).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==v.sha256
    d=zlib.decompress(raw,-15) if v.zip_method==8 else raw
    assert len(d)==v.xml_bytes and hashlib.sha256(d).hexdigest()==v.xml_sha256
    field=Path(v.member).stem;mag=v.member.split('/')[-3]
    series='LFCT_'+line.replace('-','')+'_'+mag
    movie=series+'_'+field
    n=int(re.search(rb'nframes="(\d+)"',d)[1])
    tracks=re.findall(rb'<Track [^>]*>.*?</Track>',d,re.S)
    assert len(tracks)==d.count(b'<Track ')
    frame={int(a):int(b) for a,b in re.findall(rb'<Spot ID="(\d+)"[^>]+? FRAME="(\d+)"',d)}
    assert len(frame)==d.count(b'<Spot ')==int(re.search(rb'nspots="(\d+)"',d)[1])
    assert min(frame.values())>=0 and max(frame.values())<n
    stamp=sorted(clocks[mag,field]);adj=[(b[1]-a[1]).total_seconds() for a,b in zip(stamp,stamp[1:])]
    ok=(len(stamp)==n and [i for i,t in stamp]==list(range(stamp[0][0],stamp[0][0]+n)) and
        np.median(adj)==900 and min(adj)>=880 and max(adj)<=920)
    stats=dict(series=series,movie=movie,xml=v.path,frames=n,first_spot=min(frame.values()),last_spot=max(frame.values()),
               nspots=len(frame),ntracks=len(tracks),nfiles=len(stamp),min_sec=min(adj,default=''),median_sec=np.median(adj) if adj else '',max_sec=max(adj,default=''),
               timestamp_span_h=(stamp[-1][1]-stamp[0][1]).total_seconds()/3600 if adj else '',
               clock_min=15 if ok else None,declared_splits=sum(map(int,re.findall(rb'NUMBER_SPLITS="(\d+)"',d))),
               raw_binary=0,affected_splits=0,merge_or_complex=0,edge_gap=0,inconsistent=0,kept_splits=0,kept_roots=0)
    out=[]
    for record in tracks:
        edgelist=re.findall(rb'<Edge SPOT_SOURCE_ID="(\d+)" SPOT_TARGET_ID="(\d+)"',record)
        assert len(edgelist)==record.count(b'<Edge ')
        if not edgelist:continue
        predecessors=defaultdict(list);nexts=defaultdict(list);spots=set();gap=False
        for x,y in edgelist:
            a,b=sorted((int(x),int(y)),key=frame.__getitem__)
            predecessors[b].append(a);nexts[a].append(b)
            spots.update((a,b))
            if frame[b]!=frame[a]+1:gap=True
        roots=spots-set(predecessors)
        split={i for i,l in nexts.items() if len(l)==2}
        stats['raw_binary']+=len(split)
        if not split:continue
        merge=(len(roots)!=1 or max(map(len,predecessors.values()))>1 or max(map(len,nexts.values()))>2)
        mismatch=len(split)!=int(re.search(rb'NUMBER_SPLITS="(\d+)"',record)[1])
        if merge or gap or mismatch:
            stats['affected_splits']+=len(split)
            stats['merge_or_complex']+=len(split)*merge
            stats['edge_gap']+=len(split)*gap
            stats['inconsistent']+=len(split)*mismatch
            continue
        stats['kept_splits']+=len(split);stats['kept_roots']+=1
        root=roots.pop()
        uid=lambda k:movie+'_'+str(k)
        prev={root:None};g={root:1}
        for i in sorted(spots,key=frame.__getitem__):
            if i!=root:
                p=predecessors[i][0]
                prev[i]=p if p in split else prev[p]
                g[i]=g[p]+int(p in split)
            if i not in split:continue
            birth=frame[i]+1
            row=dict(series=series,tree=uid(root),g=g[i]+1,birth=birth,
                     x=None,y=None,xdeath=None,ydeath=None,xloss=None,yloss=None,
                     id=uid(i),parent=uid(prev[i]) if prev[i] is not None else None,
                     mom=frame[i]-frame[prev[i]] if prev[i] is not None else None,
                     movie=movie,last_frame=n-1,source=v.path,clock_min=15 if ok else None)
            for side,j in zip(('x','y'),sorted(nexts[i])):
                while len(nexts[j])==1:j=nexts[j][0]
                elapsed=frame[j]+1-birth
                assert elapsed>0
                if j in split:
                    row[side]=elapsed
                    row[side+'status']='division'
                elif frame[j]==n-1:row[side+'status']='last_frame'
                else:
                    row[side+'loss']=elapsed
                    row[side+'status']='unresolved'
                row[side+'id']=uid(j)
            out.append(row)
    assert len(out)==stats['kept_splits']
    return stats,out
def main(lines):
    rows=[];meta=[]
    for line in lines:
        clocks=times(line)
        for v in pd.read_csv(line+'_manifest.tsv',sep='\t').itertuples():
            stats,pairs=one(line,v,clocks)
            meta.append(stats);rows.extend(pairs)
    raw=pd.DataFrame(rows);m=pd.DataFrame(meta)
    assert raw.id.is_unique and (raw.g==2).eq(raw.parent.isna()).all()
    assert raw.parent.dropna().isin(raw.id).all()
    for side in ('x','y'):
        assert raw[side+'id'].isin(raw.id).eq(raw[side].notna()).all()
        good=raw[side].notna()
        assert np.array_equal(raw.loc[good,side+'id'].map(raw.set_index('id').birth),raw.loc[good,'birth']+raw.loc[good,side])
    for line in lines:
        tag='LFCT_'+line.replace('-','')+'_'
        sub=raw[raw.series.str.startswith(tag)].copy()
        fn='lfct_'+line
        sub.to_csv(fn+'_frames.csv',index=False)
        m[m.series.str.startswith(tag)].to_csv(fn+'_audit.tsv',index=False,sep='\t')
        h=sub[sub.clock_min==15].copy()
        if not h.empty:
            for col in ['birth','mom','x','y','xdeath','ydeath','xloss','yloss','last_frame']:
                h[col]=h[col].astype(float)/4
            h=h.rename(columns={'last_frame':'last_frame_h'})
            h.to_csv(fn+'_hours.csv',index=False)
            print('Confirmed 15 min fields',line,len(h),h.tree.nunique(),h[['x','y']].notna().all(axis=1).sum())
            for cut in (24,32,36,48):
                s=h[(h.birth<=cut)&(h.last_frame_h>=cut+40)]
                y=s[s[['x','y']].le(40).all(axis=1)]
                print('cut',cut,len(s),len(y),y.tree.nunique(),y.movie.nunique())
    print(m.groupby('series')[['ntracks','declared_splits','raw_binary','affected_splits','kept_splits','kept_roots']].sum())
if __name__=='__main__':main(sys.argv[1:])
