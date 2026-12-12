"""Stream TT records and audit the event index against raw cell detections, without loading the full file."""
import struct,collections,hashlib,json,sys,csv
from pathlib import Path
import numpy as np,pandas as pd
from bozek_index import index,flow
from bozek_fetch import name,chunk,total

def extract(partial=False):
    z,start=index()
    im={v['id']:v for v in z['images']}
    assert len(im)==len(z['images'])
    counted=collections.Counter();live=collections.Counter()
    moviehash=collections.defaultdict(hashlib.sha256);points=[]
    def flush(img):
        h=moviehash[im[img]['video_id']]
        h.update(struct.pack('>II',im[img]['frame_id'],len(points)))
        for x,y in sorted(points):h.update(struct.pack('>dd',x,y))
        points.clear()
    seen=0;prev=0;carry=b'';cells={};digest=hashlib.sha256()
    if not partial:
        manifest=pd.read_csv('bozek_manifest.tsv',sep='\t')
        assert manifest.bytes.sum()==total and manifest.start.tolist()==list(range(0,total,chunk))
        checks=dict(zip(manifest.path,manifest.sha256))
    for pos in range(0,total,chunk):
        file=name(pos)
        if not file.exists() and partial:break
        b=file.read_bytes()
        assert len(b)==min(chunk,total-pos)
        if not partial:assert hashlib.sha256(b).hexdigest()==checks[str(file)]
        digest.update(b)
        if pos+len(b)<=start:continue
        b=carry+b[max(0,start-pos):]
        if pos+chunk<total:
            j=b.rfind(b'}, {"id"')
            assert j>0
            packet=b[:j+1]
            carry=b[j+3:]
        else:
            assert b.rstrip().endswith(b']}')
            packet=b.rstrip()[:-2];carry=b''
        for v in json.loads(b'['+packet+b']'):
            seen+=1
            assert v['id']==seen
            img=v['image_id'];t=v['time_step'];vid=v['video_id'];c=v['cell_id'];cat=v['category_id']
            assert img>=prev and vid==im[img]['video_id'] and t==im[img]['frame_id'] and cat in (1,2)
            if img!=prev and prev:flush(prev)
            points.append(v['centroid'])
            prev=img;counted[img]+=1;live[img]+=int(cat==1)
            key=(vid,c)
            values=(v['parent_label'],v['time_of_division'],v['time_of_death'],v['first_frame'])
            if key not in cells:
                cells[key]=[values,t,t-1,0,0,0,0,None,None]
            rec=cells[key]
            rec[3]+=1;rec[4]+=int(rec[0]!=values)
            rec[5]+=int(t<=rec[2]);rec[6]+=max(0,t-rec[2]-1);rec[2]=t
            if cat==1:rec[7]=t
            elif rec[8] is None:rec[8]=t
    if not partial:
        flush(prev)
        fingerprints=pd.DataFrame([dict(video_id=k,sha256=v.hexdigest()) for k,v in moviehash.items()])
        fingerprints.to_csv('tt_centroids.tsv',sep='\t',index=False)
        assert fingerprints.sha256.is_unique
        assert not carry
        assert seen==sum(v['num_annotations'] for v in im.values())
        assert all(counted[i]==v['num_annotations'] for i,v in im.items())
        assert all(live[i]==v['cells_alive'] and counted[i]-live[i]==v['dead_cells'] for i,v in im.items())
        Path('bozek_full.sha256').write_text(digest.hexdigest()+'  annotations.json\n')
    rows=[[v,c,*value[0],*value[1:]] for (v,c),value in cells.items() if not partial or v<im[prev]['video_id']]
    data=pd.DataFrame(rows,columns='video_id cell p div death field_first first last n changed duplicated gaps last_live first_dead'.split())
    data.to_csv('tt_pilot_cells.csv' if partial else 'tt_cells.csv',index=False)
    print('records',seen,'last image',prev,'tracks',len(rows),'videos',data.video_id.nunique())
    print('anomalies',[(col,int((data[col]>0).sum())) for col in ['changed','duplicated','gaps']])
    print('div last frame',(data['div']-data['last']).value_counts().head().to_dict())
    print('death last live',(data['death']-data.last_live).value_counts().head().to_dict())
    print('first dead difference',(data['death']-data.first_dead).value_counts().head().to_dict())
    print('death and division together',(data.death.notna()&data['div'].notna()).sum())
    return data
if __name__=='__main__':extract('--pilot' in sys.argv)
