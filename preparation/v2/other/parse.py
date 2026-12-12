"""Convert C. elegans AB lineages to branch lifetimes in minutes without using expression values."""
from pathlib import Path
import collections as co,csv,hashlib,io,re,sys,zipfile
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
TICK=1.25
def convert(name,data):
    marker_id={'RW10348':'HYP','RW10425':'PHA','RW10434':'NEU'}
    if name.startswith('info_ZD_'):
        marker=marker_id[name.split('_')[2]]
        panel='WT'
        group='WT'
        ident=name[:-4]
        batch=re.search(r'(20\d{6})',name).group()
        src='WT_'+batch
    else:
        group,marker,ident=name[:-4].rsplit('_',2)
        panel='RNAi'
        batch=''
        src='PERT_'+group
    assert marker in ('HYP','PHA','NEU'),(name,marker)
    rows=data.splitlines()
    assert rows[0].strip()==b'cell_name\taverage_expression\tbinary_call\ttime_point_expression'
    d={};bad=[]
    for row in rows[1:]:
        if not row.startswith(b'AB'):continue
        r=row.strip().split(b'\t')
        k=r[0].decode('ascii')
        assert k not in d and re.fullmatch('AB[aplrudv]*',k),(name,k)
        if len(r)!=4 or not re.fullmatch(b'-?[0-9]+(?:,-?[0-9]+)*',r[3]):
            bad.append(k)
            continue
        d[k]=r[3].count(b',')+1
    series='CE_'+panel+('' if panel=='WT' else '_'+marker)
    base=dict(series=series,tree=ident,source=name,marker=marker,condition=group,batch=batch,source_group=src,ab_recorded=int('AB' in d))
    tree=base|dict(raw_cells=len(rows)-1,ab_cells=len(d),malformed=len(bad),sha256=hashlib.sha256(data).hexdigest())
    if 'ABa' not in d or 'ABp' not in d:
        return [],tree|dict(status='incomplete anchor')
    children=co.defaultdict(list)
    for k in d:
        if len(k)>3:children[k[:-1]].append(k)
    valid={key:tuple(sorted(kids)) for key,kids in children.items() if key in d and ''.join(sorted(k[-1] for k in kids)) in ('ap','lr','dv')}
    orphans=[k for k in children if k not in d]
    invalid=[k for k in children if k not in valid]
    if any(k not in valid for k in ['ABa','ABp']):
        return [],tree|dict(status='partial founder split')
    zero=min(d['ABa'],d['ABp'])
    end={k:d[k]-zero for k in ['ABa','ABp']}
    out=[];term=co.Counter()
    for k in sorted(d,key=lambda x:(len(x),x)):
        if k not in end:continue
        if k not in valid:
            term[end[k]]+=1
            continue
        a=dict(series=series,tree=ident,g=len(k)-1,birth=end[k]*TICK,x=None,y=None,xdeath=None,ydeath=None,xloss=None,yloss=None,
               id=k,parent=k[:-1] if len(k)>3 else None,mom=d[k]*TICK if len(k)>3 else None,
               condition=group,marker=marker,source_group=src,ab_recorded=int('AB' in d))
        for kid,tag in zip(valid[k],'xy'):
            assert kid not in end
            end[kid]=end[k]+d[kid]
            a[tag+'_id']=kid
            if kid in valid:
                a[tag]=TICK*d[kid]
            else:
                a[tag+'loss']=TICK*d[kid]
        out.append(a)
    mode,n_peak=term.most_common(1)[0]
    m=sum(term.values())
    assert m==len(out)+2
    consistent=sum(n for age,n in term.items() if abs(age-mode)<=1)
    return out,tree|dict(status='included',t0_tick=zero,root_offset=abs(d['ABa']-d['ABp']),binary=len(out),
                 complete=sum(a['x'] is not None and a['y'] is not None for a in out),
                 unresolved_children=m,invalid_splits=len(invalid),orphans=len(orphans),orphaned_ab_cells=len(d)-len(end)-int('AB' in d),
                 earliest_end=min(term)*TICK,modal_end=mode*TICK,last_end=max(term)*TICK,modal_end_n=n_peak,within_tick_n=consistent,
                 share_within_tick=round(consistent/m,5),timing_sha256=hashlib.sha256(repr(sorted(d.items())).encode()).hexdigest())

def main():
    trees=[];records=[]
    for x in csv.DictReader(open(P/'manifest.tsv'),delimiter='\t'):
        f=P/x['file'];raw=f.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==x['sha256']
        z=zipfile.ZipFile(io.BytesIO(raw))
        assert z.testzip() is None
        print(f,len(z.namelist()),z.namelist()[-4:],flush=True)
        for item in sorted(z.namelist()):
            if not item.endswith('.txt') or item.lower().endswith('readme.txt'):continue
            rows,r=convert(item,z.read(item))
            trees.append(r);records.extend(rows)
    t=pd.DataFrame(trees)
    print(t.groupby(['series','status']).size())
    t.to_csv(P/'trees.tsv',index=False,sep='\t')
    assert not t.tree.duplicated().any(),t[t.tree.duplicated()].head()
    assert not t.sha256.duplicated().any(),t[t.sha256.duplicated()].head()
    ok=t[t.status=='included']
    assert not ok.timing_sha256.duplicated().any(),ok[ok.timing_sha256.duplicated()].head()
    a=pd.DataFrame(records)
    assert (a.birth>=0).all() and not a.duplicated(['tree','id']).any()
    print(ok.groupby('series').agg({'tree':'count','ab_recorded':'sum','raw_cells':'sum','ab_cells':'sum','malformed':'sum','binary':'sum','complete':'sum','unresolved_children':'sum','invalid_splits':'sum','orphans':'sum','share_within_tick':'median'}).to_string())
    print(ok.groupby('series').modal_end.describe());print(ok.groupby('series').source_group.nunique())
    a.to_csv(P/'pairs.csv',index=False)
    print(len(a),len(a.dropna(subset=['x','y'])),flush=True)

if __name__=='__main__': main()
