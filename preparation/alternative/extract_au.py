"""Audit the published AU565 grids without fitting or measuring association."""
from pathlib import Path
from collections import Counter
import csv
from openpyxl import load_workbook
terminal=[]
def grids(p):
    batch,well,field,_=p.stem.split('_')
    t=list(load_workbook(p,read_only=True,data_only=True)['R'].values)
    assert list(t[0][1:18])==['Transition','Death','Division']*5+['Lineage Size','exp_time']
    endpoint=t[1][17]
    assert endpoint==(193 if batch=='AU00701' else 192)
    root_ix=[i for i,row in enumerate(t) if row[0] is not None]
    assert root_ix==[9+18*i for i in range(25)]
    for n,root in enumerate(root_ix,1):
        assert t[root][0]==n
        tree=f'{batch}_{well}_{field}_{n:02}'
        nodes={}
        # 16 rows in a fixed binary layout. Final generation occupies every row.
        for g in range(1,6):
            for j in range(2**(g-1)):
                r=root-8+(2*j+1)*8//(2**(g-1))
                c=1+(g-1)*3
                a,d,v=t[r][c:c+3]
                if all(vv is None for vv in (a,d,v)):continue
                k=2**(g-1)+j
                nodes[k]=(a,d,v,r+1,c+1)
            assert g==1 or sum(1 for a in t[root-8:root+8] if any(x is not None for x in a[c:c+3]))==sum(1 for k in nodes if k.bit_length()==g)
        for k in list(nodes):
            if k>1 and nodes[k//2][2]==endpoint:
                assert nodes[k][:3]==(endpoint,None,endpoint)
                terminal.append((tree,k,nodes[k][3],nodes[k][4]))
                del nodes[k]
        yield batch,well,field,tree,endpoint,nodes

def convert(source,batch,well,field,tree,endpoint,nodes):
    for k,(a,d,v,r,c) in nodes.items():
        assert k==1 or k//2 in nodes,(tree,k,'orphan')
        birth=0 if k==1 else nodes[k//2][2]
        assert a is not None and ((d is None)!=(v is None)),(tree,k,'ambiguous',nodes[k])
        assert birth is not None and birth<=a<=(v or d)<=endpoint and birth<(v or d),(tree,k,'time',birth,a,d,v)
        haskids=(k*2 in nodes,k*2+1 in nodes)
        expected=(v is not None and v<endpoint)
        assert haskids==(expected,expected),(tree,k,'split',haskids,v)
    for k,(a,d,v,r,c) in nodes.items():
        if 2*k not in nodes:continue
        birth=v/2
        ans=dict(series=batch,tree=tree,generation=k.bit_length()+1,birth=birth,id=tree+'_'+str(k),
                 parent=tree+'_'+str(k//2) if k>1 else '',mom=birth-nodes[k//2][2]/2 if k>1 else '',
                 admin_age=endpoint/2-birth,well=well,field=field,in_loader=int(well=="A3" or batch=="AU00601" or field=="1"),source=source,source_row=r,source_col=c+2)
        for tag,kid in zip('xy',(2*k,2*k+1)):
            at,death,div,_,_=nodes[kid]
            ans[tag]=div/2-birth if 2*kid in nodes else ''
            ans[tag+'death']=death/2-birth if death else ''
            ans[tag+'loss']=''
            ans[tag+'status']='division' if 2*kid in nodes else ('death' if death else 'administrative')
        yield ans

def subset(rows,b=48):
    return [r for r in rows if 2<=r['generation']<=5 and r['birth']<=b and r['x'] and r['y'] and max(r['x'],r['y'])<=40]

def summary(rows):
    for by in ['series','source']:
        for key in sorted(set(r[by] for r in rows)):
            group=[r for r in rows if r[by]==key]
            f=subset(group)
            print(key,len(group),len(f),len({r['tree'] for r in f}),sum(max(r['x'],r['y'])+r['birth']<=48 for r in f),Counter(r['generation'] for r in f))
if __name__=='__main__':
    allrows=[];bad=[]; nc=Counter()
    for p in sorted(Path('.').glob('AU*.xlsx')):
        for args in grids(p):
            try:rows=list(convert(p.name,*args))
            except AssertionError as e:bad.append(str(e));continue
            allrows.extend(rows)
            nc[args[0]]+=len(args[-1])
    print('rejected',len(bad),bad[:15],nc)
    assert not bad
    assert len(terminal)==6
    print('zero-exposure placeholders',terminal)
    summary(allrows)
    print('authors listed inputs')
    summary([r for r in allrows if r['in_loader']])
    cols=['series','tree','generation','birth','x','y','id','parent','mom','xloss','yloss','xdeath','ydeath','xstatus','ystatus','admin_age','well','field','in_loader','source','source_row','source_col']
    with open('au565.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(allrows)
