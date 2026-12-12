"""Deterministic AU565 plate and timestamp audit. No model features or associations."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,re,hashlib,zipfile
from openpyxl import load_workbook
from screen import grids
SRC=Path('../../alternative')
def write(name,records,cols=None,sep='\t'):
 with open(name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols or list(records[0]),delimiter=sep,lineterminator='\n')
  w.writeheader();w.writerows(records)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def meta(x,plate):
 batch,well,field,*_=x.stem.split('_')
 pos=next(i for i,a in enumerate(plate) if a[0]==batch)
 col=int(well[1])-1
 label=plate[pos+1][col].upper().replace('PALBLO','PALBO')
 raw=plate[pos+2+ord(well[0])-65][col]
 assert label in ('LAP','GEM','DOX','TAX','PALBO') and isinstance(raw,(float,int))
 prefix=re.sub('_V[0-9]+$','',x.stem)
 # See README. Duplicate conditional tags in the upstream loader are rejected.
 loader=int((label=='LAP' and x.stem!='AU00601_B6_3_V4') or (label=='GEM' and x.stem not in ['AU00601_C3_3_V4','AU00701_C3_3_V4']) or (label=='TAX' and raw==2 and field in ['1','2']) or (label=='PALBO' and raw==250))
 return batch,well,field,prefix,label,str(raw),loader
def validate(nodes,ep):
 assert nodes and 1 in nodes
 for k,(a,d,v,_,_) in nodes.items():
  assert k==1 or k//2 in nodes
  birth=0 if k==1 else nodes[k//2][2]
  assert birth is not None and ((d is None)!=(v is None))
  assert all(x is None or isinstance(x,(float,int)) and x==int(x) for x in [a,d,v])
  end=v if v is not None else d
  assert 0<=birth<end<=ep
  if a is None:
   assert k==1
  else:assert birth<=a<=end
  assert (2*k in nodes,2*k+1 in nodes)==(v is not None and v<ep,)*2
def main():
 sources=list(csv.DictReader(open('sources.tsv'),delimiter='\t'))
 assert len(sources)==99
 for s in sources:
  x=Path('raw')/s['file']
  assert x.stat().st_size==int(s['bytes']) and s['sha256']==sha(x) and s['publication_tree']=='unchanged'
 assert len({s['sha256'] for s in sources})==99
 old_files=list(csv.DictReader(open(SRC/'sources.tsv'),delimiter='\t'))
 assert not {s['sha256'] for s in sources}&{s['sha256'] for s in old_files}
 for r in old_files:
  if r['file']=='plates.xlsx' or r['file'].startswith('AU'):assert sha(SRC/r['file'])==r['sha256']
 plate=list(load_workbook(SRC/'plates.xlsx',data_only=True,read_only=True).active.values)
 rows=[]; files=[]; roots=[]; flags=[]; sheet_sig=set(); tree_sig=defaultdict(list)
 for x in sorted(list(Path('raw').glob('AU*.xlsx'))+list(SRC.glob('AU*.xlsx'))):
  batch,well,field,prefix,label,level,loader=meta(x,plate)
  control=level=='0'
  assert control==(x.parent==SRC)
  series=batch+'_'+label+'_'+level
  stage='V1 control' if control else 'conflicting treatment' if prefix.startswith('AU00602_D3_') else 'mapped treatment'
  signature=[]; nc=Counter()
  for n,ep,nodes in grids(x):
   assert 190<=ep<=193
   tree=prefix+f'_{n:02}'
   for k in list(nodes):
    if k>1 and nodes[k//2][2]==ep:
     assert nodes[k][:3]==(ep,None,ep)
     flags.append(dict(tree=tree,node=k,action='terminal placeholder removed',source=x.name))
     del nodes[k]
   validate(nodes,ep)
   t=tuple((k,*v[:3]) for k,v in sorted(nodes.items()))
   tree_sig[t].append(tree)
   signature.append(t)
   if stage!='mapped treatment':continue
   if nodes[1][0] is None:
    flags.append(dict(tree=tree,node=1,action='incomplete phase annotation, tree excluded',source=x.name))
    nc['excluded']+=1
    continue
   nc['accepted']+=1
   nc['cells']+=len(nodes)
   kroot='division' if 2 in nodes else 'death' if nodes[1][1] else 'administrative'
   nc[kroot]+=1
   roots.append(dict(series=series,tree=tree,source=x.name,endpoint_h=ep/2,root_outcome=kroot,cells=len(nodes)))
   for k,(a,d,v,r,c) in nodes.items():
    if 2*k not in nodes:continue
    birth=v/2
    ans=dict(series=series,tree=tree,g=k.bit_length()+1,birth=birth,id=tree+'_'+str(k),
          parent=tree+'_'+str(k//2) if k>1 else '',mom=birth-nodes[k//2][2]/2 if k>1 else '',
          admin_age=ep/2-birth,well=well,field=field,in_loader=loader,source=x.name,source_row=r,source_col=c+2)
    for tag,kid in zip('xy',(2*k,2*k+1)):
     at,death,div,_,_=nodes[kid]
     ans[tag]=div/2-birth if 2*kid in nodes else ''
     ans[tag+'death']=death/2-birth if death else ''
     ans[tag+'loss']=''
     ans[tag+'status']='division' if 2*kid in nodes else ('death' if death else 'administrative')
    rows.append(ans);nc['splits']+=1
  assert tuple(signature) not in sheet_sig
  sheet_sig.add(tuple(signature))
  files.append(dict(file=x.name,plate=batch,well=well,field=field,condition=label,level_as_recorded=level,series=series if not control else batch,action=stage,
      in_loader=loader if not control else '',hours=ep/2,rows=nc['splits'],trees=nc['accepted'],excluded_trees=nc['excluded'],cells=nc['cells']))
 assert len(files)==109 and len(sheet_sig)==109
 assert not [items for t,items in tree_sig.items() if len(t)>=5 and len(items)>1]
 assert len({r['id'] for r in rows})==len(rows)
 assert len({r['tree'] for r in roots})==len(roots)
 assert not {r['tree'] for r in rows}&{r['tree'] for r in csv.DictReader(open(SRC/'au565.csv'))}
 cols=['series','tree','g','birth','x','y','id','parent','mom','xloss','yloss','xdeath','ydeath','xstatus','ystatus','admin_age','well','field','in_loader','source','source_row','source_col']
 write('pairs.csv',rows,cols,',');write('roots.tsv',roots);write('quality_flags.tsv',flags);write('sheets.tsv',files)
 print('Sheet dispositions',Counter(f['action'] for f in files))
 print('Tree count',len(roots),'cells',sum(r['cells'] for r in roots),'splits',len(rows),'structured tree duplicates',0)
 print('Repeated short signature groups',Counter(len(k) for k,v in tree_sig.items() if len(v)>1))
 print('Root outcomes',Counter(r['root_outcome'] for r in roots))
 print('Daughter outcomes',Counter(r[t+'status'] for r in rows for t in 'xy'))
 print('Complete pairs',sum(bool(r['x'] and r['y']) for r in rows))
 for group in ['series','drug_level','plate','drug','all']:
  def key(r):
   p,d,l=r['series'].split('_')
   return {'series':r['series'],'drug_level':d+'_'+l,'drug':d,'plate':p,'all':'all'}[group]
  summary=[]
  for k in sorted({key(r) for r in roots}):
   u=[r for r in rows if key(r)==k]
   elig=[r for r in u if r['birth']<=48 and r['x'] and r['y'] and max(r['x'],r['y'])<=40]
   known=[r for r in elig if max(r['x'],r['y'])+r['birth']<=48]
   full=[r for r in u if r['x'] and r['y']]
   c=Counter(r[t+'status'] for r in u for t in 'xy')
   summary.append(dict(group=k,root_entries=sum(key(r)==k for r in roots),all_pairs=len(u),all_trees=len({r['tree'] for r in u}),complete=len(full),one_div=c['division']-2*len(full),deaths=c['death'],admin=c['administrative'],
        verified=len(elig),roots=len({r['tree'] for r in elig}),visible=len(known),visible_roots=len({r['tree'] for r in known}),age40_any_birth=len([r for r in full if max(r['x'],r['y'])<=40])))
  write('flow_'+group+'.tsv',summary)
 print('pairs.csv SHA256',sha(Path('pairs.csv')))
if __name__=='__main__':main()
