from collections import Counter,defaultdict
from pathlib import Path
import csv,re,json,hashlib,openpyxl
from openpyxl import load_workbook
def grids(p):
 t=list(load_workbook(p,read_only=True,data_only=True)['R'].values)
 if list(t[0][1:18])!=['Transition','Death','Division']*5+['Lineage Size','exp_time']:print('header',p,t[0][:18])
 assert [i for i,row in enumerate(t) if row[0] is not None]==[9+18*i for i in range(25)]
 endpoint=t[1][17]
 for n in range(25):
  root=9+18*n
  assert t[root][0]==n+1
  nodes={}
  for g in range(1,6):
   for j in range(2**(g-1)):
    r=root-8+(2*j+1)*8//(2**(g-1))
    c=1+(g-1)*3
    a,d,v=t[r][c:c+3]
    if all(vv is None for vv in (a,d,v)):continue
    k=2**(g-1)+j
    nodes[k]=(a,d,v,r+1,c+1)
   if g>1 and sum(1 for a in t[root-8:root+8] if any(x is not None for x in a[c:c+3]))!=sum(1 for k in nodes if k.bit_length()==g):print('offgrid',p,n)
  yield n+1,endpoint,nodes
if __name__=='__main__':
 counts=Counter(); examples=defaultdict(list)
 for p in sorted(Path('raw').glob('AU*.xlsx')):
  for n,ep,nodes in grids(p):
   for k,(a,d,v,_,_) in nodes.items():
    if k>1 and k//2 not in nodes:
     counts['missing parent']+=1;continue
    b=nodes[k//2][2] if k>1 else 0
    children=(2*k in nodes,2*k+1 in nodes)
    reason=''
    if b==ep:reason='placeholder'
    elif b is None:reason='daughter death'
    elif a is None: reason='missing a'
    elif (d is None)==(v is None):reason='event missing or double'
    elif not b<=a<=(d or v)<=ep or b>=(d or v): reason='time'
    elif children!=((v is not None and v<ep),)*2:reason='split'
    else: reason='death' if d else 'division' if v<ep else 'administrative'
    counts[reason]+=1
    if len(examples[reason])<6:examples[reason].append([p.name,n,ep,k,b,a,d,v,children])
 print(counts)
 for reason,bad in examples.items():print(reason,bad)
