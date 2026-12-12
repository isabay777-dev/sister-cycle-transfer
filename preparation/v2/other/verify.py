"""Independent source-to-pair audit using exact integer tick arithmetic and prefix sums.
No model fitting. The expression trace values are touched only for aggregate integrity checks.
"""
from collections import Counter, defaultdict
from contextlib import ExitStack
from csv import DictReader, DictWriter
from pathlib import Path
from itertools import groupby
from io import StringIO
from zipfile import ZipFile
from hashlib import sha256

P=Path(__file__).resolve().parent
with (P/'trees.tsv').open() as f:
    trees={r['tree']:r for r in DictReader(f,delimiter='\t')}
assert len(trees)==1352
qc=defaultdict(Counter)
totals=Counter()
def clock(q):
    f=float(q)
    n=round(4*f/5)
    assert f>0 and n*1.25==f
    return n
def tab(name,rows):
    rows=list(rows)
    with (P/name).open('w') as f:
        w=DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
with ExitStack() as files:
    zips={}
    for m in DictReader(files.enter_context((P/'manifest.tsv').open()),delimiter='\t'):
        path=P/m['file']
        assert sha256(path.read_bytes()).hexdigest()==m['sha256']
        archive=files.enter_context(ZipFile(path))
        for entry in archive.namelist():
            assert entry not in zips
            zips[entry]=archive
    seen=set()
    out=[]
    rows=DictReader(files.enter_context((P/'pairs.csv').open()))
    for tree,portion in groupby(rows,lambda r:r['tree']):
        assert tree not in seen
        seen.add(tree)
        meta=trees[tree]
        raw=zips[meta['source']].read(meta['source'])
        assert sha256(raw).hexdigest()==meta['sha256']
        lengths={}
        observed=0
        for row in DictReader(StringIO(raw.decode('ascii')),delimiter='\t'):
            observed+=1
            key=row['cell_name']
            if not key.startswith('AB'):continue
            assert key not in lengths
            vals=[int(x) for x in row['time_point_expression'].split(',')]
            n=len(vals)
            assert n>0
            lengths[key]=n
            qc_here=qc[meta['series']]
            qc_here['AB_cells']+=1
            qc_here['ticks']+=n
            qc_here['mean_mismatch_gt_0.5']+=int(abs(n*int(row['average_expression'])-sum(vals))*2>n)
            qc_here['eligible_3']+=int(n>=3)
            qc_here['same_start_3']+=int(n>=3 and len(set(vals[:3]))==1)
            qc_here['same_end_3']+=int(n>=3 and len(set(vals[-3:]))==1)
            qc_here['same_end_5']+=int(n>=5 and len(set(vals[-5:]))==1)
            qc_here['zero_end_3']+=int(n>=3 and vals[-3:]==[0,0,0])
            qc_here['same_all_len_3_or_more']+=int(n>=3 and min(vals)==max(vals))
        assert int(meta['raw_cells'])==observed and int(meta['ab_cells'])==len(lengths)
        assert int(meta['ab_recorded'])==int('AB' in lengths)
        roots=['ABa','ABp']
        zero=min(lengths[x] for x in roots)
        assert int(meta['t0_tick'])==zero
        childsets=defaultdict(set)
        for k in lengths:
            if len(k)>=4:
                childsets[k[:-1]].add(k[-1])
        valid={k for k,s in childsets.items() if s in ({'a','p'},{'l','r'},{'d','v'})}
        visited={k for k in lengths if len(k)>=3 and all(k[:j] in valid for j in range(3,len(k)))}
        assert len(lengths)-len(visited)-int('AB' in lengths)==int(meta['orphaned_ab_cells'])
        assert len(childsets)-len(valid)==int(meta['invalid_splits'])
        expected=visited & valid
        terminal=visited-valid
        assert len(terminal)==len(expected)+2
        def end(k):return sum(lengths[k[:i+1]] for i in range(2,len(k)))-zero
        hist=Counter(end(k) for k in terminal)
        mode=clock(meta['modal_end'])
        assert hist[mode]==max(hist.values())==int(meta['modal_end_n'])
        assert sum(hist[x] for x in [mode-1,mode,mode+1])==int(meta['within_tick_n'])
        complete=0
        for pair in portion:
            k=pair['id']
            assert k in expected
            expected.remove(k)
            assert all(pair[t]==meta[t] for t in ('series','source_group','condition','marker','ab_recorded'))
            assert len(k)-1==int(pair['g']) and end(k)*1.25==float(pair['birth'])
            if k in roots:
                assert pair['mom']==pair['parent']==''
            else:
                assert pair['parent']==k[:-1] and clock(pair['mom'])==lengths[k]
            assert [pair['x_id'],pair['y_id']]==[k+s for s in sorted(childsets[k])]
            for tag in ('x','y'):
                child=pair[tag+'_id']
                assert pair[tag+'death']==''
                assert bool(pair[tag])==(child in valid)
                assert bool(pair[tag+'loss'])==(child in terminal)
                assert clock(pair[tag] or pair[tag+'loss'])==lengths[child]==end(child)-end(k)
            complete+=int(bool(pair['x'] and pair['y']))
            totals['pairs']+=1
        assert not expected and complete==int(meta['complete'])
        totals['complete']+=complete
        totals['unresolved_nodes']+=len(terminal)
        totals['excluded_AB_descendants']+=int(meta['orphaned_ab_cells'])
        totals['modal_ties']+=int(sum(v==hist[mode] for v in hist.values())>1)
        totals['all_endpoints_equal']+=int(len(hist)==1)
        totals['over_80pct_within_tick']+=int(int(meta['within_tick_n'])/len(terminal)>=0.8)
        eligible=int('AB' in lengths and not int(meta['invalid_splits']) and not int(meta['malformed']) and int(meta['within_tick_n'])/len(terminal)>=0.8)
        out.append(dict(tree=tree,series=meta['series'],source_group=meta['source_group'],
            terminal_ticks_distinct=len(hist),mode_ties=sum(v==hist[mode] for v in hist.values()),
            **{f'strict_H{h}':int(eligible and mode*1.25>=h+60) for h in (60,75,90)}))
    assert seen==set(trees)
    print('PASS prefix paths, support, durations, outputs, terminal modes, embryos',len(seen),dict(totals))
    tab('trace_qc.tsv',(dict(series=s,**v) for s,v in sorted(qc.items())))
    tab('clock_qc.tsv',out)
    print('Trace audit',dict(sum(qc.values(),Counter())))
    print('Clock QC H60/75/90',[sum(i[f'strict_H{h}'] for i in out) for h in (60,75,90)])
