"""Reconcile TT split IDs with per-frame detections and endpoint fields before release."""
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd,sys
from bozek_index import flow,index

def run(pilot=False):
    table=pd.read_csv('tt_pilot_cells.csv' if pilot else 'tt_cells.csv')
    pairs=pd.read_csv('tt_index.csv')
    if pilot:pairs=pairs[pairs.video_id.isin(table.video_id)]
    assert not table.duplicated(['video_id','cell']).any()
    byid={(t.video_id,t.cell):t for t in table.itertuples()}
    evidence=defaultdict(set)
    for r in table.itertuples():
        if pd.notna(r.p):evidence[r.video_id,int(r.p)].add(r.cell)
    errors=[];output=[]
    for q in pairs.to_dict('records'):
        seq=q['video_id'];mother=q['mother_cell'];f=q['frame']
        local=set()
        def check(cell,key):
            t=byid.get((seq,cell))
            if t is None:
                local.add(key+'_absent')
                return
            if t.changed or t.duplicated or t.gaps:local.add(key+'_temporal_conflict')
            if pd.isna(t.last_live):local.add(key+'_no_live')
            if pd.notna(t.death):
                if (pd.notna(t.div) or t.death!=t.last_live+1 or (pd.notna(t.first_dead) and t.first_dead!=t.death) or
                    t.death<=t.first or t.death>234):
                    local.add(key+'_death_conflict')
            elif pd.notna(t.first_dead):local.add(key+'_death_undated')
            return t
        m=check(mother,'mother')
        if m is not None:
            if m.last!=f-1 or m.div!=f-1 or pd.notna(m.death):local.add('division_clock')
            if (q['g']==2)!=pd.isna(m.p):local.add('ancestor_mismatch')
        if evidence[seq,mother]!={q['xcell'],q['ycell']}:local.add('children_disagree')
        for side in ('x','y'):
            cell=q[side+'cell']
            t=check(cell,'child')
            if t is None:continue
            if t.p!=mother:local.add('wrong_parent')
            if t.first!=f:local.add('appearance_not_at_split')
            if pd.notna(q[side]):
                if t.div!=f+q[side]*2-1 or t.last!=t.div:local.add('next_split_clock')
            elif pd.notna(t.div) or evidence[seq,cell]:
                local.add('missing_next_split')
            elif pd.notna(t.death):
                q[side+'status']='death'
                q[side+'death']=(t.death-f)/2
            elif t.last<234:
                q[side+'status']='unresolved'
                q[side+'loss']=(t.last+1-f)/2
            else:q[side+'status']='last_frame'
        q['clock_min']=30
        q['source']='FRL01-006526608/annotations.json'
        for trouble in sorted(local):
            errors.append(dict(tree=q['tree'],id=q['id'],issue=trouble))
        output.append(q)
    affected={q['tree'] for q in errors}
    out=pd.DataFrame(output)
    final=out[~out.tree.isin(affected)].copy()
    assert final.id.is_unique and final.parent.dropna().isin(final.id).all()
    assert final.loc[final.g==2,'mom'].isna().all()
    assert final.loc[final.g>2,'mom'].gt(0).all()
    key=final.set_index('id')
    for side in ('x','y'):
        durations=final[[side,side+'loss',side+'death']]
        assert (durations.notna().sum(axis=1)==(final[side+'status']!='last_frame').astype(int)).all()
        assert durations.stack().gt(0).all()
        assert final[side+'id'].isin(final.id).eq(final[side].notna()).all()
        yes=final[side].notna()
        assert np.array_equal(final.loc[yes,side+'id'].map(key.mom),final.loc[yes,side])
        assert np.array_equal(final.loc[yes,side+'id'].map(key.parent),final.loc[yes,'id'])
        assert np.array_equal(final.loc[yes,side+'id'].map(key.birth),final.loc[yes,'birth']+final.loc[yes,side])
        assert (durations.sum(axis=1)+final.birth<=92.5).all()
    print('Included',len(final),'Rejected',len(out)-len(final),'Rejected trees',len(affected))
    diag=pd.DataFrame(errors,columns=['tree','id','issue'])
    print(diag.issue.value_counts().to_dict())
    print(pd.concat([final.xstatus,final.ystatus]).value_counts().to_dict())
    for_flow=final[(final.g>=2)&(final.g<=5)]
    print(flow(for_flow).to_string(index=False))
    if pilot:return
    final.to_csv('tt_u2os_hours.csv',index=False)
    diag.to_csv('tt_cell_conflicts.tsv',sep='\t',index=False)
    a=pd.read_csv('tt_index_audit.tsv',sep='\t')
    a['observed_tracks']=a.video_id.map(table.groupby('video_id').size()).fillna(0).astype(int)
    a['retained_after_cell_qa']=a.video_id.map(final.groupby('video_id').size()).fillna(0).astype(int)
    a['roots_after_cell_qa']=a.video_id.map(final.groupby('video_id').tree.nunique()).fillna(0).astype(int)
    a.to_csv('tt_audit.tsv',sep='\t',index=False)
    flow(final).to_csv('tt_flow_all.tsv',sep='\t',index=False)
    flow(for_flow).to_csv('tt_flow_g2g5.tsv',sep='\t',index=False)
    pd.crosstab(final.series,pd.Series(final.xstatus,name='x')).add(
        pd.crosstab(final.series,pd.Series(final.ystatus,name='y')),fill_value=0).to_csv('tt_endpoints.tsv',sep='\t')
if __name__=='__main__':run('--pilot' in sys.argv)
