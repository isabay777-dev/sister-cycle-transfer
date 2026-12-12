"""Generate Table 1 and Tables S1–S8 with their descriptive notes."""
from inputs import REF, R, LIMIT, WINDOWS, OUT, E
import pandas as pd
import csv
def load(name):
    base=R
    if name=='prompt_sensitivity':base=REF
    if name=='errors' and E:base=WINDOWS
    return pd.read_csv(base/(name+'.tsv'),sep='\t')
def num(x,n=3):
    if pd.isna(x):return '—'
    if abs(x)<.5*10**(-n):x=0.
    return f'{x:.{n}f}'.replace('-','−')
def pct(x):return f'{x*100:.2f}%'
def sep(x):return f'{int(x):,}'
methods=['Observed','Generation','Mean','Independent','MotherAR','Joint','Shared','IPCW','Copula','Donors','Trees','Neural','CensoredEM','LFM','Qwen','DeepSeek','Ministral','Gemma','Counts8']
names=dict(zip(methods,['Visible pairs','Generation rule','Conditional mean','Independent draws','Maternal regression','Joint histogram','Shared classes','Exposure weights','Gaussian copula','Nearest donors','Extra Trees','Neural density','Censored joint fit','LFM 2.5','Qwen 3.5','DeepSeek R1 distill','Ministral 3','Gemma 4','Coarse counts']))
names['Independent']='Independent draws'
def records():
    t=load('simulation').set_index(['method','scenario'])
    c=load('coverage').set_index(['method','scenario','analysis'])
    a=load('paired_transfer').set_index('method')
    x=load('errors').set_index('method')
    y=load('prompt_sensitivity').query('panel=="main"').set_index('method')
    assert list(a.index)==methods
    q={}
    def add(k,number,description,headers,widths,rows,foot):
        assert round(sum(widths),2)==6.5 and all(len(r)==len(headers) for r in rows),k
        q[k]=[number,description,headers,widths,rows,foot]
    core=['Observed','Independent','Joint','IPCW','Copula','Neural']
    add('core','1','Estimated correlation and exclusion of zero in simulated movies',
        ['Estimator','Null, matched','Null, transfer','Zero excluded','Positive control'],[1.75,1.13,1.14,1.30,1.18],
        [[names[m],num(a.loc[m,'iid']),num(a.loc[m,'transfer']),pct(c.loc[(m,'transfer','precision'),'exclusion_rate']),num(t.loc[(m,'dependent'),'mean'])] for m in core],
        'Each mean uses 2,000 movies at 48 hours. The first two columns use identical independent tests. Training pairs were independent in the first and dependent in the second. Exclusion refers to conditional 95% intervals under transfer, expanded after the first 200 tests. The positive control uses dependent training and a population correlation of 0.632.')
    add('simulation','S1','Estimates on independent and positively associated test movies',
        ['Estimator','Matched','Transfer','Mean |ρ̂|','Error','Positive'],[1.90,.95,.93,.95,.84,.93],
        [[names[m],num(a.loc[m,'iid']),num(a.loc[m,'transfer']),num(t.loc[(m,'transfer'),'mean_abs']),num(t.loc[(m,'transfer'),'mae']),num(t.loc[(m,'dependent'),'mean'])] for m in methods],
        'The first two columns are mean estimates on identical independent tests, after independent and dependent training, respectively. The next two summarize transfer, first the mean absolute estimate and then the mean absolute error against the realized later coefficient. The positive-control population value is 0.632. Each condition uses 2,000 movies.')
    add('coverage','S2','Missed population values and mean interval widths',
        ['Estimator','Null n₁','Null n₂','Null width','Positive n₂','Pos. width'],[1.87,.84,.84,.98,1.00,.97],
        [[names[m],str(int(c.loc[(m,'transfer','primary'),'excluded'])),sep(c.loc[(m,'transfer','precision'),'excluded']),num(c.loc[(m,'transfer','precision'),'width']),sep(c.loc[(m,'dependent','precision'),'excluded']),num(c.loc[(m,'dependent','precision'),'width'])] for m in methods],
        'Counts in n₁ use the first 200 intervals. Counts in n₂ and mean widths use the expanded 2,000 intervals per condition. Both columns of null counts use transfer from dependent training. Positive counts are intervals missing 0.632. All 2,000 intervals per arm were finite. These are conditional intervals with fixed training and completed draws.')
    g=pd.read_csv(R/'probe.csv').query('method=="Joint"')
    add('probe','S3','Training-pair contrast by cutoff in independent movies',
        ['Cut (h)','Both hidden','Original','Re-paired','Change','Range by fit'],[.75,1.08,1.00,1.06,.91,1.70],
        [[str(j.H),f'{j.both_hidden:.1%}',num(j.paired),num(j.shuffled),num(j.diff),num(j.minimum)+' to '+num(j.maximum)] for j in g.itertuples()],
        'The contrast subtracts the estimate from the re-paired fit from the estimate using the original training pairs. Ranges describe four training samples, each applied to 100 independent movies.')
    l=pd.read_csv(LIMIT,sep='\t').query('grid_hours==0.005').set_index('training')
    add('limit','S4','Contributions to pooled population correlation on the independent test law',
        ['Rule and training','Between ages','Within ages','Total'],[2.70,1.35,1.28,1.17],
        [[n,num(l.loc[m,'between_age'],6),num(l.loc[m,'within_age'],6),num(l.loc[m,'rho'],6)] for m,n in [('Observed','Visible pairs'),('Joint_iid','Joint, independent'),('Joint_dependent','Joint, dependent'),('Independent_dependent','Independent draws, dependent')]],
        'The grid step is 0.005 hours. Each rule uses its own pooled marginal ranks. Contributions are rounded independently. The final row uses the product of the marginal from the dependent training sample.')
    d=pd.concat([pd.read_csv(WINDOWS/(src+'.csv')) for src in ('mammal','tt','lfct')])
    o=d.query('variant=="main" and H==48 and method=="Observed"').set_index(['panel','series'])
    groups=[('AU565','AU00601','AU565 00601'),('AU565','AU00701','AU565 00701'),('AU565','AU00801','AU565 00801'),('lfct','LFCT_MCF10A_20','MCF10A')]+[('tt','TT_'+n,n.replace('Unknown','Unknown ')) for n in ['Control','Low','Medium','UnknownA','UnknownB']]
    add('cohort','S5','Records at 48 hours for the nine series in Fig. 3',
        ['Series','Candidates','Visible','Verified','Founders','Later ρ'],[1.51,1.13,.92,.95,1.04,.95],
        [[label]+[sep(o.loc[(k,s),col]) for col in ['candidates','visible','verified','roots']]+[num(o.loc[(k,s),'target'])] for k,s,label in groups],
        'Founders contributed at least one verified pair. Control through Unknown B refer to U-2 OS. In order these five groups contributed verified outcomes in 6, 27, 18, 77 and 71 movies.')
    add('empirical','S6','Mean absolute error against later observations by study panel',
        ['Estimator','Development','Shift','AU565','CpG','MCF10A'],[1.89,1.23,.79,.85,.74,1.0],
        [[names[m]]+[num(x.loc[m,k]) for k in ['development','shift','AU565','CpG','LFCT_MCF10A_20']] for m in methods],
        'Each series has equal weight after averaging its cuts. There are 9 development, 12 condition-shift, 3 AU565, 6 mouse B-cell and 1 MCF10A windows. The generation rule was supported in 8, 9, 0, 2 and 0 windows, respectively. A dash means that a complete panel score is unavailable.')
    add('transfer','S7','Absolute error in U-2 OS series with adequate later support',
        ['Estimator','Control','Low','Medium','Unknown A','Unknown B'],[1.81,.83,.72,.95,1.10,1.09],
        [[names[m]]+[num(x.loc[m,k]) for k in ['TT_Control','TT_Low','TT_Medium','TT_UnknownA','TT_UnknownB']] for m in methods],
        'Each column is one 48-hour window. The generation rule failed its minimum support requirement in all five. Unlabelled blocks cannot be interpreted as controls. The rows use each method’s operational cohort.')
    add('language','S8','Sensitivity to the assignment of letter labels',
        ['Local checkpoint','Parameters','Distance','Null mean','Positive'],[2.58,1.02,.92,1.00,.98],
        [[lbl,size,num(y.loc[m,'tv_nonempty']),num(a.loc[m,'transfer']),num(t.loc[(m,'dependent'),'mean'])] for m,lbl,size in [('LFM','LFM2.5 Instruct','1.2B'),('Qwen','Qwen3.5','4B'),('DeepSeek','DeepSeek-R1-Distill-Qwen','7B'),('Ministral','Ministral 3 Instruct 2512','8B'),('Gemma','Gemma 4 IT','12B')]],
        'All models used Q4_K_M quantization. Distance is mean total variation between the two probability vectors after reversing the labels back, over 47 nonempty row positions. A value of 1 indicates disjoint distributions. Null means use dependent training. B denotes billions of parameters.')
    return q
tab=records()
(OUT/'tables.txt').write_text('\n\n'.join(v[0]+' '+v[1]+'\n'+'\t'.join(v[2])+'\n'+'\n'.join('\t'.join(row) for row in v[4]) for v in tab.values()))

with (OUT/'table_notes.md').open('w',encoding='utf-8') as f:
    for number,description,headers,widths,rows,foot in tab.values():
        with (OUT/('Table_'+number+'.tsv')).open('w',encoding='utf-8',newline='') as g:
            writer=csv.writer(g,delimiter='\t',lineterminator='\n')
            writer.writerow(headers)
            writer.writerows(rows)
        f.write(f'## Table {number}   {description}\n\n{foot}\n\n')
expected=(REF/'article/tables.txt').read_text(encoding='utf-8')
if expected!=(OUT/'tables.txt').read_text(encoding='utf-8'):
    raise ValueError('Difference from reference after display rounding. See tables.txt.')
print('PASS Table 1 and Tables S1 to S8')
