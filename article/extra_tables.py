"""Table 2 and S9 from the nine exact-margin comparisons."""
from pathlib import Path
import pandas as pd
import sys,csv
def extra(path):
    d=pd.read_csv(path,sep='\t').set_index('series')
    keys=['AU00601','AU00701','AU00801','LFCT_MCF10A_20']+['TT_'+i for i in ('Control','Low','Medium','UnknownA','UnknownB')]
    labels=['AU565 00601','AU565 00701','AU565 00801','MCF10A','Control','Low','Medium','Unknown A','Unknown B']
    rows=[];other=[]
    def num(t,n=3):
        if pd.isna(t):return '—'
        if abs(t)<.5*10**(-n):t=0
        return f'{t:.{n}f}'.replace('-','−')
    def pct(t):
        return '—' if pd.isna(t) else f'{100*t:.1f}%'
    for key,label in zip(keys,labels):
        a=d.loc[key]
        rows.append([label,f'{int(a.verified-a.visible):,}',f'{int(a.verified):,}',num(a['T']),num(a.V_joint),num(a.V_product),num(a.V_diff)])
        other.append([label,f'{int(a.hidden_cells):,}',pct(a.coverage90_joint),pct(a.coverage90_product),num(a.mae_h_joint,2),num(a.mae_h_product,2),num(a.V_diff_lo)+' to '+num(a.V_diff_hi)])
    return {'exact':['2','Dependence sensitivity on verified pairs at 48 hours',
        ['Series','New','Verified','Later T','Joint V','Product W','V − W'],[1.42,.67,.83,.82,.82,1.07,.87],rows,
        'New counts verified pairs with at least one division hidden at the cutoff. All coefficients in this table use the full verified set. Control through Unknown B are U-2 OS groups. W uses the exact bin margins of the joint table. Differences use unrounded estimates. Table S9 gives paired intervals.'],
        'calibration':['S9','Individual prediction accuracy and paired correlation contrasts',
        ['Series','Hidden','J cover','W cover','J MAE','W MAE','Limits for V − W'],[1.23,.68,.8,.8,.67,.67,1.65],other,
        'Hidden counts individual division times missing at the cutoff in verified pairs. J and W denote joint and exact-margin product completion. Cover is the fraction in the central 90% of 64 draws. MAE is the mean absolute error of the predicted mean in hours. The last column gives conditional 95% limits from 999 paired cluster resamples for the contrast in Table 2. Dashes indicate no hidden divisions.']}
if __name__=='__main__':
    source,dest=map(Path,sys.argv[1:])
    dest.mkdir(exist_ok=True,parents=True)
    for n,desc,h,widths,r,note in extra(source).values():
        with open(dest/('Table'+n+'.tsv'),'w') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(h);w.writerows(r)
