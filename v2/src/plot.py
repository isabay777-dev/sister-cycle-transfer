"""Static companion to the machine-readable null and positive control tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np, pandas as pd
from pathlib import Path
def read(n):return pd.read_csv('results/'+n+'.tsv',sep='\t')
a=read('paired_transfer').set_index('method')
b=read('simulation').query("scenario=='dependent'").set_index('method')
c=read('coverage').query("scenario=='transfer' and analysis=='precision'").set_index('method')
names=['Observed pairs','Generation cutoff','Conditional mean','Independent draws','Maternal regression','Joint histogram','Shared latent class','Exposure weighting','Gaussian copula','Nearest donors','Extra Trees','Neural density','Censored EM','LFM 2.5','Qwen 3.5','DeepSeek R1 distill','Ministral 3','Gemma 4','Counts only']
assert len(c)==len(a)==len(b)==len(names)
ink='#11293c'; muted='#516777'; warm='#b84429'; teal='#117465'; grey='#9aadb7'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':ink})
fig=plt.figure(figsize=(13.2,9.6),facecolor='#ffffff')
def text(x,y,s,**kw):fig.text(x,y,s,**kw)
text(.04,.95,'BIOAI 11    /    SIMULATION CHECKS                                   2,000 movies per comparison     •     48 h cut',fontsize=10,weight='bold',color=teal)
text(.04,.897,'A learned sister correlation can survive a change of population',fontsize=21,weight='bold')
text(.04,.86,'Each row shows the mean symmetric rank correlation after completion. Each tick on the horizontal axes is 0.1.',fontsize=11,color=muted)
axes=[fig.add_axes([left,.136,width,.642]) for left,width in [(.040,.207),(.253,.302),(.567,.115),(.706,.251)]]
labels,z,rate,p=axes
y=np.arange(19)+np.repeat([0,.6,1.2,1.8],[7,6,5,1])
for ax in axes:
    ax.set_ylim(y[-1]+.72,-.78)
    ax.set_yticks([])
    ax.tick_params(length=0,pad=7)
    for spine in ax.spines.values():spine.set_visible(False)
    for k in range(19):
        if k%2==0:ax.axhspan(y[k]-.47,y[k]+.47,color='#f2f6f7',zorder=-3)
    for k in [7,13,18]:
        ax.axhline(y[k]-.8,lw=.85,color='#c3d3da',zorder=-2)
for ax,title in zip(axes,['Method','Independent sisters','False exclusions','Dependent sisters']):
    ax.set_title(title,loc='left',fontsize=12,fontweight='bold',pad=22)
for ax,subtitle in zip(axes,['Original • added • language • count','○  Independent training     ●  Dependent training','95% interval misses 0','Dependent training    •    true ρ = 0.632']):
    ax.text(0,1.01,subtitle,fontsize=8.2,color=muted,transform=ax.transAxes)
labels.set_xlim(0,1);labels.set_xticks([])
rate.set_xlim(0,1);rate.set_xticks([])
z.set_xlim(-.048,.446);p.set_xlim(.24,.745)
z.set_xticks([0,.1,.2,.3,.4]); p.set_xticks([.3,.4,.5,.6,.7])
for ax in (z,p):
    ax.grid(axis='x',color='#e1e8ec',lw=.7,zorder=-2)
    ax.xaxis.set_major_formatter(mt.FormatStrFormatter('%.1f'))
z.axvline(0,c=teal,ls='--',lw=1.3,zorder=0)
p.axvline(b.population.iloc[0],c=teal,ls='--',lw=1.3,zorder=0)
for k,m in enumerate(a.index):
    row=y[k]
    labels.text(.015,row,names[k],va='center',weight='bold' if m=='Joint' else 'normal')
    u=a.loc[m,'iid'];v=a.loc[m,'transfer'];w=b.loc[m,'mean'];r=c.loc[m,'exclusion_rate']
    z.plot([u,v],[row,row],lw=2,c=grey,zorder=2)
    z.scatter([u],[row],s=38,c='white',edgecolors='#566f80',zorder=3)
    z.scatter([v],[row],s=19,c=warm,zorder=4)
    z.text(max(max(u,v),0)+.012,row,f'{v:.3f}',ha='left',va='center',color=warm,fontsize=9.2)
    rate.barh(row,r*.61,height=.33,color=warm if r>.10 else teal)
    rate.text(.985,row,f'{r:.2%}',ha='right',va='center',fontsize=9.5)
    p.scatter([w],[row],s=24,c=teal,zorder=4)
    p.text(w-.013 if .49<w<.64 else w+.013,row,f'{w:.3f}',ha='right' if .49<w<.64 else 'left',va='center',fontsize=9.2)
text(.04,.074,'The null movies are identical across training regimes. The exclusion column uses dependent training and the expanded interval check.',fontsize=10,color=ink)
text(.04,.050,'Each interval resamples 24 founder trees and conditions on the fit and completed draws. Language controls score letter choices from training frequencies.',fontsize=9.4,color=muted)
text(.04,.026,'The last row uses the same coarse histogram without a language model. Positive-control movies are separate. See results/coverage.tsv for all denominators.',fontsize=9.4,color=muted)
fig.savefig('results/comparison.png',dpi=150)
fig.savefig('results/comparison.pdf',metadata={'CreationDate':None})
fig.savefig('audit/preview.png',dpi=88)
