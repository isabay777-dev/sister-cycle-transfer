"""Original data graphics. Use article.py displays from the repository root."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path
import pandas as pd, numpy as np
from inputs import R as path, WINDOWS, OUT as out, NULLS, BATCHES
ink='#163949'; rust='#A44119'; gray='#57636A'; grid='#C8D0D4'; teal='#036F75'
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,
 'axes.edgecolor':gray,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.6,'xtick.major.width':.5,'ytick.major.width':.5,
 'axes.titlesize':10,'axes.titleweight':'bold','legend.fontsize':8.2,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42})
def save(f,k):
    for ext in ('eps','pdf','png'):
        f.savefig(out/(k+'.'+ext),dpi=600 if ext=='png' else 350,facecolor='white')
    print('Rendered',k)
    plt.close(f)
def simple(ax):
    ax.grid(axis='y',color=grid,linewidth=.45);ax.set_axisbelow(True)
    ax.tick_params(length=3,pad=3)
a=NULLS[['iid']].rename(columns={'iid':'estimate'})
b=NULLS[['transfer']].rename(columns={'transfer':'estimate'})
t=BATCHES
p=pd.read_csv(path/'probe.csv').query("method=='Joint'")
fig,ax=plt.subplots(1,2,figsize=(6.42,2.82),gridspec_kw={'width_ratios':[1.24,1]})
fig.subplots_adjust(left=.103,bottom=.203,right=.975,top=.79,wspace=.37)
xx=np.arange(-.32,.665,.02)
for val,color,linetype,label in [(a.estimate,ink,'-','Independent'),(b.estimate,rust,'--','Dependent')]:
    ax[0].hist(val,bins=xx,histtype='step',lw=1.35,color=color,ls=linetype,label=label)
ax[0].set(xlim=(-.23,.55),ylim=(0,345),xticks=[-.2,0,.2,.4],xlabel='Estimated rank correlation',ylabel='Movies')
ax[0].axvline(0,color=gray,ls=':',lw=.8)
ax[0].set_title('a   Same 2,000 test movies',loc='left',pad=14)
ax[0].legend(loc='upper center',ncol=2,bbox_to_anchor=(.5,1.08),handlelength=1.45,columnspacing=.8,handletextpad=.4)
for j,k in enumerate(['independent_fit','dependent_fit','shuffled_fit']):
    y=t[k];x=np.arange(len(y))*.61803398875%1
    ax[1].scatter(j+(x-.5)*.40,y,facecolors='white',edgecolors=[ink,rust,ink][j],s=7,lw=.52)
    ax[1].plot([j-.28,j+.28],[y.mean()]*2,color='black',lw=1.28)
ax[1].set_title('b   Fresh training samples',loc='left',pad=14)
ax[1].axhline(0,color=gray,ls=':',lw=.75,zorder=-1)
ax[1].set(ylim=(-.065,.39),xlim=(-.53,2.58),xticks=[0,1,2],xticklabels=['Indep.','Dep.','Re-paired'],yticks=[0,.1,.2,.3],xlabel='Training pairs',ylabel='Mean correlation')
for z in ax:simple(z)
save(fig,'Fig1')
fig,ax=plt.subplots(1,2,figsize=(6.42,2.80))
fig.subplots_adjust(left=.101,bottom=.191,right=.972,top=.842,wspace=.39)
ax[0].set_title('a   Time available at the cut',loc='left',pad=9)
ax[0].plot(p.H,100*p.both_hidden,marker='D',ms=4,color=ink,lw=1.4)
ax[0].set(ylim=(0,71),yticks=[0,20,40,60],ylabel='Both cycles hidden (%)')
ax[1].set_title('b   Effect of training pairs',loc='left',pad=9)
for y,lab,col,mark,ls in [('paired','Original',rust,'o','-'),('shuffled','Re-paired',ink,'s','--')]:
    ax[1].plot(p.H,p[y],label=lab,marker=mark,color=col,lw=1.35,ls=ls,ms=4)
ax[1].set(ylim=(-.045,.398),ylabel='Mean correlation',yticks=[0,.1,.2,.3])
ax[1].legend(loc='center left',bbox_to_anchor=(.025,.35),handlelength=2)
for z in ax:
    simple(z);z.set(xlim=(28,84),xticks=[32,48,64,80],xlabel='Cutoff (h)')
save(fig,'Fig2')
tt=pd.read_csv(WINDOWS/'tt.csv').query('variant=="movie"')
au=pd.read_csv(WINDOWS/'mammal.csv').query('panel=="AU565" and variant=="main"')
lf=pd.read_csv(WINDOWS/'lfct.csv').query('variant=="movie"')
allq=pd.concat([au,lf,tt])
order=['AU00601','AU00701','AU00801','LFCT_MCF10A_20','TT_Control','TT_Low','TT_Medium','TT_UnknownA','TT_UnknownB']
o=allq.query('method=="Observed"').set_index('series').loc[order]
j=allq.query('method=="Joint"').set_index('series').loc[order]
assert len(o)==9
fig,ax=plt.subplots(figsize=(6.44,4.56))
fig.subplots_adjust(left=.239,right=.951,bottom=.138,top=.858)
y=np.arange(len(o))+np.r_[0,0,0,.38,np.repeat(.76,5)]
ax.set(ylim=(y[-1]+.62,-.75),xlim=(-.37,1.01),xticks=[-.3,0,.3,.6,.9],yticks=y,yticklabels=['AU565  00601','AU565  00701','AU565  00801','MCF10A','U-2 OS  Control','Low','Medium','Unknown A','Unknown B'],xlabel='Sister rank correlation')
ax.grid(axis='x',color=grid,lw=.45);ax.set_axisbelow(True)
ax.tick_params(axis='y',length=0,pad=5)
for t1 in [2.69,4.07]:ax.axhline(t1,color=grid,lw=.65)
ax.axvline(0,lw=.75,color=gray,ls=':')
ax.hlines(y-.12,o.target_lo,o.target_hi,color=gray,lw=1)
ax.plot(o.target,y-.12,'o',mec=ink,mfc=ink,label='Later target',ms=4.7)
ax.plot(o.estimate,y+.12,'s',mec=ink,mfc='white',mew=.95,label='Visible',ms=4.3)
ax.plot(j.estimate,y-.36,'^',mec=rust,mfc=rust,label='Joint, all candidates',ms=5)
ax.plot(j.matched,y+.36,'D',mec=teal,mfc='white',mew=1.0,label='Joint, verified only',ms=4.3)
ax.legend(loc='lower center',bbox_to_anchor=(.386,1.023),ncol=4,columnspacing=1.0,handlelength=1,handletextpad=.38,borderpad=.08)
save(fig,'Fig3')
fig,ax=plt.subplots(figsize=(6.42,2.62));fig.subplots_adjust(left=.282,right=.949,bottom=.23,top=.72)
fig.text(.026,.895,'The test sisters were independent in every movie',fontsize=12,weight='bold')
fig.text(.026,.793,'Only the training population changed. Each point averages the same 2,000 simulated movies.',fontsize=8.8)
for y1,q1,c in [(1,a,ink),(0,b,rust)]:
    v=q1.estimate
    ax.plot(np.quantile(v,[.025,.975]),[y1]*2,c=c,lw=1.4)
    ax.scatter(v.mean(),y1,color=c,s=35)
    ax.text(v.mean(),y1+.18,f'{v.mean():+.3f}',va='bottom',ha='center',color=c,weight='bold')
ax.axvline(0,lw=.8,ls='--',c=gray,zorder=-1)
ax.set(xlim=(-.18,.5),ylim=(-.45,1.62),yticks=[0,1],yticklabels=['Dependent training','Independent training'],xlabel='Estimated rank correlation at 48 h',xticks=[-.1,0,.1,.2,.3,.4,.5])
ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
fig.text(.03,.028,'Lines span the middle 95% of movie estimates. Matplotlib code assisted by OpenAI Codex.',fontsize=8,color=gray)
save(fig,'GraphicalAbstract')
