"""Founder multiplicity-weighted midrank correlation and common evaluation."""
import numpy as np, pandas as pd, time
from models import *

def weights(groups,B,rng):
    u,idx=np.unique(groups,return_inverse=True)
    return np.vstack((np.ones(len(idx),int),rng.multinomial(len(u),np.ones(len(u))/len(u),size=B)[:,idx]))

def ranks(Y,W,minimum=5):
    """Rows in W are bootstrap multiplicities including the unit-weight point sample."""
    good=np.isfinite(Y[0]).all(1)
    if good.sum()<minimum:return np.full((len(Y),len(W)),np.nan)
    Y=Y[:,good]; W=W[:,good].astype(float)
    assert np.isfinite(Y).all()
    n=W.sum(1)
    output=[]
    for pair in Y:
        z=pair.ravel()
        order=np.argsort(z)
        first=np.r_[0,np.flatnonzero(np.diff(z[order]))+1]
        ix=np.empty(len(z),int)
        ix[order]=np.cumsum(np.isin(np.arange(len(z)),first))-1
        # Collapse equal times, then assign the same centered rank to all copies.
        mass=np.add.reduceat(W[:,order//2],first,axis=1)
        mid=mass.cumsum(1)-.5*mass-n[:,None]
        x=mid[:,ix[::2]];y=mid[:,ix[1::2]]
        den=(W*(x*x+y*y)).sum(1)
        num=2*(W*x*y).sum(1)
        output.append(np.divide(num,den,out=np.full(len(W),np.nan),where=(den>0)&(n>=minimum)))
    return np.array(output)

def bounds(y):
    a=y[np.isfinite(y)]
    if not len(a):return np.nan,np.nan
    return np.quantile(a,[.025,.975])
def average(x):
    return np.mean(x) if len(x) else np.nan

def cousins(q):
    ix=[];iy=[]
    for (t,p),a in q.loc[q.g>2].groupby(['tree','parent']):
        if len(a)==2:
            i,j=a.index
            ix.extend([2*i,2*i,2*i+1,2*i+1])
            iy.extend([2*j,2*j+1,2*j,2*j+1])
    return ix,iy
def cousin_stat(Y,ix,iy):
    if not ix:return np.nan
    a=Y.reshape(len(Y),-1)
    z=np.stack([a[:,ix],a[:,iy]],axis=-1)
    return ranks(z,np.ones((1,len(ix)))).mean()

def evaluate(model,d,H,seed,M=64,B=999,cap=5,fast=False,random=False,field=False,tail=False):
    v,q=window(d,H,cap)
    truth=q[['x','y']].to_numpy(float)
    valid=(truth<=40).all(1)
    assert np.all(valid | ~np.isfinite(v.obs).all(1))
    rng=np.random.default_rng(seed)
    if random:
        n=(~np.isfinite(v.obs[valid])).sum()
        q=q[valid].reset_index(drop=True)
        truth=truth[valid]
        v=NS(obs=truth.copy(),age=np.zeros(len(q)),mom=np.full(len(q),np.nan),g=q.g.to_numpy(),G=5)
        v.obs.flat[rng.choice(v.obs.size,n,replace=False)]=np.nan
        valid=np.ones(len(q),bool)
        # Recompute the rule from random masks. This control has no biological clock.
        c=np.bincount(v.g,weights=np.isnan(v.obs).sum(1),minlength=6)
        v.G=np.where(c.cumsum()<=c.sum()*.05)[0][-1]
    w=weights(q.source if field else q.tree,B,rng)
    target=ranks(truth[None,valid],w[:,valid])[0]
    verified_trees=q.tree[valid].nunique()
    hidden=valid[:,None]&~np.isfinite(v.obs)
    tlo,thi=bounds(target[1:])
    if not fast:
        link=cousins(q)
        cousin_true=cousin_stat(np.where(valid[:,None],truth,np.nan)[None],*link)
    tab=[]
    for k,name in enumerate(NAMES):
        start=time.perf_counter()
        yh=complete(model,v,name,M,np.random.default_rng(seed+100+k))
        raw=ranks(yh,w)
        est=raw.mean(0)
        if k==0:base=est
        err=est-target
        change=abs(err)-abs(base-target)
        lo,hi=bounds(est[1:]); elo,ehi=bounds(err[1:]); dlo,dhi=bounds(change[1:])
        ok=np.isfinite(yh[0]).all(1)
        rec=dict(method=name,H=H,candidates=len(q),used=sum(ok),used_trees=q.tree[ok].nunique(),
                 verified=sum(valid),verified_trees=verified_trees,visible=sum(np.isfinite(v.obs).all(1)),
                 gen_limit=v.G,target=target[0],target_lo=tlo,target_hi=thi,estimate=est[0],lo=lo,hi=hi,
                 bias=err[0],bias_lo=elo,bias_hi=ehi,abs_error=abs(err[0]),delta_observed=change[0],
                 delta_lo=dlo,delta_hi=dhi,bootstrap_valid=sum(np.isfinite(est[1:])),draws=len(yh))
        if not fast:
            restricted=ranks(yh[:,valid],w[:1,valid]).mean()
            rec.update(verified_estimate=restricted,verified_bias=restricted-target[0],
                       half_gap=abs(raw[:M//2,0].mean()-raw[M//2:,0].mean()) if len(yh)>1 else 0,
                       cousin_target=cousin_true,cousin_estimate=cousin_stat(np.where(valid[None,:,None],yh,np.nan),*link),
                       candidate_cousin_links=len(link[0]),
                       verified_cousin_links=sum(valid[i//2] and valid[j//2] for i,j in zip(*link)),
                       used_cousin_links=sum(valid[i//2] and valid[j//2] and ok[i//2] and ok[j//2] for i,j in zip(*link)),hidden=sum(hidden.ravel()))
            if k>=2 and hidden.any():
                pred=yh[:,hidden]; real=truth[hidden]
                pl,ph=np.quantile(pred,[.05,.95],axis=0)
                rec.update(cell_mae=abs(pred.mean(0)-real).mean(),coverage90=((real>=pl)&(real<=ph)).mean(),width90=(ph-pl).mean())
            if tail and k==0:
                # Vary unverified, unfinished lifetimes only. Deliberate stress, not sharp bounds.
                for label,f in [('early',.02),('late',.98),('discordant',np.array([[.02,.98]]))]:
                    fake=np.where(np.isfinite(v.obs),v.obs,v.age[:,None]+(40-v.age[:,None])*f)
                    combined=np.where(valid[:,None],truth,fake)
                    rec['tail_'+label]=ranks(combined[None],w[:1])[0,0]
        rec['seconds']=time.perf_counter()-start
        tab.append(rec)
    return tab
