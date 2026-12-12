"""Exchangeable conditional completion. NumPy, no outside services."""
import numpy as np, pandas as pd, time
from statistics import NormalDist
from types import SimpleNamespace as NS
NAMES=('Observed','Generation','Mean','Independent','MotherAR','Joint','Shared')
EPS=1e-6
lo=np.arange(0,40,2.)
hi=lo+2
# Invert standard normal using a dense, monotone CDF table.
grid=np.linspace(-8,8,32001)
phi=np.array([NormalDist().cdf(x) for x in grid])

def window(d,H,cap=5):
    """Return entirely visible information and a separate outcome table."""
    d=d[d.birth<=H+EPS].sort_values(['tree','id']).reset_index(drop=True)
    y=d[['x','y']].to_numpy(float)
    loss=d[['xloss','yloss']].to_numpy(float)
    death=d[['xdeath','ydeath']].to_numpy(float)
    age=np.maximum(H-d.birth.to_numpy(),0)[:,None]
    seen=y<=age+EPS
    exit_=(death<=age+EPS)|(loss<=age+EPS)
    active=~seen&~exit_
    g=d.g.to_numpy(int)
    counts=np.bincount(g,weights=active.sum(1),minlength=cap+1)
    # Zero denominator means no active cells and no need to restrict.
    G=int(np.where(np.cumsum(counts)<=counts.sum()*.05)[0][-1])
    keep=(g<=cap)&~exit_.any(1)&~((active&(age>=40-EPS))|(seen&(y>40))).any(1)
    q=d.loc[keep].reset_index(drop=True)
    visible=NS(obs=np.where(seen,y,np.nan)[keep],age=age[keep,0],mom=q.mom.to_numpy(float),g=g[keep],G=G)
    return visible,q

def binof(y):
    return np.clip(np.ceil(np.nan_to_num(y,nan=1)/2-1e-9).astype(int)-1,0,20)

def fractional(a):
    return np.clip((hi-a[...,None])/2,0,1)

def survival_em(d):
    """Conditional independence given class. Censoring contributes survival mass."""
    y=d[['x','y']].to_numpy(float)
    a=d[['xloss','yloss']].to_numpy(float)
    ok=~d[['xdeath','ydeath']].notna().any(axis=1).to_numpy()&~(a<=0).any(1)
    y=y[ok]; a=a[ok]
    event=np.isfinite(y)&(y<=40)
    age=np.where(np.isfinite(y),40,np.minimum(40,np.nan_to_num(a,nan=40)))
    E=np.concatenate([fractional(age),np.ones((*age.shape,1))],axis=2)
    E[event]=np.eye(21)[binof(y[event])]
    p=np.exp(-.5*((np.arange(1,43,2)-np.array([12,19,28])[:,None])/5)**2)
    p/=p.sum(1,keepdims=True); w=np.ones(3)/3
    for _ in range(60):
        likelihood=E@p.T
        post=likelihood.prod(1)*w
        post/=post.sum(1,keepdims=True)
        w=(post.sum(0)+.1)/(len(y)+.3)
        counts=p*((post[:,None,:]/likelihood).reshape(-1,3).T@E.reshape(-1,21))+.1
        p=counts/counts.sum(1,keepdims=True)
    return w,p

def fit(d):
    d=d[(d.g<=5)&(d.birth<=72+EPS)].copy()
    t=time.perf_counter()
    q=d[d[['x','y']].le(40).all(axis=1)]
    y=q[['x','y']].to_numpy(float)
    assert len(q)>=10 and (y>0).all()
    bins=binof(y)
    m=np.bincount(bins.ravel(),minlength=20)+.1
    m=m/m.sum()
    joint=np.bincount(bins[:,0]*20+bins[:,1],minlength=400).reshape(20,20)
    joint=.9*(joint+joint.T)/(2*len(q))+.1*np.outer(m,m)
    mother=np.log(q.mom.to_numpy(float))
    center=np.nanmean(mother)
    x=np.column_stack([np.ones(len(q)),np.nan_to_num(mother-center)])
    beta=np.linalg.lstsq(x,np.log(y).mean(axis=1),rcond=None)[0]
    sigma=np.sqrt(np.mean((np.log(y)-(x@beta)[:,None])**2))
    assert sigma>0
    w,p=survival_em(d)
    shared=(p[:,:20].T*w)@p[:,:20]
    return NS(m=m,joint=joint,beta=beta,center=center,sigma=sigma,w=w,p=p,shared=shared/shared.sum(),
              train_rows=len(d),train_verified=len(q),seconds=time.perf_counter()-t)

def pick(weights,u):
    # Rows are probability vectors. u has shape draws x cases.
    assert np.all(weights.sum(1)>0)
    c=weights.cumsum(1)
    c/=c[:,-1:]
    offsets=np.arange(len(c))*2.
    return (np.searchsorted((c+offsets[:,None]).ravel(),np.minimum(u+offsets,np.nextafter(offsets+1,offsets)),side='right')%c.shape[1])

def complete(model,v,method,M,rng):
    """IDs never enter the routine. Canonicalize single observed outcomes to first column."""
    raw=v.obs; a=v.age
    if method in NAMES[:2]:
        valid=np.isfinite(raw).all(1)
        if method=='Generation':valid &= v.g<=v.G
        return np.where(valid[:,None],raw,np.nan)[None,:,:]
    reverse=np.isnan(raw[:,0]) & np.isfinite(raw[:,1])
    y=raw.copy(); y[reverse]=y[reverse,::-1]
    known=np.isfinite(y)
    if method=='Mean':
        m=fractional(a)*model.m
        lower=np.maximum(a[:,None],lo)
        pred=(m*((lower+hi)*.5)).sum(1)/np.maximum(m.sum(1),1e-300)
        return np.where(np.isfinite(raw),raw,pred[:,None])[None,:,:]
    U=rng.random((4,M,len(y)))
    if method=='MotherAR':
        mu=model.beta[0]+model.beta[1]*np.nan_to_num(np.log(v.mom)-model.center)
        b=np.interp((np.log(np.maximum(a,1e-8))-mu)/model.sigma,grid,phi)
        top=np.interp((np.log(40)-mu)/model.sigma,grid,phi)
        z=np.interp(b+U[:2]*(top-b),phi,grid)
        out=np.exp(mu+model.sigma*z).transpose(1,2,0)
    else:
        J={'Joint':model.joint,'Shared':model.shared,'Independent':np.outer(model.m,model.m)}[method]
        # For a censored cell the likelihood in each bin is its surviving fraction.
        L=fractional(a)
        L[known.all(1)]=1
        first=L*(L@J.T)
        first[known[:,0]]=np.eye(20)[binof(y[known[:,0],0])]
        k=pick(first,U[0])
        # Sample the second bin conditional on the first (known or sampled).
        c=(J[None,:,:]*L[:,None,:]).cumsum(2)
        c/=c[:,:,-1:]
        j=(c[np.arange(len(y)),k]<=U[1,:,:,None]).sum(2)
        b=np.stack((k,j),axis=-1)
        lower=np.maximum(lo[b],a[None,:,None])
        out=lower+(hi[b]-lower)*U[2:].transpose(1,2,0)
    out=np.where(known[None,:,:],y[None,:,:],out)
    out[:,reverse]=out[:,reverse,::-1]
    assert np.all(np.isfinite(out)) and np.all(out<=40+EPS)
    assert np.all((out>a[None,:,None])|np.isfinite(raw)[None,:,:])
    return out
