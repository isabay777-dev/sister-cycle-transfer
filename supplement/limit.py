"""Post-result population diagnostic. Solve the aggregate independent test law.
Inputs are fixed 20 × 20 histogram probabilities only. No lineage records.
"""
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.signal import fftconvolve
import csv

def cdf(x):
    p=np.clip((x-6)/28,1e-15,1-1e-15)
    return ndtr(np.log(p/(1-p))/.9)

def exposure(h):
    # Approximate birth times on a lattice. Use expected counts across all
    # founders, with generation 2–5 and births through hour 48.
    xs=np.arange(round(48/h)+1)*h
    p=(np.clip(xs+h/2,0,16)-np.clip(xs-h/2,0,16))/16
    f=cdf(xs+h/2)-cdf(xs-h/2)
    count=p.copy()
    for _ in range(3):
        p=2*fftconvolve(p,f)[:len(xs)]
        count+=p
    count=np.maximum(0,count)
    return xs,count[::-1]/count.sum()

def calc(h,J=None):
    age,pa=exposure(h)
    rank_grid=np.arange(round(40/h)+1)*h
    mass=np.diff(cdf(rank_grid))
    k=len(mass)//20
    ix=np.minimum(np.arange(len(age)),len(mass))
    cumx=np.r_[0,mass.cumsum()][ix]
    surv=1-cumx
    surv[age>=34]=0.
    if J is None:
        # Unnormalized observed X law. C requires both sisters visible.
        weight=np.cumsum((pa*cumx)[::-1])[::-1][1:len(mass)+1]
        marginal=mass*weight
        rate=marginal.sum()
        marginal/=rate
        G=marginal.cumsum()-.5*marginal
        # E[G(X)|C,A]
        u=np.r_[0,(G*mass).cumsum()][ix]/np.where(cumx>0,cumx,1)
        between=12*np.sum(pa*cumx**2/rate*(u-.5)**2)
        return [rate,between,0.,between]
    # W_i is test probability of observing a known X in bin i at each age.
    a=age[:,None]
    left=2*np.arange(20)[None,:]
    W=cdf(np.clip(a,left,left+2))-cdf(left)
    L=np.clip((left+2-a)/2,0,1)
    R=np.einsum('ij,aj->ai',J,L)
    Z=(L*R).sum(1)
    C=J[None,:,:]*L[:,None,:]/np.where(R>0,R,1)[:,:,None]
    D=J[None,:,:]*L[:,None,:]*L[:,:,None]/np.where(Z>0,Z,1)[:,None,None]
    # Probability of hidden X assigned to each bin, one or both hidden.
    Q=surv[:,None]*np.einsum('ai,aij->aj',W,C)+surv[:,None]**2*D.sum(2)
    np.testing.assert_allclose(Q.sum(1),surv,atol=1e-12)
    known=mass*np.cumsum(pa[::-1])[::-1][1:len(mass)+1]
    # A hidden value is uniform on its truncated bin. For each point sum
    # those densities only for ages below that point.
    densities=np.cumsum(pa[:,None]*Q/np.where(L>0,L,1)/k,axis=0)
    hidden=densities[np.arange(len(mass)),np.arange(len(mass))//k]
    marginal=known+hidden
    assert abs(marginal.sum()-1)<1e-10
    G=marginal.cumsum()-.5*marginal-.5
    # Grouped integrals of centered CDF over observed test and hidden model bins.
    cum=np.r_[0,(G*mass).cumsum()]
    cu=np.r_[0,G.cumsum()]
    start=np.arange(20)[None,:]*k
    split=np.clip(ix[:,None],start,start+k)
    V=cum[split]-cum[start]
    U=(cu[start+k]-cu[split])/np.maximum(1,start+k-split)
    cond_mean=V.sum(1)+(Q*U).sum(1)
    assert abs(np.sum(pa*cond_mean))<1e-10
    prod=V.sum(1)**2+2*surv*np.einsum('ai,aij,aj->a',V,C,U)+surv**2*np.einsum('ai,aij,aj->a',U,D,U)
    between=12*np.sum(pa*cond_mean**2)
    total=12*np.sum(pa*prod)
    return [1.,between,total-between,total]

if __name__=='__main__':
    home=Path(__file__).resolve().parent
    tables=np.load(home/'synthetic_tables.npz')
    entries={'Observed':None}
    for arm in ('iid','dependent'):
        d={key:tables[key+'_'+arm] for key in ('joint','m')}
        entries['Joint_'+arm]=d['joint']
        entries['Independent_'+arm]=np.outer(d['m'],d['m'])
    with open(home/'limit.tsv','w',newline='') as f:
        out=csv.writer(f,delimiter='\t')
        out.writerow(['grid_hours','training','retained_fraction','between_age','within_age','rho'])
        for h in [.05,.02,.01,.005]:
            for name,J in entries.items():
                row=[h,name,*calc(h,J)]
                print(*row)
                out.writerow(row)
