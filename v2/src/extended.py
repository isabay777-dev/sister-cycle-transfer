"""V2 adapters. No model reads held-out outcomes."""
from prompts import training,counts
from models import NS,EPS,window,fit,complete,NAMES,binof,lo,hi,fractional,pick
from metrics import ranks,weights,bounds
import numpy as np,pandas as pd,sys,time
from pathlib import Path
from scipy.special import ndtr,ndtri,softmax
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
LLM=('LFM','Qwen','DeepSeek','Ministral','Gemma')
DOMAIN=('IPCW','Copula','Donors','Trees','Neural','CensoredEM')
METHODS=NAMES+DOMAIN+LLM+('Counts8',)
FOLDS=('rep1','rep2','rep3','all','iid','dependent','founder','informative')

def margin_match(J,m):
    J=J.copy()+1e-12
    for _ in range(2000):
        J*=m[:,None]/J.sum(1,keepdims=True)
        J*=m[None,:]/J.sum(0,keepdims=True)
        if abs(J.sum(1)-m).max()<1e-10:break
    J=(J+J.T)/2
    assert abs(J.sum(1)-m).max()<2e-7
    return J/J.sum()

def language(m,table,f):
    # Uniform geometric overlap between 2-h and 5-h intervals.
    a=np.arange(8)*5
    overlap=np.clip(np.minimum(hi[:,None],a+5)-np.maximum(lo[:,None],a),0,2)/2
    m8=m@overlap
    reverse=overlap*m[:,None]/m8
    out={}
    for tag in LLM+('Counts8',):
        if tag=='Counts8':
            P=table+.1
            P=P/P.sum(1,keepdims=True)
        else:
            # The bundle starts at the mean of two label-corrected probability rows.
            P=np.loadtxt('models/'+tag+'.tsv').reshape(8,8,8)[FOLDS.index(f)]
            assert np.isfinite(P).all() and (P>=0).all() and np.allclose(P.sum(1),1)
        mass=m8[:,None]*P
        out[tag]=margin_match(reverse@((mass+mass.T)*.5)@reverse.T,m)
    return out

def copula(y,m):
    z=ndtri((rankdata(y.ravel()).reshape(-1,2)-.5)/y.size)
    r=np.clip(2*np.sum(z[:,0]*z[:,1])/np.sum(z*z),-.95,.95)
    edges=np.r_[0,m.cumsum()];edges[-1]=1.
    nodes,w=np.polynomial.legendre.leggauss(24)
    latent=ndtri(edges[:-1,None]+m[:,None]*(nodes+1)*.5)
    cc=ndtr((ndtri(edges)[None,None,:]-r*latent[:,:,None])/np.sqrt(1-r*r))
    mass=(np.diff(cc,axis=2)*w[None,:,None]).sum(1)*m[:,None]*.5
    return margin_match((mass+mass.T)*.5,m)

def em(d):
    y=d[['x','y']].to_numpy(float);a=d[['xloss','yloss']].to_numpy(float)
    ok=~d[['xdeath','ydeath']].notna().any(axis=1).to_numpy()&~(a<=0).any(1)
    a=a[ok];y=y[ok]
    events=np.isfinite(y)&(y<=40)
    c=np.where(np.isfinite(y),40,np.minimum(40,np.nan_to_num(a,nan=40)))
    E=np.concatenate([fractional(c),np.ones((*c.shape,1))],2)
    E[events]=np.eye(21)[binof(y[events])]
    left,right=E[:,0,:],E[:,1,:]
    p=np.ones((21,21))/441
    for step in range(60):
        den=((left@p)*right).sum(1)
        count=p*((left/den[:,None]).T@right)
        p=.5*(count+count.T)+.1
        p/=p.sum()
    p=p[:20,:20]
    return p/p.sum()

def features(g,mom,birth):
    return np.column_stack(((g-3)/2,np.nan_to_num(np.log(mom/18))/.45,np.isnan(mom)*.7,birth/50))

def train(f,d):
    start=time.perf_counter()
    ref=fit(d)
    d=d[(d.g<=5)&(d.birth<=72+EPS)].copy()
    q=d[d[['x','y']].le(40).all(axis=1)]
    y=q[['x','y']].to_numpy()
    x=features(q.g.to_numpy(),q.mom.to_numpy(),q.birth.to_numpy())
    bins=binof(y)
    ix=bins[:,0]*20+bins[:,1]
    j={'Copula':copula(y,ref.m),'CensoredEM':em(d)}
    j.update(language(ref.m,counts(q),f))
    reg=ExtraTreesRegressor(n_estimators=48,min_samples_leaf=12,random_state=327011,n_jobs=1)
    reg.fit(x,np.sort(y))
    trainleaves=reg.apply(x)
    leafs=[]
    for t in range(48):
        a=trainleaves[:,t]
        h=np.zeros((a.max()+1,400))
        np.add.at(h,(a,ix),1)
        leafs.append(h/np.maximum(1,h.sum(1,keepdims=True)))
    torch.manual_seed(327011)
    net=torch.nn.Sequential(torch.nn.Linear(4,16),torch.nn.Tanh(),torch.nn.Linear(16,400))
    opt=torch.optim.AdamW(net.parameters(),lr=.015,weight_decay=.01)
    truth=torch.tensor(ix,dtype=torch.long)
    X=torch.tensor(x,dtype=torch.float32)
    for _ in range(100):
        opt.zero_grad()
        z=net(X).view(-1,20,20)
        loss=torch.nn.functional.cross_entropy(((z+z.transpose(1,2))/2).reshape(-1,400),truth)
        loss.backward();opt.step()
    pars=[a.detach().numpy().astype(float) for a in net.parameters()]
    print('fit',f,len(d),len(q),'loss',round(loss.item(),4),'s',round(time.perf_counter()-start,3),flush=True)
    params=dict(m=ref.m,joint=ref.joint,shared=ref.shared,donors=x,index=ix,**j)
    params.update({'nn'+str(i):a for i,a in enumerate(pars)})
    params.update({'leaf'+str(i):a for i,a in enumerate(leafs)})
    for k,v in j.items():assert np.allclose(v,v.T) and abs(v.sum()-1)<1e-8 and (v>0).all(),k
    np.savez_compressed('results/fit_'+f+'.npz',**params)
    return NS(ref=ref,j=j,x=x,ix=ix,tree=reg,leaves=leafs,pars=pars)

def local(fit,v,H):
    X=features(v.g,v.mom,H-v.age)
    a,b,c,d=fit.pars
    z=(np.tanh(X@a.T+b)@c.T+d).reshape(-1,20,20)
    nn=softmax((z+z.transpose(0,2,1))/2,axis=(1,2))
    leaf=fit.tree.apply(X)
    tr=np.zeros((len(X),400))
    for t in range(48):tr+=fit.leaves[t][leaf[:,t]]
    tr=tr.reshape(-1,20,20)/48
    # k-nearest learned donor distribution, distances in fixed units.
    dist=np.sum(X*X,1)[:,None]+np.sum(fit.x*fit.x,1)-2*X@fit.x.T
    top=np.argpartition(dist,31,axis=1)[:,:32]
    donors=np.zeros((len(X),400))
    np.add.at(donors,(np.arange(len(X))[:,None],fit.ix[top]),1/32)
    out={}
    for name,z in [('Neural',nn),('Trees',tr),('Donors',donors.reshape(-1,20,20))]:
        out[name]=.425*(z+z.transpose(0,2,1))+.15*fit.ref.joint
    return out

def local_sample(j,v,M,rng):
    # Exactly the same conditioning as the pooled joint model, using one table per row.
    raw=v.obs;age=v.age
    flip=np.isnan(raw[:,0])&np.isfinite(raw[:,1])
    y=raw.copy();y[flip]=y[flip,::-1]
    known=np.isfinite(y)
    u=rng.random((4,M,len(y)))
    L=fractional(age);L[known.all(1)]=1
    mass=L*np.einsum('nij,nj->ni',j,L)
    mass[known[:,0]]=np.eye(20)[binof(y[known[:,0],0])]
    k=pick(mass,u[0])
    cc=(j*L[:,None,:]).cumsum(2)
    cc/=cc[:,:,-1:]
    idx=(cc[np.arange(len(y)),k]<=u[1,:,:,None]).sum(2)
    b=np.stack([k,idx],axis=-1)
    low=np.maximum(lo[b],age[None,:,None])
    ans=low+(hi[b]-low)*u[2:].transpose(1,2,0)
    ans=np.where(known,y,ans);ans[:,flip]=ans[:,flip,::-1]
    assert ((ans>age[None,:,None])|np.isfinite(raw)).all() and np.max(ans)<=40+EPS
    return ans

def tail_mother(model,v,M,rng):
    # Interpolate survival probabilities in the right tail instead of 1-CDF.
    raw=v.obs; a=v.age
    reverse=np.isnan(raw[:,0]) & np.isfinite(raw[:,1])
    y=raw.copy(); y[reverse]=y[reverse,::-1]
    mu=model.beta[0]+model.beta[1]*np.nan_to_num(np.log(v.mom)-model.center)
    left=ndtr((mu-np.log(np.maximum(a,1e-8)))/model.sigma)
    right=ndtr((mu-np.log(40))/model.sigma)
    u=rng.random((4,M,len(y)))[:2]
    z=-ndtri((1-u)*left+u*right)
    pred=np.exp(mu+model.sigma*z).transpose(1,2,0)
    pred=np.where(np.isfinite(y),y,pred)
    pred[:,reverse]=pred[:,reverse,::-1]
    assert np.isfinite(pred).all() and (pred<=40+EPS).all()
    assert ((pred>a[None,:,None])|np.isfinite(raw)).all()
    return pred
def predict(f,v,H,M,seed):
    C=local(f,v,H)
    for i,tag in enumerate(METHODS):
        rng=np.random.default_rng(seed+100+i)
        if tag in NAMES:
            try:
                yh=complete(f.ref,v,tag,M,rng)
            except AssertionError:
                if tag!='MotherAR':raise
                print('MotherAR tail fallback for entire window',seed,flush=True)
                yh=tail_mother(f.ref,v,M,np.random.default_rng(seed+100+i))
        elif tag=='IPCW':
            yh=complete(f.ref,v,'Observed',M,rng)
        elif tag in C:
            yh=local_sample(C[tag],v,M,rng)
        else:
            # Common random numbers across the five language adapters and Counts8.
            if tag in LLM or tag=='Counts8':rng=np.random.default_rng(seed+173)
            tmp=NS(joint=f.j[tag],shared=f.ref.shared,m=f.ref.m)
            yh=complete(tmp,v,'Joint',M,rng)
        yield tag,yh

def ipw(v):
    longest=np.where(np.isfinite(v.obs),v.obs,0).max(1)
    p=1-np.searchsorted(np.sort(v.age),longest-EPS)/len(v.age)
    return 1/np.maximum(.1,p)

if __name__=='__main__':
    for f,d in training():train(f,d)
