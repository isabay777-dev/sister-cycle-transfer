"""Post hoc simulation check for the pooled-population grid calculation."""
import numpy as np
from pathlib import Path
from refits import sample,estimate,rho
from limit import calc
home=Path(__file__).resolve().parent
d=home/'synthetic_tables.npz'
J=np.load(d)['joint_dependent']
rs=np.random.default_rng(18408027)
blocks=[]
for j in range(100):
    t=sample(rs,1000,48,0.)
    age=t[:,0]
    xy=t[:,1:]
    paired=np.where(xy<=age[:,None],xy,np.nan)
    observed=paired[np.isfinite(paired).all(1)]
    y=estimate(J,paired,age,rs.random((1,len(xy),3)))
    blocks.append([len(observed)/len(xy),rho(observed[None])[0],y])
blocks=np.array(blocks)
mu=blocks.mean(axis=0)
se=blocks.std(axis=0,ddof=1)/np.sqrt(len(blocks))
o=calc(.005)
p=calc(.005,J)
expect=np.array([o[0],o[-1],p[-1]])
print('100 batches x 1,000 founders, one draw each')
print('columns: fraction visible, complete rank association, transfer rank association')
print('mean',mu,'SE',se)
print('numerical limit',expect)
print('difference',mu-expect)
