"""Recreate the four synthetic probability arrays for the numerical limit check."""
from pathlib import Path
import sys
import numpy as np
import backend
sys.path.insert(0,str(Path('../src').resolve()))
from simulate import generate, SCENARIOS
from models import fit

tables={}
for arm in ('iid','dependent'):
    model=fit(generate(327011+SCENARIOS.index(arm),100,arm))
    for key in ('m','joint'):
        z=getattr(model,key)
        assert np.isfinite(z).all() and abs(z.sum()-1)<1e-12
        tables[key+'_'+arm]=z
np.savez('synthetic_tables.npz',**tables)
