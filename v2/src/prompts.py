import numpy as np,pandas as pd,sys
from pathlib import Path
sys.path.insert(0,str(Path('../src').resolve()))
from simulate import generate,SCENARIOS

def training():
    d=pd.read_csv('../audit/records.csv')
    d=d[d.series.str.startswith('rep')]
    for s in ('rep1','rep2','rep3','all'):
        yield s,d[d.series!=s].copy()
    for i,name in enumerate(SCENARIOS):
        if name!='transfer':yield name,generate(327011+i,100,name)
def counts(d):
    q=d[(d.g<=5)&(d.birth<=72+1e-6)&d[['x','y']].le(40).all(axis=1)]
    bins=np.ceil(q[['x','y']].to_numpy()/5-1e-9).astype(int)-1
    assert bins.min()>=0 and bins.max()<8
    t=np.bincount(8*bins[:,0]+bins[:,1],minlength=64).reshape(8,8)
    return t+t.T

if __name__=='__main__':
    prompts=[];ids=[]
    for f,d in training():
        for b,row in enumerate(counts(d)):
            for reverse in [False,True]:
                v=row[::-1] if reverse else row
                fields=' '.join(chr(65+i)+'='+str(n) for i,n in enumerate(v))
                prompts.append('Predict one random categorical draw from these past frequencies. '+fields+'. Reply with a single letter A to H. Draw=')
                ids.append((f,b,int(reverse),sum(row)))
    Path('models/prompts.txt').write_text('\n'.join(prompts)+'\n')
    pd.DataFrame(ids,columns=['fold','bin','reverse','n']).to_csv('models/prompts.tsv',sep='\t',index=False)
    print(len(prompts),'prompts per model')
