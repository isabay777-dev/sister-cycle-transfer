"""Generate all simulation-level scores from seeds, including the interval extension."""
import math
import sys
from pathlib import Path
from bench import SCENARIOS, train, generate, evaluate, pd

def run(scenario):
    train_name='dependent' if scenario=='transfer' else scenario
    test='iid' if scenario=='transfer' else scenario
    m=train(train_name,generate(327011+SCENARIOS.index(train_name),100,train_name))
    extended=scenario in {'iid','dependent','transfer'}
    scores=[]
    intervals=[]
    for j in range(2000):
        seed=327011+10000*(1+SCENARIOS.index(test))+j
        d=generate(seed,24,test)
        B=199 if j<200 or extended else 0
        for r in evaluate(m,d,48,seed+100000,12,B):
            r.pop('seconds')
            row=dict(scenario=scenario,run=j,seed=seed,**r)
            scores.append(row)
            if extended:
                intervals.append({k:row[k] for k in ['scenario','run','seed','method','estimate','lo','hi','n_boot']})
        if j%500==499:print(scenario,j+1,flush=True)
    pd.DataFrame(scores).to_csv('results/sim_'+scenario+'.csv',index=False,float_format='%.12g')
    if extended:
        a=pd.DataFrame(intervals)
        a['population']=6*math.asin(.65/2)/math.pi if test=='dependent' else 0.
        a.to_csv('results/intervals_'+scenario+'.csv',index=False,float_format='%.12g')
if __name__=='__main__':
    for scenario in sys.argv[1:]:
        assert scenario in SCENARIOS
        run(scenario)
