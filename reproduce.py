"""Local, offline entry point. Source files and reference tables are read-only."""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
REF=ROOT/'reference'

def check(name,expected,actual,tolerance=1e-8):
    import pandas as pd
    sep='\t' if name.endswith('.tsv') else ','
    a=pd.read_csv(expected,sep=sep)
    b=pd.read_csv(actual,sep=sep)
    for t in (a,b):
        if 'seconds' in t:t.drop(columns=['seconds'],inplace=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,atol=tolerance,rtol=0)
    print(f'PASS {name} ({len(a)} rows)',flush=True)

def prepare(out):
    for key in ['OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[key]='1'
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.environ['MPLBACKEND']='Agg'
    root=out/'v2'
    for folder in ['audit','models','results','perturb/models','perturb/results']:
        (root/folder).mkdir(parents=True,exist_ok=True)
    os.environ['TMPDIR']=str(root/'audit')
    os.environ['MPLCONFIGDIR']=str(root/'audit'/'mpl')
    for source in ['src','v2/src']:
        shutil.copytree(ROOT/source,out/source,ignore=shutil.ignore_patterns('.*','__pycache__'))
    for p in (REF/'adapter').glob('*.tsv'):
        if p.name.startswith('.'):continue
        batch,model=p.name.split('_',1)
        shutil.copyfile(p,root/('models' if batch=='main' else 'perturb/models')/model)
    return root

def compile_score(work):
    cmd=[os.environ.get('CXX','c++'),'-std=c++17','-O3']
    if sys.platform=='darwin':
        cmd.extend(['-fmodules-cache-path='+str(work/'audit/clang'),'-dynamiclib'])
    else:cmd.extend(['-shared','-fPIC'])
    subprocess.run(cmd+['src/score.cpp','-o','models/score.dylib'],cwd=work,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['demo','main','all','empirical','refits','limit'],nargs='?',default='demo')
    p.add_argument('--inputs',type=Path,help='Root of the separately obtained local derived inputs')
    p.add_argument('--out',type=Path,help='New output folder, must not already exist')
    p.add_argument('--jobs',type=int,choices=[1,2,3],default=1)
    a=p.parse_args()
    if not __debug__:p.error('Assertions must be enabled')
    if (a.mode=='empirical')!=(a.inputs is not None):p.error('Use --inputs only with empirical, where it is required')
    if a.out:
        out=a.out.resolve()
        out.mkdir(parents=True,exist_ok=False)
    else:
        runs=ROOT/'runs'
        runs.mkdir(exist_ok=True)
        out=Path(tempfile.mkdtemp(prefix=a.mode+'-',dir=runs))
    w=prepare(out)
    print('Output folder',out,flush=True)
    def run(*cmd):
        subprocess.run([sys.executable,'-Bu',*cmd],cwd=w,check=True)
    def compare(name):
        check(name,REF/name,w/'results'/name)
    if a.mode in ('demo','main'):
        run('src/core.py', '2000' if a.mode=='main' else '12')
    if a.mode in ('all','refits'):
        shutil.copyfile(ROOT/'supplement/refits.py',w/'refits.py')
        run('refits.py')
        check('refit_summary.tsv',ROOT/'supplement/refit_summary.tsv',w/'refit_summary.tsv')
        if a.mode=='refits':
            print('PASS refits')
            return
    if a.mode in ('all','limit'):
        for item in ('limit.py','refits.py','check_limit.py'):
            shutil.copyfile(ROOT/'supplement'/item,w/item)
        run('src/build_tables.py')
        run('limit.py')
        check('limit.tsv',ROOT/'supplement/limit.tsv',w/'limit.tsv')
        run('check_limit.py')
        if a.mode=='limit':
            print('PASS limit')
            return
    if a.mode=='empirical':
        for line in (ROOT/'docs/inputs.sha256').read_text().splitlines():
            digest,name=line.split('  ',1)
            f=a.inputs/name
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Absent or changed input {name}')
            target=out/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,target)
        compile_score(w)
        for script,mode in [('real','mammal'),('real','embryo'),('later','lfct'),('later','tt')]:
            run('src/'+script+'.py',mode)
            for suffix in ('.csv','_screen.csv'):
                name=mode+suffix
                check(name,REF/'windows'/name,w/'results'/name)
        run('src/independent.py','empirical')
    else:
        for item in (REF/'windows').glob('*.csv'):
            if not item.name.startswith('.'):shutil.copyfile(item,w/'results'/item.name)
    run('-c',"import sys;sys.path.insert(0,'src');import summarize;summarize.real()")
    for stem in ['empirical','errors','stage','screen','unsupported','last_cut']:
        compare(stem+'.tsv')
    if a.mode=='all':
        compile_score(w)
        jobs=[('src/run_simulations.py','iid','founder'),('src/run_simulations.py','transfer','dependent'),('src/run_simulations.py','informative')]
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
            futures=[pool.submit(run,*cmd) for cmd in jobs]
            for task in futures:task.result()
        run('src/probe.py')
        run('-c',"import sys;sys.path.insert(0,'src');import summarize;summarize.sim()")
        for name in ['paired_transfer.tsv','simulation.tsv','coverage.tsv','probe.csv']:compare(name)
        run('src/plot.py')
    print('PASS',a.mode,flush=True)
if __name__=='__main__':main()
