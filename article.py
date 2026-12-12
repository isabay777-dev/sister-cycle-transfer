"""Recreate article displays and exploratory checks without network access."""
import argparse
from pathlib import Path
import tempfile
import os,sys,subprocess,hashlib
ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['displays','bootstrap','cohorts','all'])
    parser.add_argument('--run', type=Path, help='Existing output directory of reproduce.py all')
    parser.add_argument('--empirical', type=Path, help='Optional output directory of reproduce.py empirical')
    parser.add_argument('--inputs', type=Path, help='Verified local derived input root for cohorts or all')
    parser.add_argument('--out',type=Path,help='New directory for outputs')
    a=parser.parse_args()
    if not __debug__:parser.error('Enable assertions')
    if (a.mode in ('all','cohorts'))!=(a.inputs is not None):
        parser.error('Use --inputs for cohorts or all only. It is required in those modes.')
    if a.mode=='cohorts' and a.run:parser.error('Use --run with displays, bootstrap or all')
    if a.empirical and a.mode not in ('displays','all'):parser.error('Use --empirical with displays or all')
    if a.inputs:
        required={'audit/records.csv','v2/bulk/tt_u2os_hours.csv','alternative/au565.csv','v2/bulk/lfct_MCF10A_hours.csv'}
        manifest={r.split('  ',1)[1]:r.split('  ',1)[0] for r in (ROOT/'docs/inputs.sha256').read_text().splitlines()}
        for name in sorted(required):
            p=a.inputs/name
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=manifest[name]:
                raise ValueError(f'Absent or changed input {name}')
    if a.out:
        out=a.out.resolve()
        out.mkdir(parents=True,exist_ok=False)
    else:
        (ROOT/'runs').mkdir(exist_ok=True)
        out=Path(tempfile.mkdtemp(prefix='article-',dir=ROOT/'runs'))
    print('Output folder',out,flush=True)
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(out/'cache'),TMPDIR=str(out),
               OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               SCT_OUT=str(out),SCT_ALL=str(a.run.resolve()) if a.run else '',
               SCT_EMPIRICAL=str(a.empirical.resolve()) if a.empirical else '')
    def run(key,*params,stream=None):
        subprocess.run([sys.executable,'-Bu',ROOT/'article'/(key+'.py'),*params],
                       cwd=ROOT,env=env,check=True,stdout=stream)
    if a.mode in ('displays','all'):
        run('tables')
        run('extra_tables',ROOT/'reference/article/04_exact.tsv',out)
        run('figures')
    if a.mode in ('bootstrap','all'):
        run('03_seed_check')
    if a.mode in ('cohorts','all'):
        import pandas as pd
        for name in ('02_matched','04_exact','05_cohort','06_margins'):
            p=out/(name+'.tsv')
            with p.open('w') as f:run(name,a.inputs.resolve(),stream=f)
            expected=pd.read_csv(ROOT/'reference/article'/p.name,sep='\t')
            got=pd.read_csv(p,sep='\t')
            pd.testing.assert_frame_equal(got,expected,check_exact=False,rtol=0,atol=1e-8)
            print('PASS',name,len(got),'rows',flush=True)
    print('PASS article',a.mode)
if __name__=='__main__':main()
