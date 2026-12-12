"""Replay the original parsers offline against separately acquired, hash-verified sources."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
MANIFESTS=[
 ('initial_manifest.tsv','data/source','filename'),
 ('external/raw_manifest.tsv','external','path'),
 ('alternative/sources.tsv','alternative','file'),
 ('v2/plates/sources.tsv','v2/plates/raw','file'),
 ('v2/other/manifest.tsv','v2/other','file'),
 ('v2/bulk/tails.tsv','v2/bulk','file'),
 ('v2/bulk/mdck_manifest.tsv','v2/bulk','path'),
 ('v2/bulk/MCF10A_manifest.tsv','v2/bulk','path'),
 ('v2/bulk/MDA-MB-231_manifest.tsv','v2/bulk','path'),
 ('v2/bulk/bozek_manifest.tsv','v2/bulk','path')]
def sources():
    for manifest,base,field in MANIFESTS:
        with (ROOT/'preparation'/manifest).open() as f:
            for r in csv.DictReader(f,delimiter='\t'):
                if base=='alternative' and not (r[field].startswith('AU') or r[field]=='plates.xlsx'):
                    continue
                yield Path(base)/r[field],r['sha256']
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(1048576),b''):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not __debug__:p.error('Assertions must be enabled')
    out=a.out.resolve()
    shutil.copytree(ROOT/'preparation',out,ignore=shutil.ignore_patterns('.*','__pycache__'))
    (out/'audit').mkdir()
    for path,sha in sources():
        src=(a.sources/path).resolve()
        if digest(src)!=sha:
            raise ValueError('Input digest differs for '+str(path))
        dest=out/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(src)
    print('Verified all source files. Starting local parsing.',flush=True)
    def run(folder,script,*args):
        subprocess.run([sys.executable,'-B',script,*args],cwd=out/folder,check=True)
    run('.','src/ingest.py')
    run('alternative','extract_au.py')
    run('external','convert.py')
    run('v2/plates','parse.py')
    run('v2/other','parse.py')
    run('v2/other','verify.py')
    run('v2/bulk','mdck_parse.py')
    for line in ['MCF10A','MDA-MB-231']:
        run('v2/bulk','lfct_parse.py',line)
    for name in ('bozek_index','bozek_cells','bozek_parse'):
        run('v2/bulk',name+'.py')
    for line in (ROOT/'docs/inputs.sha256').read_text().splitlines():
        sha,path=line.split('  ',1)
        if digest(out/path)!=sha:
            raise ValueError('Derived digest differs for '+path)
        print('PASS',path)
if __name__=='__main__':main()
