"""Record repeated NumPy matrix warnings once per file, line and message."""
from collections import Counter
from pathlib import Path
import warnings
import atexit
_counts=Counter()
_original=warnings.showwarning
def _report(message,category,filename,lineno,*args,**kwargs):
    if issubclass(category,RuntimeWarning) and 'encountered in matmul' in str(message):
        key=(Path(filename).name,lineno,str(message))
        _counts[key]+=1
        if _counts[key]>1:return
    _original(message,category,filename,lineno,*args,**kwargs)
warnings.showwarning=_report
@atexit.register
def _summary():
    if _counts:
        print('Matrix warnings received:',sum(_counts.values()),'at',len(_counts),'source-line/message combinations. See USER_GUIDE.md.')
