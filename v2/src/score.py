import ctypes as ct
import numpy as np
lib=ct.CDLL('models/score.dylib')
call=lib.scores
call.argtypes=[ct.c_int]*3+[ct.c_void_p]*3
call.restype=None
def fast(y,w):
    if y.shape[1]<5:return np.full((len(y),len(w)),np.nan)
    assert np.isfinite(y).all()
    y=np.ascontiguousarray(y,float);w=np.ascontiguousarray(w,float)
    assert y.ndim==3 and y.shape[2]==2 and w.ndim==2 and y.shape[1]==w.shape[1]
    a=np.empty((len(y),len(w)))
    call(y.shape[1],len(y),len(w),y.ctypes.data,w.ctypes.data,a.ctypes.data)
    return a
