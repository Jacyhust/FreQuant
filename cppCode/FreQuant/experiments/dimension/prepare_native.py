#!/usr/bin/env python3
"""Compile and check projection kernels before cost measurement; no real-data benchmark."""
import argparse
from pathlib import Path
import ctypes
import hashlib
import json
import os
import subprocess

here=Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--threads', type=int, default=4)
parser.add_argument('--eigen-include', default=os.environ.get('EIGEN3_INCLUDE', '/usr/include/eigen3'))
args = parser.parse_args()
if args.threads < 1:
    parser.error('--threads must be positive')
library=here/'libprojection80.so'
if library.exists():
    raise SystemExit('Refusing to overwrite a native library; inspect existing preparation first.')
command=[os.environ.get('CXX', 'c++'),'-std=c++17','-O3','-mavx2','-fopenmp','-shared','-fPIC',
         '-I'+args.eigen_include,
         str(here/'projection.cpp'),'-o',str(library)]
subprocess.run(command,check=True)
import numpy as np
native=ctypes.CDLL(str(library))
fptr=ctypes.POINTER(ctypes.c_float)
native.fq_dense.argtypes=[fptr,fptr,fptr,ctypes.c_int,ctypes.c_int,ctypes.c_int]
native.fq_dense.restype=None
native.fq_hadamard.argtypes=[fptr,ctypes.POINTER(ctypes.c_int8),fptr,
                           ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
native.fq_hadamard.restype=None
rng=np.random.default_rng(20261111)
checks=[]
for d in (3,128,384):
    x=rng.normal(size=(160,d)).astype('float32')
    a=rng.normal(size=(d,d)).astype('float32')
    y=np.empty_like(x)
    native.fq_dense(x.ctypes.data_as(fptr),a.ctypes.data_as(fptr),y.ctypes.data_as(fptr),160,d,args.threads)
    np.testing.assert_allclose(y,x@a.T,rtol=1e-4,atol=2e-4)
    m=1<<(d-1).bit_length()
    signs=(2*rng.integers(0,2,m,dtype=np.int8)-1)
    expected=np.zeros((160,m),dtype=np.float32);expected[:,:d]=x
    expected*=signs
    step=1
    while step<m:
        v=expected.reshape(160,-1,2*step)
        left=v[:,:,:step].copy();right=v[:,:,step:].copy()
        v[:,:,:step]=left+right;v[:,:,step:]=left-right
        step*=2
    expected*=np.float32(1/np.sqrt(m))
    z=np.empty_like(expected)
    native.fq_hadamard(x.ctypes.data_as(fptr),signs.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                      z.ctypes.data_as(fptr),160,d,m,args.threads)
    np.testing.assert_allclose(z,expected,rtol=1e-6,atol=1e-6)
    np.testing.assert_allclose(np.sum(z*z,axis=1),np.sum(x*x,axis=1),rtol=1e-5)
    checks.append({'input_dim':d,'hadamard_dim':m,'rows':160,'threads':args.threads,'passed':True})
receipt={'status':'PASSED','scope':'synthetic kernel correctness only; not a cost experiment',
         'checks':checks,'build_command':command,'source_sha256':hashlib.sha256((here/'projection.cpp').read_bytes()).hexdigest(),
         'library_sha256':hashlib.sha256(library.read_bytes()).hexdigest()}
(here/'native_validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
