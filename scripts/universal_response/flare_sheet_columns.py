"""Cache-local evaluation of the same nonlinear Fourier right-hand side.

All angular transforms retain the full grid. X blocks include the full stencil
halo for every nested derivative. Only the interior of each block is retained,
so artificial block boundary values never enter the returned right-hand side.
"""
import numpy as np
from nonlinear_sheet import NonlinearSheet
from flare_sheet import FastSheet


class _ColumnKernel(NonlinearSheet):
    nonlinear=FastSheet.nonlinear


class ColumnSheet(FastSheet):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        row,col=self.d1.nonzero()
        first=int(np.max(abs(row-col)))
        row,col=self.dxx.nonzero()
        second=int(np.max(abs(row-col)))
        halo=max(2*first,second)
        kernels=[]
        for start in range(0,self.nx,64):
            stop=min(start+64,self.nx);lo=max(0,start-halo);hi=min(self.nx,stop+halo)
            block=object.__new__(_ColumnKernel)
            block.__dict__.update(self.__dict__)
            for key,value in self.__dict__.items():
                if isinstance(value,np.ndarray) and value.ndim==1 and len(value)==self.nx and key!='wave':
                    setattr(block,key,value[lo:hi])
            block.nx=hi-lo
            block.d1=self.d1[lo:hi,lo:hi].tocsc()
            block.dxx=self.dxx[lo:hi,lo:hi].tocsc()
            kernels.append((start,stop,lo,hi,block))
        self.column_kernels=kernels
        self.column_halo=halo

    def nonlinear(self,q):
        result=np.empty_like(q)
        for start,stop,lo,hi,block in self.column_kernels:
            rhs=block.nonlinear(q[...,lo:hi])
            result[...,start:stop]=rhs[...,start-lo:stop-lo]
        return result
