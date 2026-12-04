"""Independent cuSPARSELt plans with full saved algorithm attributes."""
import ctypes
import os
from pathlib import Path
import torch

_lib=None


def library():
    global _lib
    if _lib is None:
        _lib=ctypes.CDLL(str(Path(os.environ.get('LOOPPRUNE_KERNEL_DIR', 'build/kernels'))/'libcslt_search.so'))
        _lib.create_search_plan.argtypes=[ctypes.c_int]*11;_lib.create_search_plan.restype=ctypes.c_void_p
        _lib.search_plan_last_error.restype=ctypes.c_int
        _lib.search_plan_workspace.argtypes=[ctypes.c_void_p];_lib.search_plan_workspace.restype=ctypes.c_size_t
        _lib.search_plan_attributes.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int)]
        _lib.run_search_plan.argtypes=[ctypes.c_void_p]*5+[ctypes.c_float,ctypes.c_void_p]
        _lib.autotune_search_plan.argtypes=[ctypes.c_void_p]*6
        _lib.destroy_search_plan.argtypes=[ctypes.c_void_p]
    return _lib


class SearchPlan:
    def __init__(self,spec,workspace,attributes=None):
        self.lib=library();n,m,k,algorithm,dense_row,output_col=spec
        attributes=attributes or dict(algorithm=algorithm,split_k=0,split_mode=0,buffers=0,attributes_mask=0)
        self.ptr=self.lib.create_search_plan(n,m,k,dense_row,output_col,attributes['algorithm'],
            attributes['split_k'],attributes['split_mode'],attributes['buffers'],attributes['attributes_mask'],10)
        if not self.ptr:raise RuntimeError(f'cuSPARSELt plan creation status {self.lib.search_plan_last_error()}')
        self.required_workspace=self.lib.search_plan_workspace(self.ptr)
        assert workspace.dtype==torch.uint8 and workspace.numel()>=self.required_workspace
        self.workspace=workspace;self.n=n;self.m=m;self.k=k;self.output_col=output_col;self.spec=spec

    def run(self,a,b,out=None,beta=0.):
        if out is None:out=torch.empty((self.m,self.n) if self.output_col else (self.n,self.m),device=a.device,dtype=torch.bfloat16)
        rc=self.lib.run_search_plan(self.ptr,a.data_ptr(),b.data_ptr(),out.data_ptr(),self.workspace.data_ptr(),
            beta,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(f'cuSPARSELt matmul status {rc}')
        return out

    def search(self,a,b,out):
        rc=self.lib.autotune_search_plan(self.ptr,a.data_ptr(),b.data_ptr(),out.data_ptr(),
            self.workspace.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(f'cuSPARSELt search status {rc}')
        self.required_workspace=self.lib.search_plan_workspace(self.ptr)
        assert self.required_workspace<=self.workspace.numel(),'Reject workspace growth'
        values=(ctypes.c_int*5)()
        valid=self.lib.search_plan_attributes(self.ptr,values)
        assert valid&1,'Missing selected algorithm'
        return dict(algorithm=values[0],algorithm_limit=values[1],split_k=values[2],split_mode=values[3],
            buffers=values[4],attributes_mask=(valid>>2)&7,valid_attributes=valid)

    def __del__(self):
        if getattr(self,'ptr',None):self.lib.destroy_search_plan(self.ptr);self.ptr=None
