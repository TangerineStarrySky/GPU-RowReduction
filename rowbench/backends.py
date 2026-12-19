"""Bind preallocated tensors and launch on PyTorch's current CUDA stream."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from .plan import CUDA_METHODS, EPS, SEGMENT

LIB = Path(__file__).resolve().parents[1] / "build" / "librows.so"


@lru_cache(maxsize=1)
def library():
    if not LIB.is_file():
        raise FileNotFoundError(f"{LIB} missing. Run make in the project root.")
    lib = ct.CDLL(str(LIB))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.launch_rows.argtypes = [integer, integer, ptr, ptr, ptr, integer, integer,
                                ct.c_float, ptr, ct.c_size_t, ptr]
    lib.launch_rows.restype = ct.c_char_p
    return lib


class Case:
    """One contiguous FP32 input, shared output buffer and private workspace.

    Calls are serialized on the stream used to create this object. Results in
    the scratch output are overwritten by the next custom call.
    """
    def __init__(self, x, gamma):
        if not (x.is_cuda and x.dtype == torch.float32 and x.is_contiguous()
                and x.ndim == 2 and 0 < x.numel() < 2**31 and x.shape[1] <= 32768
                and x.device.index == torch.cuda.current_device()):
            raise ValueError("expected contiguous FP32 [M,N] on the current GPU, N <= 32768")
        self.m, self.n = x.shape
        if gamma is not None and not (gamma.shape == (self.n,) and gamma.device == x.device
                                      and gamma.is_contiguous() and gamma.dtype == x.dtype):
            raise ValueError("gamma must be a contiguous FP32 vector of length N on X.device")
        self.x, self.gamma = x, gamma
        self.op = "softmax" if gamma is None else "rmsnorm"
        self.out = torch.empty_like(x)
        segments = (self.n + SEGMENT - 1) // SEGMENT
        self.work = x.new_empty((self.m, segments + 1, 2 if gamma is None else 1))
        self.stream = torch.cuda.current_stream()

    def prepare(self, method, rule=None):
        x, g = self.x, self.gamma
        if method == "torch":
            if g is None:
                return lambda: F.softmax(x, dim=-1)
            return lambda: F.rms_norm(x, (self.n,), weight=g, eps=EPS)
        if method == "triton":
            from .kernels import prepare
            kernel = prepare(x, g, self.out, EPS)

            def run_triton():
                kernel()
                return self.out
            return run_triton

        if method not in CUDA_METHODS and (method != "adaptive" or rule is None):
            raise ValueError("unknown method or missing calibration")
        launch = library().launch_rows
        args = (x.data_ptr(), None if g is None else g.data_ptr(), self.out.data_ptr(),
                self.m, self.n, EPS, self.work.data_ptr(), self.work.numel() * 4,
                self.stream.cuda_stream)

        def run_cuda():
            # Run the actual selector inside every timed invocation.
            name = rule.choose(self.m, self.n) if method == "adaptive" else method
            error = launch(int(g is None), CUDA_METHODS.index(name), *args)
            if error:
                raise RuntimeError(error.decode())
            return self.out
        return run_cuda
