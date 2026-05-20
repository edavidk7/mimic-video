"""Runtime path hints for CUDA libraries installed through uv wheels."""

from __future__ import annotations

import os
import sysconfig
import ctypes
from pathlib import Path


def _set_cuda_home_var(name: str, package_dir: str) -> None:
    if os.environ.get(name):
        return
    candidate = Path(sysconfig.get_path("purelib")) / "nvidia" / package_dir
    if candidate.exists():
        os.environ[name] = str(candidate)


_set_cuda_home_var("CUDART_HOME", "cuda_runtime")
_set_cuda_home_var("NVRTC_HOME", "cuda_nvrtc")
_set_cuda_home_var("CURAND_HOME", "curand")


def _preload_cuda_libs() -> None:
    nvidia_root = Path(sysconfig.get_path("purelib")) / "nvidia"
    for package_dir in ("cuda_runtime", "cublas", "cudnn", "cuda_nvrtc", "curand"):
        lib_dir = nvidia_root / package_dir / "lib"
        for library in sorted(lib_dir.glob("lib*.so*")):
            try:
                ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


_preload_cuda_libs()
