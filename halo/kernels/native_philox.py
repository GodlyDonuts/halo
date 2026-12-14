"""Build the pinned Torch CUDA generator's host-only reservation shim."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


@cache
def load_native_philox_reservation():
    """Compile and bind the atomic reservation against the installed Torch CUDA ABI."""
    if torch.__version__ != "2.11.0+cu130":
        raise RuntimeError("Native Philox reservation requires PyTorch 2.11.0+cu130.")
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    ptxas = shutil.which("ptxas")
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home is None and ptxas is not None:
        cuda_home = Path(ptxas).resolve().parents[1]
    if compiler is None or cuda_home is None:
        raise RuntimeError("Native Philox reservation needs the Hopper image's C++ compiler and CUDA headers.")
    cuda_include = Path(cuda_home) / "include"
    source = Path(__file__).with_suffix(".cc")
    if not source.is_file() or not (cuda_include / "cuda_runtime_api.h").is_file():
        raise RuntimeError("Native Philox reservation source or CUDA headers are missing from the runtime.")

    torch_root = Path(torch.__file__).resolve().parent
    torch_lib = torch_root / "lib"
    abi = int(torch.compiled_with_cxx11_abi())
    with TemporaryDirectory(prefix="halo-native-philox-") as directory:
        path = Path(directory) / "native_philox.so"
        command = [
            compiler,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
            f"-I{torch_root / 'include'}",
            f"-I{cuda_include}",
            str(source),
            f"-L{torch_lib}",
            f"-Wl,-rpath,{torch_lib}",
            "-Wl,-z,defs",
            "-ltorch_cuda",
            "-ltorch_cpu",
            "-lc10_cuda",
            "-lc10",
            "-o",
            str(path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=45, check=False)
        if result.returncode:
            raise RuntimeError(f"Native Philox reservation failed to compile. {result.stderr.strip()}")
        library = ctypes.CDLL(str(path))
    reserve = library.reserve_lightning_philox
    reserve.argtypes = (
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
    )
    reserve.restype = ctypes.c_int
    return reserve


def reserve_native_philox(reserve, device_index: int, advance: int) -> tuple[int, int]:
    """Reserve words under the default generator mutex and return the seed and old offset."""
    seed, offset, _ = _reserve(reserve, device_index, advance, None)
    return seed, offset


def reserve_graph_philox(reserve, device_index: int, advance: int) -> tuple[int, int, int | None]:
    """Return eager words or the live CUDA graph addresses and intra-graph word increment."""
    return _reserve(reserve, device_index, advance, ctypes.c_uint64())


def _reserve(reserve, device_index, advance, intra):
    seed = ctypes.c_uint64()
    offset = ctypes.c_uint64()
    message = ctypes.create_string_buffer(512)
    pointer = None if intra is None else ctypes.byref(intra)
    status = reserve(device_index, advance, ctypes.byref(seed), ctypes.byref(offset), pointer, message, len(message))
    if status == 1 and intra is not None:
        if not seed.value or not offset.value or seed.value % 8 or offset.value % 8 or intra.value % 4:
            raise RuntimeError("Invalid Philox device words or intra-graph increment.")
        return seed.value, offset.value, intra.value
    if status or offset.value % 4:
        detail = message.value.decode(errors="replace")
        raise RuntimeError(f"Native Philox reservation returned status {status} or an unaligned offset. {detail}")
    return seed.value, offset.value, None
