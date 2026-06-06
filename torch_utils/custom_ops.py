# Patched custom_ops.py for StyleGAN3 on Windows + CUDA 11.7 + PyTorch 2.5.x (cu121)
# Fixes:
#  - compute_89 unsupported → forces 8.6
#  - MSVC not on PATH
#  - LNK1104 python310.lib not found → forces /LIBPATH manually
#  - distutils removed in Python 3.12+ → we avoid using distutils._msvccompiler

import glob
import hashlib
import importlib
import os
import re
import shutil
import uuid
import torch
import torch.utils.cpp_extension
from torch.utils.file_baton import FileBaton

verbosity = "brief"

# -------------------------------------------------------------------------
# Find MSVC compiler
def _find_compiler_bindir():
    patterns = [
        r"C:/Program Files*/Microsoft Visual Studio/*/BuildTools/VC/Tools/MSVC/*/bin/Hostx64/x64",
        r"C:/Program Files*/Microsoft Visual Studio/*/Community/VC/Tools/MSVC/*/bin/Hostx64/x64",
        r"C:/Program Files*/Microsoft Visual Studio/*/Professional/VC/Tools/MSVC/*/bin/Hostx64/x64",
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[-1]
    return None

# -------------------------------------------------------------------------
def _get_mangled_gpu_name():
    name = torch.cuda.get_device_name().lower()
    return "".join(c if re.match("[a-z0-9_-]", c) else "-" for c in name)

_cached_plugins = {}

# -------------------------------------------------------------------------
def get_plugin(module_name, sources, headers=None, source_dir=None, **build_kwargs):

    if headers is None:
        headers = []

    if source_dir is not None:
        sources = [os.path.join(source_dir, s) for s in sources]
        headers = [os.path.join(source_dir, h) for h in headers]

    if module_name in _cached_plugins:
        return _cached_plugins[module_name]

    if verbosity == "brief":
        print(f'Setting up PyTorch plugin "{module_name}"... ', end="", flush=True)

    # -------------------------------------------------------------------------
    # FORCE CUDA 11.x compatible arch
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        print("[custom_ops] Forcing TORCH_CUDA_ARCH_LIST=8.6 for CUDA-11.x compatibility (Ada GPU detected)")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"

    if "extra_cuda_cflags" not in build_kwargs:
        build_kwargs["extra_cuda_cflags"] = []
    build_kwargs["extra_cuda_cflags"].append("-gencode=arch=compute_86,code=sm_86")

    # -------------------------------------------------------------------------
    # Ensure MSVC exists
    if os.name == "nt" and os.system("where cl.exe >nul 2>nul") != 0:
        bindir = _find_compiler_bindir()
        if bindir:
            print(f"[custom_ops] Added MSVC bin to PATH: {bindir}")
            os.environ["PATH"] += ";" + bindir
        else:
            raise RuntimeError("MSVC compiler not found on system.")

    # -------------------------------------------------------------------------
    # FORCE Python310 LIBPATH for linker (fixes LNK1104)
    python_lib_dir = r"C:\Users\pa241\AppData\Local\Programs\Python\Python310\libs"

    if "extra_ldflags" not in build_kwargs:
        build_kwargs["extra_ldflags"] = []

    build_kwargs["extra_ldflags"].append(f"/LIBPATH:{python_lib_dir}")

    # -------------------------------------------------------------------------
    # Compute source hash (cache key)
    all_files = sorted(sources + headers)
    h = hashlib.md5()
    for f in all_files:
        with open(f, "rb") as fp:
            h.update(fp.read())
    digest = h.hexdigest()

    build_dir = torch.utils.cpp_extension._get_build_directory(
        module_name, verbose=(verbosity == "full")
    )
    cache_dir = os.path.join(build_dir, f"{digest}-{_get_mangled_gpu_name()}")

    if not os.path.isdir(cache_dir):
        tmp = f"{build_dir}/tmp-{uuid.uuid4().hex}"
        os.makedirs(tmp)
        for f in all_files:
            shutil.copy(f, os.path.join(tmp, os.path.basename(f)))
        try:
            os.replace(tmp, cache_dir)
        except:
            shutil.rmtree(tmp)
            if not os.path.isdir(cache_dir):
                raise

    cached_sources = [
        os.path.join(cache_dir, os.path.basename(s)) for s in sources
    ]

    try:
        torch.utils.cpp_extension.load(
            name=module_name,
            build_directory=cache_dir,
            verbose=(verbosity == "full"),
            sources=cached_sources,
            extra_ldflags=build_kwargs["extra_ldflags"],
            extra_cuda_cflags=build_kwargs["extra_cuda_cflags"]
        )
        mod = importlib.import_module(module_name)
    except Exception as e:
        if verbosity == "brief":
            print("Failed!")
        raise RuntimeError(f"Failed to build plugin '{module_name}'.\n\n{e}")

    if verbosity == "brief":
        print("Done.")

    _cached_plugins[module_name] = mod
    return mod
