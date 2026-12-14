"""Load the compiled CUDA extension: the prebuilt ``gs._C`` if installed, else JIT-compile it."""
from __future__ import annotations

import os
from pathlib import Path

_EXT = None


def ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    try:
        from gs import _C  # built by `pip install .`
        _EXT = _C
    except ImportError:
        from torch.utils.cpp_extension import load

        src = Path(__file__).parent / "csrc"
        _EXT = load(
            name="gs_cuda_rasterizer_pat",  # own JIT cache entry, not the main checkout's
            sources=[str(src / "ext.cpp"), str(src / "rasterizer.cu"), str(src / "projection.cu"),
                     str(src / "ssim.cu"), str(src / "adam.cu"), str(src / "pat.cu")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
            verbose=bool(os.environ.get("GS_VERBOSE_BUILD")),
        )
    return _EXT
