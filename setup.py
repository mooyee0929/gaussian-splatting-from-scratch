"""Build the CUDA rasterizer as gs._C (``pip install . --no-build-isolation``)."""
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    ext_modules=[
        CUDAExtension(
            name="gs._C",
            sources=["gs/csrc/ext.cpp", "gs/csrc/rasterizer.cu", "gs/csrc/projection.cu",
                     "gs/csrc/ssim.cu", "gs/csrc/adam.cu", "gs/csrc/pat.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "--expt-relaxed-constexpr"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
