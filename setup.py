from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name="hypermla",
    version="0.1.0",
    packages=["hypermla"],

    ext_modules=[
        CUDAExtension(
            name="hypermla._C",
            sources=[
                "csrc/bindings.cpp",
                "csrc/sm89/sparse_decode.cu",
            ],
            extra_compile_args={
                "cxx": [
                    "-O3",
                ],
                "nvcc": [
                    "-O3",
                    "-Xptxas=-v",
                    "-lineinfo",
                ],
            },
        )
    ],

    cmdclass={
        "build_ext": BuildExtension,
    },
)