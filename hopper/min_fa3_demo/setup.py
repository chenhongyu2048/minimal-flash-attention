from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

this_dir = Path(__file__).resolve().parent
repo_root = this_dir.parent.parent
cutlass_dir = repo_root / "csrc" / "cutlass"

ext_modules = [
    CUDAExtension(
        name="_min_fa3_op",
        sources=[
            str(this_dir / "bindings.cpp"),
            str(this_dir / "csrc" / "min_fa3_launch.cu"),
            str(this_dir / "csrc" / "min_fa3_kernel.cu"),
            str(this_dir / "csrc" / "min_fa3_varlen_prepare_scheduler.cu"),
            str(this_dir / "csrc" / "min_fa3_varlen_launch.cu"),
            str(this_dir / "csrc" / "min_fa3_varlen_kernel.cu"),
        ],
        include_dirs=[
            str(this_dir / "include"),
            str(this_dir / "include" / "hopper_compat"),
            str(cutlass_dir / "include"),
        ],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++17"],
            "nvcc": [
                "-O3",
                "-std=c++17",
                "--use_fast_math",
                "-lineinfo",
                "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
                "-DCUTLASS_ENABLE_GDC_FOR_SM90",
                "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
                "-DNDEBUG",
                "-gencode",
                "arch=compute_90a,code=sm_90a",
            ],
        },
    )
]

setup(
    name="min_fa3_demo",
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)},
)
