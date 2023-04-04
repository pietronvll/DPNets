from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='KME_cuda',
    ext_modules=[
        CUDAExtension('KME_cuda', [
            'KME_cuda.cpp',
            'KME_cuda_kernel.cu',
        ]),
    ],
    cmdclass={
        'build_ext': BuildExtension
    })