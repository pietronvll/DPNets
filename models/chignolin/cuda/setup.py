from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='kme_cuda',
    version='0.2',
    ext_modules=[
        CUDAExtension('kme_cuda', [
            'kme_cuda.cpp',
            'kme_cuda_kernel.cu',
        ]),
    ],
    cmdclass={
        'build_ext': BuildExtension
    })