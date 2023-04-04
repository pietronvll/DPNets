#include <torch/extension.h>

#include <vector>

// CUDA forward declarations
torch::Tensor GaussianKME_cuda_forward(
    torch::Tensor input_X,
    torch::Tensor input_Y,
    torch::Tensor sigma //Is not a tensor, use a scalar template for it (later)
    );

// C++ interface

// NOTE: AT_ASSERT has become AT_CHECK on master after 0.4.
#define CHECK_CUDA(x) AT_ASSERTM(x.type().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) AT_ASSERTM(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

torch::Tensor GaussianKME_forward(
    torch::Tensor input_X,
    torch::Tensor input_Y,
    torch::Tensor sigma //Is not a tensor, use a scalar template for it (later)
    ){
  CHECK_INPUT(input_X);
  CHECK_INPUT(input_Y);
  return GaussianKME_cuda_forward(input_X, input_Y, sigma);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("Gaussian_KME_forward", &GaussianKME_forward, "Gaussian KME forward (CUDA)");
}