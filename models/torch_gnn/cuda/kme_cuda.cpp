#include <torch/extension.h>

#include <vector>

// CUDA forward declarations
torch::Tensor gaussian_kme_cuda(
    torch::Tensor input_X,
    torch::Tensor input_Y,
    torch::Tensor sigma);

torch::Tensor gaussian_kme_cuda_backward(
  torch::Tensor input_X, 
  torch::Tensor input_Y, 
  torch::Tensor sigma, 
  torch::Tensor grad_out);
// C++ interface

// NOTE: AT_ASSERT has become AT_CHECK on master after 0.4.
#define CHECK_CUDA(x) AT_ASSERTM(x.type().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) AT_ASSERTM(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

torch::Tensor gaussian_kme(
    torch::Tensor input_X,
    torch::Tensor input_Y,
    torch::Tensor sigma){
  CHECK_INPUT(input_X);
  CHECK_INPUT(input_Y);
  return gaussian_kme_cuda(input_X, input_Y, sigma);
}

torch::Tensor gaussian_kme_backward(
  torch::Tensor input_X, 
  torch::Tensor input_Y, 
  torch::Tensor sigma, 
  torch::Tensor grad_out){
  CHECK_INPUT(input_X);
  CHECK_INPUT(input_Y);
  CHECK_INPUT(grad_out);
  return gaussian_kme_cuda_backward(input_X, input_Y, sigma, grad_out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gaussian_kme", &gaussian_kme, "Memory efficient Gaussian Kernel mean embedding (CUDA).");
  m.def("gaussian_kme_backward", &gaussian_kme_backward, "Backward pass for the ,emory efficient Gaussian Kernel mean embedding (CUDA).");
}