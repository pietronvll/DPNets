#include <torch/extension.h>
#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {
template <typename scalar_t>
__global__ void GaussianKME_cuda_forward_kernel(
    const torch::PackedTensorAccessor32<scalar_t,3,torch::RestrictPtrTraits> input_X,
    const torch::PackedTensorAccessor32<scalar_t,3,torch::RestrictPtrTraits> input_Y,
    scalar_t sigma,
    torch::PackedTensorAccessor32<scalar_t,2,torch::RestrictPtrTraits> kernel_matrix,
    const int feature_size,
    const int X_size,
    const int Y_size,
    const int X_atoms,
    const int Y_atoms
) {
    const int batch_row = blockIdx.x;
    const int batch_col = blockIdx.y;
    const int thread_idx_row = threadIdx.x;
    const int thread_idx_col = threadIdx.y;
    scalar_t kernel_elem = 0.0;
    scalar_t norm_sq = 0.0;

    if ((batch_row < X_size)&&(batch_col < Y_size) ){
        kernel_elem = 0.0;
        for (int i_row = thread_idx_row; i_row < X_atoms; i_row += blockDim.x){
            for (int i_col = thread_idx_col; i_col < Y_atoms; i_col += blockDim.y){
                norm_sq = 0.0;
                for (int i = 0; i < feature_size; i++){
                    norm_sq += (input_X[batch_row][i_row][i] - input_Y[batch_col][i_col][i])*(input_X[batch_row][i_row][i] - input_Y[batch_col][i_col][i]);
                }
                kernel_elem += exp(-norm_sq/(2*sigma*sigma));
            }
        }
        kernel_matrix[batch_row][batch_col] = kernel_elem;
    }
    kernel_matrix[0][0] = 10000.0;
}
}

torch::Tensor GaussianKME_cuda_forward(
    torch::Tensor input_X,
    torch::Tensor input_Y,
    torch::Tensor sigma){
        const long batch_size_X = input_X.size(0);
        const long batch_size_Y = input_Y.size(0);

        const long feature_size = input_X.size(2);
        const long X_size = input_X.size(0);
        const long Y_size = input_Y.size(0);
        const long X_atoms = input_X.size(1);
        const long Y_atoms = input_Y.size(1);
        
        const size_t n_threads = 512;
        const dim3 block(n_threads,n_threads);
        const dim3 grid((batch_size_X + n_threads - 1) / n_threads, (batch_size_Y + n_threads - 1) / n_threads);

        auto options = torch::TensorOptions().dtype(input_X.dtype()).device(
            torch::kCUDA, input_Y.device().index());
        auto kernel_matrix = torch::empty({batch_size_X, batch_size_Y}, options);

        AT_DISPATCH_FLOATING_TYPES(input_X.type(), "cuda_forward", ([&] {
        scalar_t casted_sigma = sigma.item<scalar_t>();
        GaussianKME_cuda_forward_kernel<scalar_t><<<grid, block>>>(
        input_X.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>(),
        input_Y.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>(),
        casted_sigma,
        kernel_matrix.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
        feature_size,
        X_size,
        Y_size,
        X_atoms,
        Y_atoms
        );
        }));
        return kernel_matrix;
}
