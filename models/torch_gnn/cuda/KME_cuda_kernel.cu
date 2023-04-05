#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

namespace {
template <typename scalar_t>
__global__ void GaussianKME_cuda_forward_kernel(
    const torch::PackedTensorAccessor<scalar_t,3,torch::RestrictPtrTraits,size_t> input_X,
    const torch::PackedTensorAccessor<scalar_t,3,torch::RestrictPtrTraits,size_t> input_Y,
    scalar_t sigma,
    torch::PackedTensorAccessor<scalar_t,2,torch::RestrictPtrTraits,size_t> kernel_matrix
) {
    const int row_idx = blockIdx.x;
    const int col_idx = blockIdx.y;
    const int thread_idx_row = threadIdx.x;
    const int thread_idx_col = threadIdx.y;
    const int feature_size = input_X.size(2);
    const int X_size = input_X.size(0);
    const int Y_size = input_Y.size(0);
    const int X_atoms = input_X.size(1);
    const int Y_atoms = input_Y.size(1);

    if ((row_idx < X_size)&&(col_idx < Y_size) ){
        scalar_t kernel_elem = 1.0;
        for (int i_row = thread_idx_row; i_row < X_atoms; i_row += blockDim.x){
            for (int i_col = thread_idx_col; i_col < Y_atoms; i_col += blockDim.y){
                scalar_t norm_sq = 0.0;
                for (int i = 0; i < feature_size; i++){
                    norm_sq += (input_X[row_idx][i_row][i] - input_Y[col_idx][i_col][i])*(input_X[row_idx][i_row][i] - input_Y[col_idx][i_col][i]);
                }
                kernel_elem += exp(-norm_sq/(2*sigma*sigma));
            }
        }
        kernel_matrix[row_idx][col_idx] = kernel_elem;
    }
}
}

torch::Tensor GaussianKME_cuda_forward(
    torch::Tensor input_X,
    torch::Tensor input_Y,
    torch::Tensor sigma 
    ){
        const auto batch_size_X = input_X.size(0);
        const auto batch_size_Y = input_Y.size(0);
        auto kernel_matrix = torch::ones({batch_size_X, batch_size_Y}, torch::dtype(input_X.dtype()).device(input_X.device()));
        const int n_threads = 512;
        const dim3 block(n_threads,n_threads);
        const dim3 grid((batch_size_X + n_threads - 1) / n_threads, (batch_size_Y + n_threads - 1) / n_threads);

        AT_DISPATCH_FLOATING_TYPES(input_X.type(), "cuda_forward", ([&] {
        scalar_t casted_sigma = sigma.item<scalar_t>();
        GaussianKME_cuda_forward_kernel<scalar_t><<<grid, block>>>(
        input_X.packed_accessor<scalar_t,3,torch::RestrictPtrTraits,size_t>(),
        input_Y.packed_accessor<scalar_t,3,torch::RestrictPtrTraits,size_t>(),
        casted_sigma,
        kernel_matrix.packed_accessor<scalar_t,2,torch::RestrictPtrTraits,size_t>()
        );
        }));
        return kernel_matrix;
}
