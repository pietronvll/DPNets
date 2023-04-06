#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

template <typename scalar_t, int dims>
using PackedAccessor =
    torch::PackedTensorAccessor32<scalar_t, dims, torch::RestrictPtrTraits>;
#define N_THREADS 16

template <typename scalar_t>
__global__ void gaussian_kme_cuda_kernel(
    PackedAccessor<scalar_t, 3> input_X,
    PackedAccessor<scalar_t, 3> input_Y,
    scalar_t sigma,
    PackedAccessor<scalar_t, 2> kernel_matrix,
    const int batch_X, const int batch_Y, const int atms_X, const int atms_Y, const int feats){
    
    const int batch_row = blockIdx.x, batch_col = blockIdx.y, 
              thread_row = threadIdx.x, thread_col = threadIdx.y;
    __shared__ scalar_t kernel_elem[N_THREADS*N_THREADS];
    
    // Initialize shared memory
    int elem_idx = thread_row*N_THREADS + thread_col;
    kernel_elem[elem_idx] = 0.;
    __syncthreads();

    if ((batch_row < batch_X)&&(batch_col < batch_Y) ){
        for (long i_row = thread_row; i_row < atms_X; i_row += blockDim.x){
            for (long i_col = thread_col; i_col < atms_Y; i_col += blockDim.y){         
                scalar_t norm_sq = 0.0;
                for (long i = 0; i < feats; i++){
                    scalar_t x = input_X[batch_row][i_row][i];
                    scalar_t y = input_Y[batch_col][i_col][i];
                    norm_sq += (x-y)*(x-y);
                }
                atomicAdd(&kernel_elem[elem_idx], exp(-norm_sq/(2*sigma*sigma)));
            }
        }
        __syncthreads();
        if ((thread_row == 0)&&(thread_col == 0)){
            scalar_t reduce_sum = 0;
            for (int index = 0; index < N_THREADS*N_THREADS; ++index) {
                reduce_sum += kernel_elem[index];
            }
            reduce_sum /= (scalar_t) (atms_X*atms_Y);
            atomicAdd(&kernel_matrix[batch_row][batch_col], reduce_sum);
        }    
    }
}

torch::Tensor gaussian_kme_cuda(torch::Tensor input_X, torch::Tensor input_Y, torch::Tensor sigma){
    
    const int batch_X = input_X.size(0), batch_Y = input_Y.size(0), 
              atms_X = input_X.size(1), atms_Y = input_Y.size(1), 
              feats = input_X.size(2);
    
    const dim3 block(N_THREADS, N_THREADS);
    const dim3 grid(batch_X, batch_Y);

    auto options = torch::TensorOptions().dtype(input_X.dtype()).device(torch::kCUDA, input_X.device().index());
    auto kernel_matrix = torch::zeros({batch_X, batch_Y}, options);

    AT_DISPATCH_FLOATING_TYPES(
        input_X.type(), "gaussian_kme_cuda", ([&] {
            scalar_t casted_sigma = sigma.item<scalar_t>();
            gaussian_kme_cuda_kernel<scalar_t><<<grid, block>>>(
                input_X.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>(),
                input_Y.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>(),
                casted_sigma,
                kernel_matrix.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
                batch_X, batch_Y, atms_X, atms_Y, feats);
            })
        );  
    return kernel_matrix;
}
