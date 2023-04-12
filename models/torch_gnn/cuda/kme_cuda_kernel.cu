#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

template <typename scalar_t, int dims>
using PackedAccessor =
    torch::PackedTensorAccessor32<scalar_t, dims, torch::RestrictPtrTraits>;
#define N_THREADS 32 // Number of threads per block = 1024 = 32*32

template <typename scalar_t>
__device__ __forceinline__ scalar_t gaussian_kernel(
    const PackedAccessor<scalar_t, 3> input_X,
    const PackedAccessor<scalar_t, 3> input_Y,
    scalar_t sigma,
    const int batch_X_id, const int batch_Y_id, const int atms_X_id, const int atms_Y_id, const int feats){
    scalar_t norm_sq = 0.0;
    for (long i = 0; i < feats; i++){
        norm_sq += (input_X[batch_X_id][atms_X_id][i]-input_Y[batch_Y_id][atms_Y_id][i])*(input_X[batch_X_id][atms_X_id][i]-input_Y[batch_Y_id][atms_Y_id][i]);
    }
    return exp(-norm_sq/(2*sigma*sigma));
}

template <typename scalar_t>
__global__ void gaussian_kme_cuda_kernel(
    const PackedAccessor<scalar_t, 3> input_X,
    const PackedAccessor<scalar_t, 3> input_Y,
    scalar_t sigma,
    PackedAccessor<scalar_t, 2> kernel_matrix,
    const int batch_X, const int batch_Y, const int atms_X, const int atms_Y, const int feats){
    
    const int batch_row = blockIdx.x, batch_col = blockIdx.y, 
              thread_row = threadIdx.x, thread_col = threadIdx.y;
    __shared__ scalar_t kernel_elem[N_THREADS*N_THREADS];
    
    // Initialize shared memory
    int elem_idx = thread_row + thread_col*N_THREADS;
    kernel_elem[elem_idx] = 0.;
    __syncthreads();

    for (long i_row = thread_row; i_row < atms_X; i_row += blockDim.x){
        for (long i_col = thread_col; i_col < atms_Y; i_col += blockDim.y){    
            kernel_elem[elem_idx] += gaussian_kernel(input_X, input_Y, sigma, batch_row, batch_col, i_row, i_col, feats);
        }
    }
    __syncthreads();
    if ((thread_row == 0)&&(thread_col == 0)){
        scalar_t reduce_sum = 0;
        for (int index = 0; index < N_THREADS*N_THREADS; ++index) {
            reduce_sum += kernel_elem[index];
        }
        reduce_sum /= (scalar_t) (atms_X*atms_Y);
        kernel_matrix[batch_row][batch_col] += reduce_sum;
    }  
}

template <typename scalar_t>
__global__ void gaussian_kme_cuda_kernel_backward(
    PackedAccessor<scalar_t, 3> grad,
    scalar_t sigma,
    const PackedAccessor<scalar_t, 2> grad_out,
    const PackedAccessor<scalar_t, 3> input_X,
    const PackedAccessor<scalar_t, 3> input_Y,
    const int batch_X, const int batch_Y, const int atms_X, const int atms_Y, const int feats){
        
    int flatten_tr_id = threadIdx.x + threadIdx.y*blockDim.x; //row-major flattening of the thread block
    
    int T_x_id = blockIdx.x;
    int n_x_id = blockIdx.y;

    int num_T_blocks = gridDim.x;
    int num_n_blocks = gridDim.y;
    
    __shared__ scalar_t kernel_tmp[N_THREADS*N_THREADS];
    kernel_tmp[flatten_tr_id] = 0;
    
    for (int T_block = 0; T_block < num_T_blocks; T_block++){
        for (int n_block = 0; n_block < num_n_blocks; n_block++ ){
            int T_y_id = blockDim.x * T_block + threadIdx.x;
            int n_y_id = blockDim.y * n_block + threadIdx.y;
            //Tiling along input_Y
            if ((T_y_id < batch_Y)&&(n_y_id < atms_Y)){
                kernel_tmp[flatten_tr_id] = gaussian_kernel(input_X, input_Y, sigma, T_x_id, T_y_id, n_x_id, n_y_id, feats);
            }
            __syncthreads();
            for (int feats_id = 0; feats_id < feats; feats_id++){
                grad[T_x_id][n_x_id][feats_id] += kernel_tmp[flatten_tr_id] * (input_X[T_x_id][n_x_id][feats_id] - input_Y[T_y_id][n_y_id][feats_id]) * grad_out[T_x_id][T_y_id];
            }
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

torch::Tensor gaussian_kme_cuda_backward(torch::Tensor input_X, torch::Tensor input_Y, torch::Tensor sigma, torch::Tensor grad_out) {
    const int batch_X = input_X.size(0), batch_Y = input_Y.size(0), 
              atms_X = input_X.size(1), atms_Y = input_Y.size(1), 
              feats = input_X.size(2);
    
    const dim3 block(N_THREADS, N_THREADS);
    const dim3 grid(batch_X, atms_X);

    auto grad_X = torch::zeros_like(input_X);
    AT_DISPATCH_FLOATING_TYPES(
        input_X.type(), "gaussian_kme_cuda_backward", ([&] {
            scalar_t casted_sigma = sigma.item<scalar_t>();
            gaussian_kme_cuda_kernel_backward<scalar_t><<<grid, block>>>(
                grad_X.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>(),
                casted_sigma,
                grad_out.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
                input_X.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>(),
                input_Y.packed_accessor32<scalar_t,3,torch::RestrictPtrTraits>(),
                batch_X, batch_Y, atms_X, atms_Y, feats);
            })
        );
    return grad_X;
}