from torch.autograd import Function
import KME_cuda

class GaussianKME(Function):
    @staticmethod
    def forward(ctx, input_X, input_Y, sigma, result):
        KME_cuda.GaussianKME_forward(input_X, input_Y, sigma, result)
        ctx.save_for_backward(result, sigma)
        return result
    
    @staticmethod
    def backward(ctx, grad_K):
        d_input_X, d_input_Y, sigma = ctx.saved_variables
        #Derivative of the gaussian kernel with respect to x
        d_kernel = -(d_input_X - d_input_Y)*grad_K/(sigma**2)
        return d_kernel, -d_kernel, None, None #Not taking derivative wrt sigma