from torch.autograd import Function
import KME_cuda

class GaussianKME(Function):
    @staticmethod
    def forward(ctx, input_X, input_Y, sigma):
        return KME_cuda.gaussian_KME_forward(input_X, input_Y)
    
    @staticmethod
    def backward(ctx, grad_K):
        d_input_X, d_input_Y = KME_cuda.gaussian_KME_backward(grad_K.contiguous())
        return d_input_X, d_input_Y, None #Not taking derivative wrt sigma