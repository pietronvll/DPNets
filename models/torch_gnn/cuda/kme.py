import torch
from torch.autograd import Function
from typing import Optional, Union

import kme_cuda

class _GaussianKME(Function):
    @staticmethod
    def forward(ctx, input_X, input_Y, sigma):
        result = kme_cuda.gaussian_kme(input_X, input_Y, sigma)
        ctx.save_for_backward(input_X, input_Y, sigma)
        return result
    
    @staticmethod
    def backward(ctx, grad_K):
        input_X, input_Y, sigma = ctx.saved_variables
        grad_X = kme_cuda.gaussian_kme_backward(input_X, input_Y, sigma, grad_K.contiguous())
        grad_Y = kme_cuda.gaussian_kme_backward(input_Y, input_X, sigma, grad_K.T.contiguous())
        return grad_X, grad_Y, None #Not taking derivative wrt sigma

def dumb_gaussian_kme(x, y, sigma):
    """
    Calculate the Gaussian mean embedding kernel between two sets of points.
    Parameters:
        x (torch.Tensor): A 3-dimensional tensor representing a set of t sets of n d-dimensional points.
        y (torch.Tensor): A 3-dimensional tensor representing a set of l sets of m d-dimensional points.
        sigma (float): The standard deviation of the Gaussian kernel used when calculating the kernel.
    Returns:
        torch.Tensor: A 2-dimensional tensor representing the kernel matrix of size t x l.
    """
    t, n, d = x.shape
    l, m, d = y.shape
    x = x.reshape(t * n, d)
    y = y.reshape(l * m, d)
    pwise_dist = torch.cdist(x, y, p=2)
    if sigma is None:
        sigma = torch.median(pwise_dist)
    K = torch.exp(-pwise_dist**2 / (2 * sigma**2))
    K = K.reshape(t, n, l, m).sum(axis=(1, 3)) / (n * m)
    return K

def median_heuristic(x, y):
    return torch.median(torch.cdist(x, y, p=2))

def gaussian_kme(input_X, input_Y, sigma: Optional[Union[torch.Tensor, float]] = None, _memory_efficient: bool = True):
    if sigma is None:
        sigma = median_heuristic(input_X, input_Y)
    if not torch.is_tensor(sigma):
        sigma = torch.tensor(sigma)
    if _memory_efficient:
        return _GaussianKME.apply(input_X, input_Y, sigma)
    else:
        return dumb_gaussian_kme(input_X, input_Y, sigma)