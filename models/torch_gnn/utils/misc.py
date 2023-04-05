import torch
from jaxtyping import Float
from typing import Optional

def median_heuristic(x, y):
    return torch.median(torch.cdist(x, y, p=2))

def fro_norm(M:Float[torch.Tensor, 'd d']) -> Float:
     return torch.linalg.norm(M, ord='fro')

def inv_sqrt(M:Float[torch.Tensor, 'd d'], epsilon:float=1e-6, strategy:str = 'tikhonov') -> Float[torch.Tensor, 'd d']:
     vals, vecs = torch.linalg.eigh(M)
     if strategy == 'tikhonov':
          inv_sqrt_vals = torch.diag((vals + epsilon)**(-0.5))
     elif strategy == 'trunc':     
          inv_sqrt_vals = torch.diag(torch.clip(vals, a_min=epsilon)**(-0.5))
     return torch.linalg.multi_dot([vecs.T, inv_sqrt_vals, vecs]) 

#Thanks Isak!
def gaussian_mean_embedding_kernel(x:Float[torch.Tensor, "T n d"], y:Float[torch.Tensor, "T n d"], sigma: Optional[float]):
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

def memory_limited_gaussian_mean_embedding_kernel(x:Float[torch.Tensor, "T n d"], y:Float[torch.Tensor, "T n d"], sigma=None, chunksize = 128):
    x_split = torch.split(torch.arange(x.shape[0]), chunksize)
    y_split = torch.split(torch.arange(y.shape[0]), chunksize)
    K = torch.zeros((x.shape[0], y.shape[0]), dtype = x.dtype, device = x.device)
    for i in x_split:
        for j in y_split:
            K[i[:, None], j[None,:]] = gaussian_mean_embedding_kernel(x[i], y[j], sigma)
    return K

def VAMP_2_score(
    in_K: Float[torch.Tensor, 'd d'],
    out_K: Float[torch.Tensor, 'd d'],
    cross_K: Float[torch.Tensor, 'd d'],
    strategy: str = 'tikhonov'
    ) -> Float:
    if strategy == 'pinv':
        M = torch.linalg.multi_dot([torch.linalg.pinv(in_K), cross_K, torch.linalg.pinv(out_K), cross_K.T])
        return -1.0*torch.trace(M)
    else:
        M = torch.linalg.multi_dot([inv_sqrt(in_K, strategy=strategy), cross_K, inv_sqrt(out_K, strategy=strategy)])
        return -1.0*fro_norm(M)**2

def reVAMP_score(
    in_K: Float[torch.Tensor, 'd d'],
    out_K: Float[torch.Tensor, 'd d'],
    cross_K: Float[torch.Tensor, 'd d'],
    vn_reg: float = 1.0
    ) -> Float:
    in_vals = torch.linalg.eigvalsh(in_K)
    in_vals = in_vals.clamp(min=0)
    out_vals = torch.linalg.eigvalsh(out_K)
    out_vals = out_vals.clamp(min=0)
    
    obj = (fro_norm(cross_K)**2)/(in_vals.max()*out_vals.max())
    reg = vn_reg*(von_neumann_divergence(in_vals) + von_neumann_divergence(out_vals))
    return -1.0*(obj - reg) #added -1 to make it a loss

def von_neumann_divergence(clipped_eigh: Float[torch.Tensor, 'd']) -> Float:
    """Return the von Neumann divergence between a matrix C, whose eigenvalues (clipped from below to 0) are given by clipped_eigh, and the identity matrix.

    Args:
        clipped_eigh (Float[torch.Tensor, &#39;d&#39;]): _description_

    Returns:
        Float: _description_
    """
    return -1.0*torch.sum(torch.special.entr(clipped_eigh) + clipped_eigh) + clipped_eigh.shape[0]
