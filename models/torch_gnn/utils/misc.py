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
    elif strategy == 'clip':     
        inv_sqrt_vals = torch.diag(torch.clip(vals, min=epsilon)**(-0.5))
    elif strategy == 'trunc':
        mask = vals > epsilon
        inv_sqrt_vals = torch.diag(vals[mask]**(-0.5))
        vecs = vecs[:, mask]
    return torch.linalg.multi_dot([vecs, inv_sqrt_vals, vecs.T]) 

def VAMP_2_loss(
    in_K: Float[torch.Tensor, 'd d'],
    out_K: Float[torch.Tensor, 'd d'],
    cross_K: Float[torch.Tensor, 'd d'],
    strategy: str = 'tikhonov',
    epsilon: float = 1e-6
    ) -> Float:
    if strategy == 'pinv':
        M = torch.linalg.multi_dot([torch.linalg.pinv(in_K), cross_K, torch.linalg.pinv(out_K), cross_K.T])
        return -1.0*torch.trace(M)
    else:
        M = torch.linalg.multi_dot([inv_sqrt(in_K, strategy=strategy, epsilon=epsilon), cross_K, inv_sqrt(out_K, strategy=strategy, epsilon = epsilon)])
        return -1.0*fro_norm(M)**2

def reVAMP_loss(
    in_K: Float[torch.Tensor, 'd d'],
    out_K: Float[torch.Tensor, 'd d'],
    cross_K: Float[torch.Tensor, 'd d'],
    dim: Optional[int] = None,
    reg: float = 1.0,
    reg_strategy: str = 'quadratic'
    ) -> Float:
    in_vals = torch.linalg.eigvalsh(in_K)
    in_vals = in_vals.clamp(min=0).sort(descending=True).values
    out_vals = torch.linalg.eigvalsh(out_K)
    out_vals = out_vals.clamp(min=0).sort(descending=True).values

    if dim is not None:
        svals = torch.linalg.svdvals(cross_K)[:dim]
        in_vals = in_vals[:dim]
        out_vals = out_vals[:dim]
        obj = (svals**2).sum()/(in_vals[0]*out_vals[0]) #in_vals and out_vals are sorted in descending order
    else:
        obj = (fro_norm(cross_K)**2)/(in_vals[0]*out_vals[0]) #in_vals and out_vals are sorted in descending order
    
    if reg_strategy == 'von_neumann':
        reg_term = reg*(von_neumann_divergence(in_vals) + von_neumann_divergence(out_vals))
    elif reg_strategy == 'quadratic':
        _in = (in_vals - 1.0).square().sum()
        _out = (out_vals - 1.0).square().sum()
        reg_term = reg*0.5*(_in + _out)
    else:
        raise ValueError('reg_strategy must be either "von_neumann" or "quadratic"')
    return -1.0*(obj - reg_term) #added -1 to make it a loss

def von_neumann_divergence(clipped_eigh: Float[torch.Tensor, 'd']) -> Float:
    """Return the von Neumann divergence between a matrix C, whose eigenvalues (clipped from below to 0) are given by clipped_eigh, and the identity matrix.

    Args:
        clipped_eigh (Float[torch.Tensor, &#39;d&#39;]): _description_

    Returns:
        Float: _description_
    """
    return -1.0*torch.sum(torch.special.entr(clipped_eigh) + clipped_eigh) + clipped_eigh.shape[0]

def linear_kernel_mean_embedding(X: Float[torch.Tensor, 'T n d']) -> Float[torch.Tensor, 'T d']:
    return X.mean(dim=1)
