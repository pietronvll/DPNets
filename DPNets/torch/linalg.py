import torch

def spd_neg_pow(M: torch.Tensor, exponent: float = -1.0, epsilon: float = 1e-6, strategy: str = 'trunc') -> torch.Tensor:
    """
    Truncated eigenvalue decomposition of A
    """
    w, v = torch.linalg.eigh(M)
    if strategy == 'trunc':
        inv_w = torch.where(w > epsilon, w**exponent, 0.0)
        v = torch.where(w > epsilon, v, 0.0)
    elif strategy == 'tikhonov':
        inv_w = (w + epsilon)**exponent
    else:
        raise NotImplementedError(f"Strategy {strategy} not implemented")
    return torch.linalg.multi_dot([v, torch.diag(inv_w), v.T])
