import torch
from DPNets.torch.linalg import spd_neg_pow

def DPNets_P(
    in_cov: torch.Tensor,
    out_cov: torch.Tensor,
    cross_cov: torch.Tensor,
    epsilon: float = 1e-6
    ) -> float:
    if epsilon == 0:
        M = torch.linalg.multi_dot([torch.linalg.pinv(in_cov), cross_cov, torch.linalg.pinv(out_cov), cross_cov.T])
        return -1.0*torch.trace(M)
    else:
        inv_sqrt_in = spd_neg_pow(in_cov, exponent=-0.5, epsilon = epsilon)
        inv_sqrt_out = spd_neg_pow(out_cov, exponent=-0.5, epsilon = epsilon)
        M = torch.linalg.multi_dot([inv_sqrt_in, cross_cov, inv_sqrt_out])
        return torch.linalg.matrix_norm(M, ord='fro')**2

def DPNets_S(in_cov: torch.Tensor, out_cov: torch.Tensor, cross_cov: torch.Tensor) -> torch.Tensor:
    return torch.linalg.matrix_norm(cross_cov, ord='fro')**2 / (torch.linalg.matrix_norm(in_cov, ord=2) * torch.linalg.matrix_norm(out_cov, ord=2))

def DPNets_continuous_P(cov: torch.Tensor, dCov: torch.Tensor, epsilon=1e-6):
    estimator = torch.matmul(spd_neg_pow(cov, epsilon = epsilon), dCov)
    return torch.trace(estimator)

def vn_metric_reg(cov: torch.Tensor, reg: float = 1, epsilon: float = 1e-6) -> float:
    # Metric regularization based on Von Neumann entropy
    vals = torch.linalg.eigvalsh(cov)
    vals = torch.where(vals > epsilon, vals, 0)
    return reg * torch.mean(1 - vals - torch.special.entr(vals))

def fro_metric_reg(cov: torch.Tensor, reg: float = 1) -> float:
    # Metric regularization based on squared Frobenius norm
    return reg * torch.linalg.matrix_norm(cov - torch.eye(cov.shape[0]), ord='fro')**2

def chapman_kolmogorov_reg(cov_01: torch.Tensor, cov_12: torch.Tensor, cov_02: torch.Tensor, reg: float = 1) -> float:
    approx_cov_12 = torch.matmul(cov_01, cov_12)
    return reg * torch.linalg.matrix_norm(approx_cov_12 - cov_02, ord='fro')**2
