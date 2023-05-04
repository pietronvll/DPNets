from typing import Optional
import torch
from einops import einsum
from kooplearn.torch.typing import RealLinalgDecomposition
from koopnet.torch.DPL import linear_kernel_mean_embedding

def batch_predict(model:torch.nn.Module, estimator: RealLinalgDecomposition, X_test: torch.Tensor, Y_train: torch.Tensor, phi_X_train: torch.Tensor, rank: Optional[int] = None) -> torch.Tensor:
    """Predicts the output of a batch of data.

    Args:
        estimator (RealLinalgDecomposition): The estimator to use.
        Y_train (torch.Tensor): The training output.
        phi_X_train (torch.Tensor): The training input.
        phi_X_test (torch.Tensor): The test input.

    Returns:
        torch.Tensor: The predicted output.
    """
    if rank is not None:
        _, idxs = torch.topk(estimator.values, rank)
        U = (estimator.vectors)[:, idxs]
    else:
        U = estimator.vectors
    phi_X_test = linear_kernel_mean_embedding(model(X_test))

    Y_pred = einsum(
        phi_X_test,
        U,
        U.T,
        phi_X_train,
        Y_train,
        "m d_in, d_in r, r d_out, n d_out, n s dim -> m s dim"
    )
    num_data = float(Y_train.shape[0])
    return (num_data**-1)*Y_pred

def multi_step_batch_predict(steps: int, model:torch.nn.Module, estimator: RealLinalgDecomposition, X_test: torch.Tensor, Y_train: torch.Tensor, phi_X_train: torch.Tensor, rank: Optional[int] = None) -> torch.Tensor:
    Y_pred = batch_predict(model, estimator, X_test, Y_train, phi_X_train, rank)
    for step in range(1, steps):
        Y_pred = batch_predict(model, estimator, Y_pred, Y_train, phi_X_train, rank)
    return Y_pred

def mae(Y_pred: torch.Tensor, Y_test: torch.Tensor) -> torch.Tensor:
    """Computes the mean absolute error.

    Args:
        Y_pred (torch.Tensor): The predicted output.
        Y_test (torch.Tensor): The test output.

    Returns:
        torch.Tensor: The mean absolute error.
    """
    return torch.mean(torch.abs(Y_pred[..., 0] - Y_test[..., 0])) #Preedicting only the first feature

def rmse(Y_pred: torch.Tensor, Y_test: torch.Tensor) -> torch.Tensor:
    """Computes the root mean squared error.

    Args:
        Y_pred (torch.Tensor): The predicted output.
        Y_test (torch.Tensor): The test output.

    Returns:
        torch.Tensor: The root mean squared error.
    """
    return torch.sqrt(torch.mean((Y_pred[..., 0] - Y_test[..., 0])**2)) #Preedicting only the first feature

def mape(Y_pred: torch.Tensor, Y_test: torch.Tensor) -> torch.Tensor:
    """Computes the mean absolute percentage error.

    Args:
        Y_pred (torch.Tensor): The predicted output.
        Y_test (torch.Tensor): The test output.

    Returns:
        torch.Tensor: The mean absolute percentage error.
    """
    return torch.mean(torch.abs((Y_pred[..., 0] - Y_test[..., 0])/Y_test[..., 0])) #Preedicting only the first feature


