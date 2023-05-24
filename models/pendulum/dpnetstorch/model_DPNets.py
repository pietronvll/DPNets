import copy

import numpy as np
import torch
from torch import nn

from dpnetstorch.utils import inverse_sqrt_matrix, get_r_singular_value_truncation


class ConcatenatedModel(nn.Module):
    def __init__(self, module):
        super(ConcatenatedModel, self).__init__()
        self.module = module

    def forward(self, x):
        output = self.module(x)
        ones = torch.ones_like(output[..., :1])
        output = torch.cat((output, ones), dim=-1)
        return output


def gaussian_init_(n_units, std=1):    
    sampler = torch.distributions.Normal(torch.Tensor([0]), torch.Tensor([std/n_units]))
    Omega = sampler.sample((n_units, n_units))[..., 0]  
    return Omega


class encoderNet(nn.Module):
    def __init__(self, m, n, b, ALPHA = 1, concat_input=False):
        super(encoderNet, self).__init__()
        self.N = m * n
        self.tanh = nn.Tanh()
        self.concat_input=concat_input

        self.fc1 = nn.Linear(self.N, 16*ALPHA)
        self.fc2 = nn.Linear(16*ALPHA, 16*ALPHA)
        self.fc3 = nn.Linear(16*ALPHA, b)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)          

    def forward(self, x):
        z = x.view(-1, self.N)
        z = self.tanh(self.fc1(z))
        z = self.tanh(self.fc2(z))
        z = self.fc3(z)

        if self.concat_input:
            z = torch.cat([z, x], dim=-1)

        return z


class DPNet(nn.Module):
    def __init__(self, m, n, b, alpha = 1, remove_mean=False,
                 concat_input=False, prediction_mode='decoder', encoder: torch.nn.Module =None,
                 different_lobes=False, concat_ones=False, r_RRR=None):
        super(DPNet, self).__init__()
        self.remove_mean = remove_mean
        self.concat_input = concat_input
        self.prediction_mode = prediction_mode
        self.r_RRR = r_RRR


        if encoder is  None:
            self.lobe_x = encoderNet(m, n, b, ALPHA = alpha, concat_input=concat_input)
        else:
            self.lobe_x = encoder

        if concat_ones:
            self.lobe_x = ConcatenatedModel(self.lobe_x)

        if not different_lobes:
            self.lobe_y = self.lobe_x
        else:
            self.lobe_y = copy.deepcopy(self.lobe_x)

        self.L = None
        self.RV = None
        self.V = None
        self.dynamics = None
        self.decoder_matrix = None
        self.c00 = None
        self.ctt = None
        self.c0t = None
        self.out_x_mean = 0.
        self.out_y_mean = 0.

    def predict(self, data_x, n_steps=1):
        self.eval()
        if self.prediction_mode == 'onestepreg':
            x = data_x
            for _ in range(n_steps):
                out_x = self.lobe_x(x) - self.out_x_mean  # embedd data in latent space
                x = out_x @ self.decoder_matrix
                yield x
        elif self.prediction_mode == 'onestep':
            out_x = self.lobe_x(data_x) - self.out_x_mean  # embedd data in latent space
            for i in range(n_steps):
                out_x = out_x if i == 0 else out_x @ self.dynamics
                yield out_x @ self.decoder_matrix
        elif self.prediction_mode == 'decoder':
            out_x = self.lobe_x(data_x) - self.out_x_mean  # embedd data in latent space
            for _ in range(n_steps):
                out_x = out_x @ self.dynamics
                yield out_x @ self.decoder_matrix
        elif self.prediction_mode == 'decoder_autoreg':
            x = data_x
            for _ in range(n_steps):
                out_x = self.lobe_x(x) - self.out_x_mean  # embedd data in latent space
                x = out_x @ self.dynamics @ self.decoder_matrix
                yield x
        else:
            raise NotImplementedError

    def dynamics_init(self, out_x, out_y):
        self.eval()
        with torch.no_grad():
            c00, c0t, ctt = covariances(out_x, out_y, remove_mean=self.remove_mean)
            self.c00 = c00
            self.ctt = ctt
            self.c0t = c0t
            if self.r_RRR is None:
                self.dynamics = torch.pinverse(c00) @ c0t
            else:
                gamma = 1e-6
                c00_gamma = c00 + gamma * torch.eye(c00.shape[0]).to(c00.get_device())

                r_trunc_part = get_r_singular_value_truncation(inverse_sqrt_matrix(c00_gamma) @ c0t, r=self.r_RRR)
                self.dynamics = inverse_sqrt_matrix(c00_gamma) @ r_trunc_part


    def predictor_init(self, data_x, data_y):
        self.eval()
        with torch.no_grad():
            out_x = self.lobe_x(data_x)
            out_y = self.lobe_x(data_y)

            n = out_x.shape[0] if not self.remove_mean else out_x.shape[0] - 1

            if self.remove_mean:
                self.out_x_mean = out_x.mean(dim=0).unsqueeze(0)
                self.out_y_mean = out_y.mean(dim=0).unsqueeze(0)
                out_x = out_x - out_x.mean(dim=0, keepdim=True)
                out_y = out_y - out_y.mean(dim=0, keepdim=True)

            c00, c0t, ctt = covariances(out_x, out_y, remove_mean=self.remove_mean)
            if self.prediction_mode == 'onestepreg' or self.prediction_mode == 'onestep':
                self.decoder_matrix = torch.pinverse(c00) @ ((out_x.t() @ data_y)/n)  # n_eigvalues x n_state
            elif self.prediction_mode == 'decoder' or self.prediction_mode == 'decoder_autoreg':
                self.decoder_matrix = torch.pinverse(ctt) @ ((out_y.t() @ data_y)/n)  # n_eigvalues x n_state

            self.dynamics_init(out_x, out_y)
            self.L, self.V = torch.linalg.eig(self.dynamics)
            self.RV = torch.inverse(self.V)

    def get_koopman_eigendec(self):
        assert self.dynamics is not None
        # if hasattr(model.dynamics, 'dynamics'):
        A = self.dynamics.cpu().data.numpy()
        # A =  model.module.test.data.cpu().data.numpy()
        w, v = np.linalg.eig(A)
        return w, v

    def forward(self, x):
        return self.lobe_x(x)

    def get_state_probabilities(self, x):
        self.eval()
        with torch.no_grad():
            return self.lobe_x(x).cpu().numpy()

    def get_eigenfunctions(self, x):
        assert self.V is not None
        return self.lobe_x(x).type(torch.complex64) @ self.V


# the following function has been taken from deeptime

def covariances(x: "torch.Tensor", y: "torch.Tensor", remove_mean: bool = True):
    """Computes instantaneous and time-lagged covariances matrices.

    Parameters
    ----------
    x : (T, n) torch.Tensor
        Instantaneous data.
    y : (T, n) torch.Tensor
        Time-lagged data.
    remove_mean: bool, default=True
        Whether to remove the mean of x and y.

    Returns
    -------
    cov_00 : (n, n) torch.Tensor
        Auto-covariance matrix of x.
    cov_0t : (n, n) torch.Tensor
        Cross-covariance matrix of x and y.
    cov_tt : (n, n) torch.Tensor
        Auto-covariance matrix of y.

    See Also
    --------
    deeptime.covariance.Covariance : Estimator yielding these kind of covariance matrices based on raw numpy arrays
                                     using an online estimation procedure.
    """
    assert x.shape == y.shape, "x and y must be of same shape"
    n = x.shape[0] if not remove_mean else x.shape[0]-1

    # Calculate the cross-covariance
    y_t = y.transpose(0, 1)
    x_t = x.transpose(0, 1)
    cov_01 = (x_t @ y)/n
    # Calculate the auto-correlations
    cov_00 = (x_t @ x)/n
    cov_11 = (y_t @ y)/n

    return cov_00, cov_01, cov_11


