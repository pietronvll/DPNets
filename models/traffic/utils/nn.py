from typing import Any
import torch
import pytorch_lightning as pl
from koopnet.typing import JsonObj
import wandb

def random_walk_filter(adj_mat: torch.Tensor) -> torch.Tensor:
    out_degree = adj_mat.sum(1)
    inv_degree = torch.pow(out_degree, -1)
    inv_degree[torch.isinf(inv_degree)] = 0.
    return torch.diag(inv_degree).matmul(adj_mat).to_sparse()

def bidirectional_random_walk_filter(adj_mat: torch.Tensor) -> torch.Tensor:
    return [random_walk_filter(adj_mat), random_walk_filter(adj_mat.t())]

def bcov(in_feats: torch.Tensor, out_feats: torch.Tensor) -> torch.Tensor:
    #Both in_feats and out_feats have dimension (num_samples, batch, num_feats)
    N, B, D = in_feats.shape
    in_feats = in_feats.reshape(N*B, D)
    out_feats = out_feats.reshape(N*B, D)
    cov = torch.bmm(in_feats.unsqueeze(2), out_feats.unsqueeze(1)).reshape(N, B, D, D)
    return cov.mean(0)

def cross_bcov(feats: torch.Tensor, shift: int = 0) -> torch.Tensor:
    # feats.shape = [batch,window,d]
    if shift == 0:
        return bcov(feats, feats)
    else:
        #Rolling feats
        rolled_feats = torch.roll(feats, -shift, 1)[:, :-shift, :]
        return bcov(feats[:, :-shift, :], rolled_feats)

def stable_bpinv(covs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    evals, evecs = torch.linalg.eigh(covs)
    inv_cov = torch.zeros_like(covs)
    for i in range(covs.shape[0]):
        mask = evals[i] > eps
        inv_ev = torch.diag(1./evals[i][mask])
        inv_cov_i = torch.linalg.multi_dot([evecs[i][:, mask], inv_ev, evecs[i][:, mask].transpose(-1, -2)])
        inv_cov[i] = inv_cov_i
    return inv_cov

def ck_reg(cross_covs_1: torch.Tensor, cross_covs_2: torch.Tensor) -> torch.Tensor:
    ck_reg = torch.bmm(cross_covs_1[:-1], cross_covs_1[1:]) - cross_covs_2
    return torch.linalg.matrix_norm(ck_reg, ord='fro') # [window-2]

def metric_reg(covs: torch.Tensor) -> torch.Tensor:
    cov_eigvals = torch.linalg.eigvalsh(covs)
    cov_eigvals = cov_eigvals.clamp(min=0).sort(descending=True, dim=-1).values
    return torch.mean(1 - cov_eigvals - torch.special.entr(cov_eigvals), dim = -1) # [window]
    #return torch.mean(cov_eigvals**2, dim = -1)

def deepproj_loss(covs:torch.Tensor, cross_covs_1:torch.Tensor)-> torch.Tensor:
    op_norms = torch.linalg.matrix_norm(covs, ord=2)
    fro_norms = torch.linalg.matrix_norm(cross_covs_1, ord='fro')
    return -1*(fro_norms**2)/(op_norms[:-1]*op_norms[1:]) # [window-1]

def cca_loss(covs: torch.Tensor, cross_covs_1: torch.Tensor) -> torch.Tensor:
    cca_1 = torch.bmm(stable_bpinv(covs[:-1]), cross_covs_1)
    cca_2 = torch.bmm(stable_bpinv(covs[1:]), torch.transpose(cross_covs_1, -1, -2))
    cca = torch.bmm(cca_1, cca_2).diagonal(offset = 0, dim1=-2, dim2=-1)
    return -1*cca.sum(-1)

class KoopmanLin(pl.LightningModule):
    def __init__(self, configs: JsonObj, n_sensors: int, in_channels: int, optimizer: torch.optim.Optimizer, optim_kargs: dict[str, Any]):
        super().__init__()
        self.n_sensors = n_sensors
        self.configs = configs
        self.out_channels = configs.net.out_channels
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_channels*self.n_sensors, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, self.out_channels)
        )
        self.optimizer = optimizer
        self.optim_kwargs = optim_kargs
        self.save_hyperparameters()
    
    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        B, T, N, d_in = traj.shape
        return self.net(traj.reshape(B, T, N*d_in))
    
    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        feats = self.forward(batch)

        covs = cross_bcov(feats) # [window, d_out*N, d_out*N]
        cross_covs_1 = cross_bcov(feats, 1) # [window-1, d_out*N, d_out*N]
        cross_covs_2 = cross_bcov(feats, 2) # [window-2, d_out*N, d_out*N]

        #Losses
        deepproj = torch.mean(deepproj_loss(covs, cross_covs_1))
        cca = torch.mean(cca_loss(covs, cross_covs_1))
        #Metric regularization
        reg = metric_reg(covs) # [window]
        reg = self.configs.training.reg*torch.mean(reg)
        #Chapman-Kolmogorov regularization
        chapman_kolmogorov = ck_reg(cross_covs_1, cross_covs_2) # [window-2]
        chapman_kolmogorov = self.configs.training.ck_reg*torch.mean(chapman_kolmogorov)
        #Full loss
        loss = self.configs.net.out_channels + cca + reg + chapman_kolmogorov
         
        logging_dict = {
            'train/avg_cca': -1*cca,
            'train/avg_deepp_noreg': -1*deepproj,
            'train/avg_ck': chapman_kolmogorov,
            'train/avg_reg': reg,
        }
        self.log_dict(logging_dict)
        return loss
    
    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        feats = self.forward(batch)

        covs = cross_bcov(feats) # [window, d_out*N, d_out*N]
        cross_covs_1 = cross_bcov(feats, 1) # [window-1, d_out*N, d_out*N]
        cross_covs_2 = cross_bcov(feats, 2) # [window-2, d_out*N, d_out*N]

        #Losses
        deepproj = torch.mean(deepproj_loss(covs, cross_covs_1))
        cca = torch.mean(cca_loss(covs, cross_covs_1))
        #Metric regularization
        reg = metric_reg(covs) # [window]
        reg = self.configs.training.reg*torch.mean(reg)
        #Chapman-Kolmogorov regularization
        chapman_kolmogorov = ck_reg(cross_covs_1, cross_covs_2) # [window-2]
        chapman_kolmogorov = self.configs.training.ck_reg*torch.mean(chapman_kolmogorov)

        logging_dict = {
            'val/avg_cca': -1*cca,
            'val/avg_deepp_noreg': -1*deepproj,
            'val/avg_ck': chapman_kolmogorov,
            'val/avg_reg': reg,
        }
        self.log_dict(logging_dict)
        

    def configure_optimizers(self):
        optimizer = self.optimizer(
            params=self.net.parameters(), **self.optim_kwargs
        )
        return optimizer

class KoopmanDiffConv(pl.LightningModule):
    def __init__(self, configs: JsonObj, adj_mat: torch.Tensor, n_sensors: int, in_channels: int, optimizer: torch.optim.Optimizer, optim_kargs: dict[str, Any]):
        super().__init__()
        self.n_sensors = n_sensors
        self.configs = configs
        filters = bidirectional_random_walk_filter(adj_mat)
        out_channels = configs.net.out_channels
        num_diffusion_iters = configs.net.num_diffusion_iters
        num_units = configs.net.num_units
        bias = configs.net.bias

        if num_units == 1:
            conv_units = [DiffusionGraphConv(filters, in_channels, n_sensors, num_diffusion_iters, out_channels, bias)]
        else:
            hidden_channels = configs.net.hidden_channels
            conv_units = [DiffusionGraphConv(filters, in_channels, n_sensors, num_diffusion_iters, hidden_channels, bias), torch.nn.ReLU()]
            if num_units > 2:
                conv_units += [mod for _ in range(num_units - 2) for mod in (DiffusionGraphConv(filters, hidden_channels, n_sensors, num_diffusion_iters, hidden_channels, bias), torch.nn.ReLU())]
            conv_units.append(DiffusionGraphConv(filters, hidden_channels, n_sensors, num_diffusion_iters, out_channels, bias))
        
        self.net = torch.nn.Sequential(*conv_units)
        self.last_lin = torch.nn.Linear(out_channels*n_sensors, 64)
        self.optimizer = optimizer
        self.optim_kwargs = optim_kargs
        self.save_hyperparameters()

    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        feats = self.net(traj)
        _, N, d_out = feats.shape
        feats = feats.reshape(-1, N*d_out)
        feats = self.last_lin(feats)
        return feats
    
    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        B, T, N, d_in = batch.shape
        feats = self.forward(batch.reshape(B*T, N, d_in))
        feats = feats.reshape(B, T, -1)
        wandb.log({"features": wandb.Histogram(feats.detach().cpu().numpy())})

        covs = cross_bcov(feats) # [window, d_out*N, d_out*N]
        cross_covs_1 = cross_bcov(feats, 1) # [window-1, d_out*N, d_out*N]
        cross_covs_2 = cross_bcov(feats, 2) # [window-2, d_out*N, d_out*N]

        #Losses
        deepproj = torch.mean(deepproj_loss(covs, cross_covs_1))
        cca = torch.mean(cca_loss(covs, cross_covs_1))
        #Metric regularization
        reg = metric_reg(covs) # [window]
        reg = self.configs.training.reg*torch.mean(reg)
        #Chapman-Kolmogorov regularization
        chapman_kolmogorov = ck_reg(cross_covs_1, cross_covs_2) # [window-2]
        chapman_kolmogorov = self.configs.training.ck_reg*torch.mean(chapman_kolmogorov)
        #Full loss
        loss = cca + reg + chapman_kolmogorov
         
        logging_dict = {
            'train/avg_cca': -1*cca,
            'train/avg_deepp_noreg': -1*deepproj,
            'train/avg_ck': chapman_kolmogorov,
            'train/avg_reg': reg,
        }
        self.log_dict(logging_dict)
        return loss
    
    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        B, T, N, d_in = batch.shape
        feats = self.forward(batch.reshape(B*T, N, d_in))
        feats = feats.reshape(B, T, -1)

        covs = cross_bcov(feats) # [window, d_out*N, d_out*N]
        cross_covs_1 = cross_bcov(feats, 1) # [window-1, d_out*N, d_out*N]
        cross_covs_2 = cross_bcov(feats, 2) # [window-2, d_out*N, d_out*N]

        #Losses
        deepproj = torch.mean(deepproj_loss(covs, cross_covs_1))
        cca = torch.mean(cca_loss(covs, cross_covs_1))
        #Metric regularization
        reg = metric_reg(covs) # [window]
        reg = self.configs.training.reg*torch.mean(reg)
        #Chapman-Kolmogorov regularization
        chapman_kolmogorov = ck_reg(cross_covs_1, cross_covs_2) # [window-2]
        chapman_kolmogorov = self.configs.training.ck_reg*torch.mean(chapman_kolmogorov)

        logging_dict = {
            'val/avg_cca': -1*cca,
            'val/avg_deepp_noreg': -1*deepproj,
            'val/avg_ck': chapman_kolmogorov,
            'val/avg_reg': reg,
        }
        self.log_dict(logging_dict)
        

    def configure_optimizers(self):
        optimizer = self.optimizer(
            params=self.net.parameters(), **self.optim_kwargs
        )
        return optimizer

class DiffusionGraphConv(torch.nn.Module):
    #Adapted from to https://github.com/xlwang233/pytorch-DCRNN
    def __init__(self, supports, input_dim, num_nodes, max_diffusion_step, output_dim, bias = False, bias_start=0.0):
        super(DiffusionGraphConv, self).__init__()
        self.num_matrices = len(supports) * max_diffusion_step + 1  # Don't forget to add for x itself.
        input_size = input_dim
        self._num_nodes = num_nodes
        self._max_diffusion_step = max_diffusion_step
        self._supports = supports
        self._output_dim = output_dim
        self.weight = torch.nn.Parameter(torch.FloatTensor(size=(input_size*self.num_matrices, output_dim)))
        self.biases = torch.nn.Parameter(torch.FloatTensor(size=(output_dim,)))
        torch.nn.init.xavier_normal_(self.weight.data, gain=1.414)
        if bias:
            self.biases = torch.nn.Parameter(torch.FloatTensor(size=(output_dim,)))
            torch.nn.init.constant_(self.biases.data, val=bias_start)
        else:
            self.register_parameter("biases", None) 

    @staticmethod
    def _concat(x, x_):
        x_ = torch.unsqueeze(x_, 0)
        return torch.cat([x, x_], dim=0)

    def forward(self, inputs):
        """
        Diffusion Graph convolution with graph matrix
        :param inputs:
        :param state:
        :param bias_start:
        :return:
        """
        # Reshape input and state to (batch_size, num_nodes, input_dim/state_dim)
        batch_size = inputs.shape[0]
        inputs = torch.reshape(inputs, (batch_size, self._num_nodes, -1))
        input_size = inputs.shape[2]
        # dtype = inputs.dtype

        x = inputs
        x0 = torch.transpose(x, dim0=0, dim1=1)
        x0 = torch.transpose(x0, dim0=1, dim1=2)  # (num_nodes, total_arg_size, batch_size)
        x0 = torch.reshape(x0, shape=[self._num_nodes, input_size * batch_size])
        x = torch.unsqueeze(x0, dim=0)

        if self._max_diffusion_step == 0:
            pass
        else:
            for support in self._supports:
                x1 = torch.sparse.mm(support, x0)
                x = self._concat(x, x1)
                for k in range(2, self._max_diffusion_step + 1):
                    #Those are Chebyshev polynomials. 
                    x2 = 2 * torch.sparse.mm(support, x1) - x0
                    x = self._concat(x, x2)
                    x1, x0 = x2, x1

        x = torch.reshape(x, shape=[self.num_matrices, self._num_nodes, input_size, batch_size])
        x = torch.transpose(x, dim0=0, dim1=3)  # (batch_size, num_nodes, input_size, order)
        x = torch.reshape(x, shape=[batch_size * self._num_nodes, input_size * self.num_matrices])

        x = torch.matmul(x, self.weight)  # (batch_size * self._num_nodes, output_size)
        if self.biases is not None:
            x = torch.add(x, self.biases)
        # Reshape res back to 2D: (batch_size, num_node, state_dim) -> (batch_size, num_node * state_dim)
        return torch.reshape(x, [batch_size, self._num_nodes, self._output_dim])