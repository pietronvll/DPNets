from typing import Any
import torch
import pytorch_lightning as pl
from koopnet.torch.DPL import VAMP_2_loss, reVAMP_loss, linear_kernel_mean_embedding
from koopnet.typing import JsonObj

def random_walk_filter(adj_mat: torch.Tensor) -> torch.Tensor:
    degree = adj_mat.sum(1)
    inv_degree = torch.pow(degree, -1)
    inv_degree[torch.isinf(inv_degree)] = 0.
    return torch.diag(inv_degree).matmul(adj_mat)

def bidirectional_random_walk_filter(adj_mat: torch.Tensor) -> torch.Tensor:
    return [random_walk_filter(adj_mat), random_walk_filter(adj_mat.t())]

def bcov(in_feats: torch.Tensor, out_feats: torch.Tensor) -> torch.Tensor:
    #Both in_feats and out_feats have dimension (num_samples, num_feats)
    return torch.bmm(in_feats.unsqueeze(2), out_feats.unsqueeze(1)).mean(0)

class DiffusionConvUnit(torch.nn.Module):
    def __init__(self, in_channels:int, out_channels:int, num_diffusion_iters:int, filters:list[torch.Tensor], bias:bool=True):
        self.filters = filters
        self.out_channels = out_channels
        self.linear_units = [[torch.nn.Linear(in_channels, out_channels) for _ in range(num_diffusion_iters)] for _ in range(len(filters))]
        self.num_diffusion_iters = num_diffusion_iters
        if bias:
            self.bias = torch.nn.Parameter(torch.Tensor(out_channels))
            torch.nn.init.zeros_(self.bias)
        else:
            self.register_parameter("bias", None)            
    def forward(self, traj:torch.Tensor) -> torch.Tensor:
        #traj is of shape (num_snapshots, num_nodes, in_channels)
        H = torch.zeros((traj.shape[:-1], self.out_channels), device=traj.device, dtype=traj.dtype)
        for k in range(self.num_diffusion_iters):
            if k == 0:
                aux_vars = [traj for _ in range(len(self.filters))]
            else:
                for j, filter in enumerate(self.filters):
                    aux_vars[j] = torch.einsum("TNd, MN -> TMd", aux_vars[j], filter)
            for j, filter in enumerate(self.filters):
                H += self.linear_units[j][k](aux_vars[j])
        if self.bias is not None:
            H += self.bias
        return H

class DiffusionConvNet(torch.nn.Module):
    def __init__(self, configs: JsonObj, in_channels:int, filters:list[torch.Tensor]):
        super().__init__()
        out_channels = configs.net.out_channels
        num_diffusion_iters = configs.net.num_diffusion_iters
        num_units = configs.net.num_units
        bias = configs.net.bias
        if num_units == 1:
            self.conv_units = [DiffusionConvUnit(in_channels, out_channels, num_diffusion_iters, filters, bias)]
        else:
            hidden_channels = configs.net.hidden_channels
            self.conv_units = [DiffusionConvUnit(in_channels, hidden_channels, num_diffusion_iters, filters, bias)]
            if num_units > 2:
                self.conv_units += [DiffusionConvUnit(hidden_channels, hidden_channels, num_diffusion_iters, filters, bias) for _ in range(num_units - 2)]
            self.conv_units.append(DiffusionConvUnit(hidden_channels, out_channels, num_diffusion_iters, filters, bias))

    def forward(self, traj:torch.Tensor) -> torch.Tensor:
        #traj is of shape (num_snapshots, num_nodes, in_channels)
        for unit_idx, conv_unit in enumerate(self.conv_units):
            traj = conv_unit(traj)
            if unit_idx < len(self.conv_units) - 1:
                traj = torch.nn.functional.relu(traj)
        return traj

class KoopmanDiffConv(pl.LightningModule):
    def __init__(self, configs: JsonObj, adj_mat: torch.Tensor, n_sensors: int, in_channels: int, optimizer: torch.optim.Optimizer, optim_kargs: dict[str, Any]):
        super().__init__()
        self.n_sensors = n_sensors
        self.configs = configs
        filters = bidirectional_random_walk_filter(adj_mat)
        self.net = DiffusionConvNet(configs, in_channels, filters)
        self.optimizer = optimizer
        self.optim_kwargs = optim_kargs
        self.save_hyperparameters()
    def forward(self, traj: torch.Tensor) -> torch.Tensor:
        return self.net(traj)
    
    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        H = self.net(batch)
        feats = linear_kernel_mean_embedding(H)
        in_feats = feats[:self.configs.net.window]
        in_cov = bcov(in_feats, in_feats)
        loss = 0.0
        if batch_idx % self.configs.training.log_every == 0:
            revamp_noreg = 0.0
            vamp2 = 0.0
        for dt in range(self.configs.net.window):
            out_feats = feats[dt:self.configs.net.window+dt]
            out_cov = bcov(out_feats, out_feats)
            cross_cov = bcov(in_feats, out_feats)
            loss += reVAMP_loss(in_cov, out_cov, cross_cov, reg=self.configs.training.reg, reg_strategy=self.configs.training.reg_strategy)
            if batch_idx % self.configs.training.log_every == 0:
                revamp_noreg +=  -1.0*reVAMP_loss(in_cov, out_cov, cross_cov, reg=0.0)
                vamp2 += -1.0*VAMP_2_loss(in_cov, out_cov, cross_cov, strategy='pinv')
        loss /= self.configs.net.window
        
        if batch_idx % self.configs.training.log_every == 0:
            logging_dict = {
                'train/avg_revamp_noreg': revamp_noreg/self.configs.net.window, 
                'train/avg_vamp2': vamp2/self.configs.net.window,
            }
            self.log_dict(logging_dict)
        return loss

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        H = self.net(batch)
        feats = linear_kernel_mean_embedding(H)
        in_feats = feats[:self.configs.net.window]
        in_cov = bcov(in_feats, in_feats)
        revamp_noreg = 0.0
        vamp2 = 0.0
        for dt in range(self.configs.net.window):
            out_feats = feats[dt:self.configs.net.window+dt]
            out_cov = bcov(out_feats, out_feats)
            cross_cov = bcov(in_feats, out_feats)
            revamp_noreg +=  -1.0*reVAMP_loss(in_cov, out_cov, cross_cov, reg=0.0)
            vamp2 += -1.0*VAMP_2_loss(in_cov, out_cov, cross_cov, strategy='pinv')
        
        logging_dict = {
            'val/avg_revamp_noreg': revamp_noreg/self.configs.net.window, 
            'val/avg_vamp2': vamp2/self.configs.net.window,
        }
        self.log_dict(logging_dict)

    def configure_optimizers(self):
        optimizer = self.optimizer(
            params=self.parameters(), **self.optim_kwargs
        )
        return optimizer

            