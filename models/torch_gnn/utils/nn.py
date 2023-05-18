import schnetpack
from koopnet.typing import JSONNamespace
import torch
from typing import Any
import pytorch_lightning as pl
from koopnet.torch.DPL import DEEPP_loss, CCA_loss, linear_kernel_mean_embedding

class DeepGraphKernel(pl.LightningModule):
    def __init__(self, configs: JSONNamespace, n_atoms: int, optimizer: torch.optim.Optimizer, optim_kargs: dict[str, Any]):
        super().__init__()
        self.schnet = SchNet(configs)        
        self.n_atoms = n_atoms
        self.configs = configs
        self.optimizer = optimizer
        self.optim_kwargs = optim_kargs
        self.save_hyperparameters()

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.schnet(inputs)

    def training_step(self, batch, batch_idx):
        features = self.schnet(batch)['scalar_representation']
        batch_size = self.configs.training.batch_size
        phi = features.reshape(batch_size*2, self.n_atoms, self.configs.network.n_final_features)
        phi_kme = linear_kernel_mean_embedding(phi)
        phi_X = phi_kme[::2]
        phi_Y = phi_kme[1::2]
        
        norm_cov = (batch_size)**-1.0
        in_cov = norm_cov*(phi_X.T @ phi_X)
        out_cov = norm_cov*(phi_Y.T @ phi_Y)
        cross_cov = norm_cov*(phi_X.T @ phi_Y)
        
        #revamp =  DEEPP_loss(in_cov, out_cov, cross_cov, reg=self.configs.training.reg, reg_strategy=self.configs.training.reg_strategy)
        revamp = CCA_loss(in_cov, out_cov, cross_cov, strategy='trunc')
        if batch_idx % self.configs.training.log_every == 0:
            revamp_noreg =  -1.0*DEEPP_loss(in_cov, out_cov, cross_cov, reg=0.0)
            vamp2 = -1.0*CCA_loss(in_cov, out_cov, cross_cov, strategy='pinv')
            in_vals = torch.linalg.eigvalsh(in_cov)
            in_vals = in_vals.clamp(min=0).sort(descending=True).values
            logging_dict = {
                'train/revamp_noreg': revamp_noreg, 
                'train/vamp2': vamp2,
                'train/lambda1': in_vals[0],
                'train/lambda2': in_vals[1]
            }
            self.log_dict(logging_dict)
        return revamp

    def validation_step(self, batch, batch_idx):
        features = self.schnet(batch)['scalar_representation']
        batch_size = self.configs.training.batch_size
        phi = features.reshape(batch_size*2, self.n_atoms, self.configs.network.n_final_features)
        
        phi_kme = linear_kernel_mean_embedding(phi)
        phi_X = phi_kme[::2]
        phi_Y = phi_kme[1::2]
        
        norm_cov = (batch_size)**-1.0
        in_cov = norm_cov*(phi_X.T @ phi_X)
        out_cov = norm_cov*(phi_Y.T @ phi_Y)
        cross_cov = norm_cov*(phi_X.T @ phi_Y)
        

        revamp_noreg =  -1.0*DEEPP_loss(in_cov, out_cov, cross_cov, reg=0.0)
        vamp2 = -1.0*CCA_loss(in_cov, out_cov, cross_cov, strategy='pinv')

        in_vals = torch.linalg.eigvalsh(in_cov)
        in_vals = in_vals.clamp(min=0).sort(descending=True).values

        logging_dict = {
            'val/vamp2': vamp2, 
            'val/revamp_noreg': revamp_noreg,
            'val/lambda1': in_vals[0],
            'val/lambda2': in_vals[1]
        }
        self.log_dict(logging_dict, sync_dist=True)
    
    def configure_optimizers(self):
        optimizer = self.optimizer(
            params=self.parameters(), **self.optim_kwargs
        )
        return optimizer

class ContinuousTimeDeepGraphKernel(pl.LightningModule):
    def __init__(self, configs: JSONNamespace, n_atoms: int, optimizer: torch.optim.Optimizer, optim_kargs: dict[str, Any], dt: float = 1.0):
        super().__init__()
        self.schnet = SchNet(configs)        
        self.n_atoms = n_atoms
        self.configs = configs
        self.optimizer = optimizer
        self.optim_kwargs = optim_kargs
        self.dt = dt
        self.save_hyperparameters()

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.schnet(inputs) 

    def training_step(self, batch, batch_idx):
        positions = batch.pop(schnetpack.properties.R)
        batch_size = self.configs.training.batch_size
        def features(positions:torch.Tensor, batch_dict: dict) -> torch.Tensor:
            batch_dict[schnetpack.properties.R] = positions
            features = self.schnet(batch_dict)['scalar_representation']       
            phi = features.reshape(batch_size*2, self.n_atoms, self.configs.network.n_final_features)
            phi_kme = linear_kernel_mean_embedding(phi)
            phi_X = phi_kme[::2]
            return phi_X
        phi_X = features(positions, batch)
        R = positions.reshape(-1, self.n_atoms, 3)
        X = R[::2]
        Y = R[1::2]
        dX = ((Y - X)/self.dt)
        dXY = torch.zeros((2*batch_size, *dX.shape[1:]), device=dX.device, dtype=dX.dtype, requires_grad=False)
        dXY[::2] = dX
        _, dphi = torch.autograd.functional.jvp(lambda x: features(x, batch), positions, dXY.reshape(-1, 3), strict=True)
        norm_cov = (batch_size)**-1.0
        in_cov = norm_cov*(phi_X.T @ phi_X)
        out_cov = torch.eye(in_cov.shape[0], device=in_cov.device, dtype=in_cov.dtype, requires_grad=False)
        cross_cov = norm_cov*(phi_X.T @ dphi)
        
        revamp =  DEEPP_loss(in_cov, out_cov, cross_cov, reg=self.configs.training.reg, reg_strategy=self.configs.training.reg_strategy)
        #revamp = CCA_loss(in_cov, out_cov, cross_cov, strategy='trunc')
        if batch_idx % self.configs.training.log_every == 0:
            revamp_noreg =  -1.0*DEEPP_loss(in_cov, out_cov, cross_cov, reg=0.0)
            vamp2 = -1.0*CCA_loss(in_cov, out_cov, cross_cov, strategy='pinv')
            in_vals = torch.linalg.eigvalsh(in_cov)
            in_vals = in_vals.clamp(min=0).sort(descending=True).values
            logging_dict = {
                'train/revamp_noreg': revamp_noreg, 
                'train/vamp2': vamp2,
                'train/lambda1': in_vals[0],
                'train/lambda2': in_vals[1]
            }
            self.log_dict(logging_dict)
        return revamp

    def validation_step(self, batch, batch_idx):
        positions = batch.pop(schnetpack.properties.R)
        batch_size = self.configs.training.batch_size
        def features(positions:torch.Tensor, batch_dict: dict) -> torch.Tensor:
            batch_dict[schnetpack.properties.R] = positions
            features = self.schnet(batch_dict)['scalar_representation']       
            phi = features.reshape(batch_size*2, self.n_atoms, self.configs.network.n_final_features)
            phi_kme = linear_kernel_mean_embedding(phi)
            phi_X = phi_kme[::2]
            return phi_X
        phi_X = features(positions, batch)
        R = positions.reshape(-1, self.n_atoms, 3)
        X = R[::2] 
        Y = R[1::2]
        dX = ((Y - X)/self.dt)
        dXY = torch.zeros((2*batch_size, *dX.shape[1:]), device=dX.device, dtype=dX.dtype, requires_grad=False)
        dXY[::2] = dX
        _, dphi = torch.autograd.functional.jvp(lambda x: features(x, batch), positions, dXY.reshape(-1, 3), strict=True)

        norm_cov = (batch_size)**-1.0
        in_cov = norm_cov*(phi_X.T @ phi_X)
        out_cov = torch.eye(in_cov.shape[0], device=in_cov.device, dtype=in_cov.dtype, requires_grad=False)
        cross_cov = norm_cov*(phi_X.T @ dphi)

        revamp_noreg =  -1.0*DEEPP_loss(in_cov, out_cov, cross_cov, reg=0.0)
        vamp2 = -1.0*CCA_loss(in_cov, out_cov, cross_cov, strategy='pinv')

        in_vals = torch.linalg.eigvalsh(in_cov)
        in_vals = in_vals.clamp(min=0).sort(descending=True).values

        logging_dict = {
            'val/vamp2': vamp2, 
            'val/revamp_noreg': revamp_noreg,
            'val/lambda1': in_vals[0],
            'val/lambda2': in_vals[1]
        }
        self.log_dict(logging_dict, sync_dist=True)
    
    def configure_optimizers(self):
        optimizer = self.optimizer(
            params=self.parameters(), **self.optim_kwargs
        )
        return optimizer

class SchNet(schnetpack.model.AtomisticModel):
    def __init__(self, configs: JSONNamespace):
        super().__init__(
            input_dtype_str="float32",
            postprocessors=None,
            do_postprocessing=False,
        )
        self.cutoff = configs.data.cutoff
        self.pwise_dist = schnetpack.atomistic.PairwiseDistances()
        self.radial_basis = schnetpack.nn.GaussianRBF(n_rbf=configs.network.n_rbf, cutoff=self.cutoff)
        self.net = schnetpack.representation.SchNet(
            n_atom_basis=configs.network.n_atom_basis, 
            n_interactions=configs.network.n_interactions,
            radial_basis=self.radial_basis,
            cutoff_fn=schnetpack.nn.CosineCutoff(self.cutoff)
        )
        self.final_lin = torch.nn.Linear(configs.network.n_atom_basis, configs.network.n_final_features)
        self.batch_norm = torch.nn.BatchNorm1d(configs.network.n_final_features, affine=False)
    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        inputs = self.pwise_dist(inputs)
        inputs = self.net(inputs)
        inputs['scalar_representation'] = self.final_lin(inputs['scalar_representation'])
        # n_atoms = inputs[schnetpack.properties.n_atoms][0] #Assuming constant number of atoms across the batch
        # n_final_features = inputs['scalar_representation'].shape[-1]
        # inputs['scalar_representation'] = self.batch_norm(
        #     inputs['scalar_representation'].view(-1, n_atoms, n_final_features).permute(0, 2, 1)
        # ).permute(0, 2, 1).reshape(-1, n_final_features)
        # inputs['scalar_representation'] =  inputs['scalar_representation']*torch.rsqrt(torch.tensor(n_final_features, dtype=torch.float32))
        return inputs
