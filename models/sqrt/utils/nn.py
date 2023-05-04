from typing import Any
import torch
from koopnet.typing import JsonObj
from models.torch_gnn.utils.misc import reVAMP_loss, VAMP_2_loss
from deeptime.util.torch import MLP
import pytorch_lightning as pl


class KoopNet(pl.LightningModule):
    def __init__(self, configs: JsonObj, data_dim:int, optimizer: torch.optim.Optimizer, optim_kargs: dict[str, Any], loss_fn: str = 'reVAMP'):
        super().__init__()     
        _latent_dims = configs.net.latent_dims
        _latent_dims.insert(0, data_dim)
        torch.manual_seed(configs.data.seed)
        self.net = MLP(_latent_dims, nonlinearity=torch.nn.ReLU)        
        self.configs = configs

        if loss_fn == 'reVAMP':
            self.loss = reVAMP_loss
        elif loss_fn == 'VAMP2':
            self.loss = VAMP_2_loss
        else:
            raise ValueError(f'Loss function `{loss_fn}` not supported')
        self.loss_args = self.configs.__dict__[loss_fn]
        
        self.optimizer = optimizer
        self.optim_kwargs = optim_kargs
        self.save_hyperparameters()

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.net(inputs)

    def training_step(self, batch, batch_idx):
        X, Y = batch
        phi_X, phi_Y = self.net(X), self.net(Y)
        batch_size = self.configs.training.batch_size
        phi_X = phi_X - phi_X.mean(dim=0, keepdim=True)
        phi_Y = phi_Y - phi_Y.mean(dim=0, keepdim=True)
        
        norm_cov = (batch_size)**-1.0
        in_cov = norm_cov*(phi_X.T @ phi_X)
        out_cov = norm_cov*(phi_Y.T @ phi_Y)
        cross_cov = norm_cov*(phi_X.T @ phi_Y)
        loss =  self.loss(in_cov, out_cov, cross_cov, **self.loss_args)

        if batch_idx % self.configs.training.log_every == 0:
            vamp2 = -1.0*VAMP_2_loss(in_cov, out_cov, cross_cov, strategy='pinv')
            logging_dict = {
                'train/loss': -1.0*loss, 
                'train/vamp2': vamp2,
            }
            self.log_dict(logging_dict)
        return loss

    def validation_step(self, batch, batch_idx):
        X, Y = batch
        phi_X, phi_Y = self.net(X), self.net(Y)
        batch_size = phi_X.shape[0]

        phi_X = phi_X - phi_X.mean(dim=0, keepdim=True)
        phi_Y = phi_Y - phi_Y.mean(dim=0, keepdim=True)
        
        norm_cov = (batch_size)**-1.0
        in_cov = norm_cov*(phi_X.T @ phi_X)
        out_cov = norm_cov*(phi_Y.T @ phi_Y)
        cross_cov = norm_cov*(phi_X.T @ phi_Y)

        val_loss =  -1.0*self.loss(in_cov, out_cov, cross_cov, **self.loss_args)
        vamp2 = -1.0*VAMP_2_loss(in_cov, out_cov, cross_cov, strategy='pinv')

        logging_dict = {
            'val/vamp2': vamp2, 
            'val/loss': val_loss
        }
        self.log_dict(logging_dict, sync_dist=True)
    
    def configure_optimizers(self):
        optimizer = self.optimizer(
            params=self.parameters(), **self.optim_kwargs
        )
        return optimizer
