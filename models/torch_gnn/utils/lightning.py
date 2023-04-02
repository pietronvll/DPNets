from typing import Any
import pytorch_lightning as pl
from models.torch_gnn.utils.nets import SchNet
from models.torch_gnn.utils.misc import gaussian_mean_embedding_kernel, reVAMP_score, VAMP_2_score, memory_limited_gaussian_mean_embedding_kernel
from koopnet.typing import JsonObj
import torch

class reVAMP(pl.LightningModule):
    def __init__(self, configs: JsonObj, n_atoms: int, optimizer: torch.optim.Optimizer, optim_kargs: dict[str, Any] = {}):
        super().__init__()
        self.schnet = SchNet(configs)
        self.final_weighted_lin = torch.nn.utils.weight_norm(torch.nn.Linear(configs.network.n_atom_basis, configs.network.feature_dim), name='weight')
        self.n_atoms = n_atoms
        self.configs = configs
        self.optimizer = optimizer
        self.optim_kwargs = optim_kargs

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        inputs = self.schnet(inputs)
        return self.final_weighted_lin(inputs['scalar_representation'])

    def training_step(self, batch, batch_idx):
        features = self.schnet(batch)
        batch_size = self.configs.training.batch_size
        phi = features.reshape(batch_size*2, self.n_atoms, self.configs.network.n_atom_basis)

        phi_X = phi[::2]
        phi_Y = phi[1::2]
        
        normK = (batch_size)**-1.0
        crossK = normK*gaussian_mean_embedding_kernel(phi_X, phi_Y, sigma=self.configs.kernel.sigma)
        inK = normK*gaussian_mean_embedding_kernel(phi_X, phi_X, sigma=self.configs.kernel.sigma)
        outK = normK*gaussian_mean_embedding_kernel(phi_Y, phi_Y, sigma=self.configs.kernel.sigma)
        
        revamp =  reVAMP_score(inK, outK, crossK, vn_reg=self.configs.training.von_neumann_reg)
        if batch_idx%self.configs.training.log_every == 0:
            with torch.no_grad():
                vamp2 = VAMP_2_score(inK, outK, crossK, strategy='pinv')
                self.log_dict({'train_vamp2': -1.0*vamp2, 'train_revamp': -1.0*revamp})
        return revamp
    
    def configure_optimizers(self):
        optimizer = self.optimizer(
            params=self.parameters(), **self.optim_kwargs
        )
        return optimizer