import schnetpack
from koopnet.typing import JsonObj
import torch
from typing import Any
import pytorch_lightning as pl
from models.torch_gnn.utils.misc import gaussian_mean_embedding_kernel, reVAMP_score, VAMP_2_score

class DeepGraphKernel(pl.LightningModule):
    def __init__(self, configs: JsonObj, n_atoms: int, optimizer: torch.optim.Optimizer, optim_kargs: dict[str, Any]):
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

        phi_X = phi[::2]
        phi_Y = phi[1::2]
        
        normK = (batch_size)**-1.0
        crossK = normK*gaussian_mean_embedding_kernel(phi_X, phi_Y, sigma=self.configs.kernel.sigma)
        inK = normK*gaussian_mean_embedding_kernel(phi_X, phi_X, sigma=self.configs.kernel.sigma)
        outK = normK*gaussian_mean_embedding_kernel(phi_Y, phi_Y, sigma=self.configs.kernel.sigma)
        
        revamp =  reVAMP_score(inK, outK, crossK, vn_reg=self.configs.training.von_neumann_reg)
        if batch_idx % self.configs.training.log_every == 0:
            revamp_noreg =  -1.0*reVAMP_score(inK, outK, crossK, vn_reg=0.0)
            vamp2 = -1.0*VAMP_2_score(inK, outK, crossK, strategy='pinv')
            logging_dict = {
                'train/revamp_noreg': revamp_noreg, 
                'train/vamp2': vamp2
            }
            self.log_dict(logging_dict)
        return revamp

    def validation_step(self, batch, batch_idx):

        features = self.schnet(batch)['scalar_representation']
        batch_size = self.configs.training.batch_size
        phi = features.reshape(batch_size*2, self.n_atoms, self.configs.network.n_final_features)

        phi_X = phi[::2]
        phi_Y = phi[1::2]
        
        normK = (batch_size)**-1.0
        crossK = normK*gaussian_mean_embedding_kernel(phi_X, phi_Y, sigma=self.configs.kernel.sigma)
        inK = normK*gaussian_mean_embedding_kernel(phi_X, phi_X, sigma=self.configs.kernel.sigma)
        outK = normK*gaussian_mean_embedding_kernel(phi_Y, phi_Y, sigma=self.configs.kernel.sigma)

        revamp_noreg =  -1.0*reVAMP_score(inK, outK, crossK, vn_reg=0.0)
        vamp2 = -1.0*VAMP_2_score(inK, outK, crossK, strategy='pinv')

        logging_dict = {
            'val/vamp2': vamp2, 
            'val/revamp': revamp_noreg
        }
        self.log_dict(logging_dict, on_step = True)
    
    def configure_optimizers(self):
        optimizer = self.optimizer(
            params=self.parameters(), **self.optim_kwargs
        )
        return optimizer

class SchNet(schnetpack.model.AtomisticModel):
    def __init__(self, configs: JsonObj):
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
        n_atoms = inputs[schnetpack.properties.n_atoms][0] #Assuming constant number of atoms across the batch
        n_final_features = inputs['scalar_representation'].shape[-1]
        inputs['scalar_representation'] = self.batch_norm(
            inputs['scalar_representation'].view(-1, n_atoms, n_final_features).permute(0, 2, 1)
        ).permute(0, 2, 1).reshape(-1, n_final_features)
        return inputs
