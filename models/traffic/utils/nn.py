from typing import Any
import logging
import torch
import pytorch_lightning as pl
from koopnet.torch.DPL import VAMP_2_loss, reVAMP_loss, linear_kernel_mean_embedding
from koopnet.typing import JsonObj
from kooplearn.torch.estimators import tikhonov_regression
from models.traffic.utils.metrics import mae, mape, rmse, multi_step_batch_predict

def random_walk_filter(adj_mat: torch.Tensor) -> torch.Tensor:
    degree = adj_mat.sum(1)
    inv_degree = torch.pow(degree, -1)
    inv_degree[torch.isinf(inv_degree)] = 0.
    return torch.diag(inv_degree).matmul(adj_mat)

#Fix this!!
def calculate_random_walk_matrix(adj_mx):
    adj_mx = sp.coo_matrix(adj_mx)
    d = np.array(adj_mx.sum(1))
    d_inv = np.power(d, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    d_mat_inv = sp.diags(d_inv)
    random_walk_mx = d_mat_inv.dot(adj_mx).tocoo()
    return random_walk_mx

def _build_sparse_matrix(L):
    """
    build pytorch sparse tensor from scipy sparse matrix
    reference: https://stackoverflow.com/questions/50665141
    :return:
    """
    shape = L.shape
    i = torch.LongTensor(np.vstack((L.row, L.col)).astype(int))
    v = torch.FloatTensor(L.data)
    return torch.sparse.FloatTensor(i, v, torch.Size(shape))

def bidirectional_random_walk_filter(adj_mat: torch.Tensor) -> torch.Tensor:
    return [random_walk_filter(adj_mat), random_walk_filter(adj_mat.t())]

def bcov(in_feats: torch.Tensor, out_feats: torch.Tensor) -> torch.Tensor:
    #Both in_feats and out_feats have dimension (num_samples, num_feats)
    return torch.bmm(in_feats.unsqueeze(2), out_feats.unsqueeze(1)).mean(0)

class DiffusionConvUnit(torch.nn.Module):
    def __init__(self, in_channels:int, out_channels:int, num_diffusion_iters:int, filters:list[torch.Tensor], bias:bool=True):
        super().__init__()
        self.filters = filters
        self.out_channels = out_channels
        self.linear_units = torch.nn.ModuleList([torch.nn.ModuleList([torch.nn.Linear(in_channels, out_channels) for _ in range(num_diffusion_iters)]) for _ in range(len(filters))])
        self.num_diffusion_iters = num_diffusion_iters
        if bias:
            self.bias = torch.nn.Parameter(torch.Tensor(out_channels))
            torch.nn.init.zeros_(self.bias)
        else:
            self.register_parameter("bias", None)            
    def forward(self, traj:torch.Tensor) -> torch.Tensor:
        #traj is of shape (num_snapshots, num_nodes, in_channels)
        H = torch.zeros(traj.shape[:-1] + (self.out_channels, ), device=traj.device, dtype=traj.dtype)
        for k in range(self.num_diffusion_iters):
            if k == 0:
                aux_vars = [traj for _ in range(len(self.filters))]
            else:
                for j, filter in enumerate(self.filters):
                    aux_vars[j] = torch.einsum("bTNd, MN -> bTMd", aux_vars[j], filter)
            aux_vars_size = aux_vars[0].element_size() * aux_vars[0].nelement()/1e6
            aux_vars_size += aux_vars[1].element_size() * aux_vars[1].nelement()/1e6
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
            conv_units = [DiffusionConvUnit(in_channels, out_channels, num_diffusion_iters, filters, bias)]
        else:
            hidden_channels = configs.net.hidden_channels
            conv_units = [DiffusionConvUnit(in_channels, hidden_channels, num_diffusion_iters, filters, bias)]
            if num_units > 2:
                conv_units += [DiffusionConvUnit(hidden_channels, hidden_channels, num_diffusion_iters, filters, bias) for _ in range(num_units - 2)]
            conv_units.append(DiffusionConvUnit(hidden_channels, out_channels, num_diffusion_iters, filters, bias))
        self.conv_units = torch.nn.ModuleList(conv_units)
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
        loss = 0.0
        if batch_idx % self.configs.training.log_every == 0:
            revamp_noreg = 0.0
            vamp2 = 0.0
        in_feats = linear_kernel_mean_embedding(H[:, 0,...])
        in_cov = bcov(in_feats, in_feats)
        for dt in range(1, self.configs.net.window):
            out_feats = linear_kernel_mean_embedding(H[:,dt,...])
            out_cov = bcov(out_feats, out_feats)
            cross_cov = bcov(in_feats, out_feats)
            loss_dt = reVAMP_loss(in_cov, out_cov, cross_cov, reg=self.configs.training.reg, reg_strategy=self.configs.training.reg_strategy)
            loss += loss_dt

            if batch_idx % self.configs.training.log_every == 0:
                revamp_noreg +=  -1.0*(reVAMP_loss(in_cov, out_cov, cross_cov, reg=0.0))
                vamp2 += -1.0*(VAMP_2_loss(in_cov, out_cov, cross_cov, strategy='pinv'))
        loss /= (self.configs.net.window - 1)
        
        if batch_idx % self.configs.training.log_every == 0:
            logging_dict = {
                'train/avg_revamp_noreg': revamp_noreg/(self.configs.net.window-1), 
                'train/avg_vamp2': vamp2/(self.configs.net.window-1),
            }
            self.log_dict(logging_dict)
        return loss

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        # steps = self.configs.validation.num_forward_steps
        # rank = self.configs.validation.rank
        # H_test = self.net(batch)
        # # phi_X_train = linear_kernel_mean_embedding(self.net(self.training_data[:-1]))       
        # # cov_X_train = bcov(phi_X_train, phi_X_train)
        # # estimator = tikhonov_regression(cov_X_train, tikhonov_reg = self.configs.validation.reg)
        
        # # X_test = batch[:-steps]
        # # Y_test = batch[steps:]

        # # Y_train = self.training_data[1:]
        # # Y_pred = multi_step_batch_predict(steps, self.net, estimator, X_test, Y_train, phi_X_train, rank=rank)

        # # test_mae = mae(Y_pred, Y_test)
        # # test_mape = mape(Y_pred, Y_test)
        # # test_rmse = rmse(Y_pred, Y_test)

        # in_feats = linear_kernel_mean_embedding(H_test[:, 0,...])
        # in_cov = bcov(in_feats, in_feats)
        # revamp_noreg = 0.0
        # vamp2 = 0.0
        # for dt in range(1, self.configs.net.window):
        #     out_feats = linear_kernel_mean_embedding(H_test[:,dt,...])
        #     out_cov = bcov(out_feats, out_feats)
        #     cross_cov = bcov(in_feats, out_feats)
        #     revamp_noreg +=  -1.0*(reVAMP_loss(in_cov, out_cov, cross_cov, reg=0.0))
        #     vamp2 += -1.0*(VAMP_2_loss(in_cov, out_cov, cross_cov, strategy='pinv'))
        
        # logging_dict = {
        #     'val/avg_revamp_noreg': revamp_noreg/(self.configs.net.window - 1), 
        #     'val/avg_vamp2': vamp2/(self.configs.net.window - 1),
        #     'val/phi_avg': H_test.mean(),
        #     'val/phi_std': H_test.std(),
        #     # 'val/mae': test_mae,
        #     # 'val/mape': test_mape,
        #     # 'val/rmse': test_rmse,
        # }
        # self.log_dict(logging_dict)
        
        pass

    def configure_optimizers(self):
        optimizer = self.optimizer(
            params=self.net.parameters(), **self.optim_kwargs
        )
        return optimizer

class DiffusionGraphConv(torch.nn.Module):
    #Adapted from to https://github.com/xlwang233/pytorch-DCRNN
    def __init__(self, supports, input_dim, hid_dim, num_nodes, max_diffusion_step, output_dim, bias_start=0.0):
        super(DiffusionGraphConv, self).__init__()
        self.num_matrices = len(supports) * max_diffusion_step + 1  # Don't forget to add for x itself.
        input_size = input_dim + hid_dim
        self._num_nodes = num_nodes
        self._max_diffusion_step = max_diffusion_step
        self._supports = supports
        self.weight = torch.nn.Parameter(torch.FloatTensor(size=(input_size*self.num_matrices, output_dim)))
        self.biases = torch.nn.Parameter(torch.FloatTensor(size=(output_dim,)))
        torch.nn.init.xavier_normal_(self.weight.data, gain=1.414)
        torch.nn.init.constant_(self.biases.data, val=bias_start)

    @staticmethod
    def _concat(x, x_):
        x_ = torch.unsqueeze(x_, 0)
        return torch.cat([x, x_], dim=0)

    def forward(self, inputs, output_size):
        """
        Diffusion Graph convolution with graph matrix
        :param inputs:
        :param state:
        :param output_size:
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
        x = torch.add(x, self.biases)
        # Reshape res back to 2D: (batch_size, num_node, state_dim) -> (batch_size, num_node * state_dim)
        return torch.reshape(x, [batch_size, self._num_nodes * output_size])