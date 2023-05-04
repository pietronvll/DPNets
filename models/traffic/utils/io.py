import os
import numpy as np
import torch

class METR_LA(torch.utils.data.Dataset):
    def __init__(self, data_path:os.PathLike, device:torch.device):
        _data = np.load(data_path)
        self.node_features = torch.from_numpy(_data['node_features']).to(device)
        self.adj_mat = torch.from_numpy(_data['adj_mat']).to(device)
        self.n_sensors = self.node_features.shape[1]
        self.n_features = self.node_features.shape[2]

    def __getitem__(self, index):
        return self.node_features[index]
    
    def __len__(self):
        return len(self.node_features)

