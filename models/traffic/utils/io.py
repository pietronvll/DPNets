import os
import numpy as np
import torch

class SlidingWindowMETR_LA(torch.utils.data.Dataset):
    def __init__(self, data_path:os.PathLike, window:int = 12, device:torch.device):
        _data = np.load(data_path)
        self.node_features = torch.from_numpy(_data['node_features'], device=device)
        self.adj_mat = torch.from_numpy(_data['adj_mat'], device=device)
        self.window = window #A window of 12 corresponds to 1 hour

    def __getitem__(self, index):
        return self.data[index:index+self.window]

    def __len__(self):
        return len(self.data) - self.window

