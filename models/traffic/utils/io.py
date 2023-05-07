import os
import numpy as np
import torch
import logging

class METR_LA(torch.utils.data.Dataset):
    def __init__(self, data_path:os.PathLike, device:torch.device, window:int = 12, split:str = 'train'):
        _data = np.load(data_path)

        self.window = window
        self.node_features = torch.from_numpy(_data['node_features']).to(device)

        num_samples = self.node_features.shape[0]

        num_test = round(num_samples * 0.2)
        num_train = round(num_samples * 0.7)

        num_val = num_samples - num_test - num_train

        if split == 'train':
            self.node_features = self.node_features[:num_train]
        elif split == 'val':
            self.node_features = self.node_features[num_train:num_train+num_val]
        elif split == 'test':
            self.node_features = self.node_features[num_train+num_val:]
        else:
            raise ValueError(f"Invalid split {split}. Must be one of ['train', 'val', 'test']")
        
        logging.info(f"Loaded {self.node_features.shape[0]} frames for the `{split}` split from {data_path}. The window size is {window} so the dataset has {len(self)} samples.")
        self.adj_mat = torch.from_numpy(_data['adj_mat']).to(device)
        self.n_sensors = self.node_features.shape[1]
        self.n_features = self.node_features.shape[2]

    def __getitem__(self, index):
        return self.node_features[index*self.window:(index+1)*self.window]
    
    def __len__(self):
        return len(self.node_features)//self.window

