import os
import numpy as np
import torch
import logging
import pandas as pd
import pickle
from scipy.spatial.distance import pdist, squareform 


def load_and_scale(data_path:os.PathLike) -> np.ndarray:
    df_path = os.path.join(data_path, "metr-la.h5")
    df = pd.read_hdf(df_path)
    num_samples, num_nodes = df.shape
    data = np.expand_dims(df.values, axis=-1)
    data_list = [data]
    time_ind = (df.index.values - df.index.values.astype("datetime64[D]")) / np.timedelta64(1, "D")
    time_in_day = np.tile(time_ind, [1, num_nodes, 1]).transpose((2, 1, 0))
    data_list.append(time_in_day)
    data = np.concatenate(data_list, axis=-1)

    #Scaling only the features and not the time
    data_mean = data.mean(axis=(0, 1))
    data_std = data.std(axis=(0, 1))
    data[..., 0] = (data[..., 0] - data_mean[0]) / data_std[0]
    return data.astype(np.float32), data_mean, data_std

def compute_adj_mat(data_path: os.PathLike, treshold:float = 0.1) -> np.ndarray:
    sensors_df = pd.read_csv(os.path.join(data_path, 'graph_sensor_locations.csv'), index_col=0)
    lat_lon_df = sensors_df.values[:, [1, 2]]
    dist_matrix = squareform(pdist(lat_lon_df, haversine))
    adj_mat = np.exp(-0.5*np.square(dist_matrix/dist_matrix.std()))
    adj_mat[adj_mat < treshold] = 0  
    return adj_mat.astype(np.float32)

# vectorized haversine function
def haversine(x, y):
    """
    Credits to http://stackoverflow.com/a/29546836/2901002

    Calculate the great circle distance between two points
    on the earth (specified in decimal degrees or in radians)

    All (lat, lon) coordinates must have numeric dtypes and be of equal length.

    """
    lat1, lon1 = np.radians(x)
    lat2, lon2 = np.radians(y)

    a = np.sin((lat2-lat1)/2.0)**2 + \
        np.cos(lat1) * np.cos(lat2) * np.sin((lon2-lon1)/2.0)**2
    earth_radius=6371
    return earth_radius * 2 * np.arcsin(np.sqrt(a))

def tensorsize(tensor:torch.Tensor) -> float:
    return tensor.element_size() * tensor.nelement()/1e6

class METR_LA(torch.utils.data.Dataset):
    def __init__(self, data_path:os.PathLike, device:torch.device, window:int = 12, memory:int = 0, split:str = 'train', sliding_window:bool = False):
        self.window = window
        _data, data_mean, data_std = load_and_scale(data_path)
        self.data_mean = data_mean
        self.data_std = data_std
        self.node_features = torch.from_numpy(_data).to(device)
        self.memory = memory
        self.sliding_window = sliding_window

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
        _, _, adj_mat = pickle.load(open(os.path.join(data_path, 'adj_mx.pkl'), 'rb'), encoding='latin1')
        self.adj_mat = torch.from_numpy(adj_mat).to(device)
        self.n_sensors = self.node_features.shape[1]
        self.n_features = (self.memory + 1)*self.node_features.shape[2] + 1

    def __getitem__(self, index):
        data_window = []
        for m_idx in range(self.memory + 1):
            if self.sliding_window:
                data_window.append(self.node_features[index + m_idx: index + m_idx + self.window])
            else:
                data_window.append(self.node_features[m_idx + index*self.window: m_idx + (index+1)*self.window])
        data_window = torch.cat(data_window, dim=2)
        #Add a feature with the relative position inside the window.
        time_in_window = (self.window**-1)*torch.arange(self.window, device=data_window.device).unsqueeze(1).expand(-1, self.n_sensors).unsqueeze(2)
        data_window = torch.cat([data_window, time_in_window], dim=2)
        return data_window
    
    def __len__(self):
        if self.sliding_window:
            return (len(self.node_features) - self.memory - self.window)
        else:
            return (len(self.node_features) - self.memory)//self.window

