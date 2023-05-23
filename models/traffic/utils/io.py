import os
import pandas as pd
import numpy as np
import jax.numpy as jnp
import logging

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
    data = data.astype(np.float32)

    #Scaling only the features and not the time
    data_mean = data.mean(axis=(0, 1))
    data_std = data.std(axis=(0, 1))
    data[..., 0] = (data[..., 0] - data_mean[0]) / data_std[0]
    return jnp.asarray(data), jnp.asarray(data_mean), jnp.asarray(data_std)

class METR_LA():
    def __init__(self, data_path:os.PathLike, window:int = 12, memory:int = 0, split:str = 'train', sliding_window:bool = False):
        self.window = window
        data, data_mean, data_std = load_and_scale(data_path)
        self.data_mean = data_mean
        self.data_std = data_std
        self.node_features = data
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
        self.n_sensors = self.node_features.shape[1]
        self.n_features = (self.memory + 1)*self.node_features.shape[2] + 1

    def __getitem__(self, idxs):
        data_window = []
        for m_idx in range(self.memory + 1):
            data_window.append(self.node_features[idxs + m_idx])
        
        data_window = jnp.concatenate(data_window, axis=-1)
        
        # #Add a feature with the relative position inside the window.
        # time_in_window = (self.window**-1)*jnp.arange(self.window).unsqueeze(1).expand(-1, self.n_sensors).unsqueeze(2)
        # data_window = jnp.concatenate([data_window, time_in_window], dim=2)
        return data_window
    
    def __len__(self):
        if self.sliding_window:
            return (len(self.node_features) - self.memory - self.window)
        else:
            return (len(self.node_features) - self.memory)//self.window