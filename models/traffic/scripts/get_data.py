import os
import zipfile
import numpy as np
import logging
import requests
from tqdm import tqdm
import pathlib
import functools
import shutil
import pandas as pd

def download(url, filename: os.PathLike):
    #Adapted from https://stackoverflow.com/questions/37573483/progress-bar-while-download-file-over-http-with-requests
    r = requests.get(url, stream=True, allow_redirects=True)
    if r.status_code != 200:
        r.raise_for_status()  # Will only raise for 4xx codes, so...
        raise RuntimeError(f"Request to {url} returned status code {r.status_code}")
    file_size = int(r.headers.get('Content-Length', 0))

    path = pathlib.Path(filename).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    desc = "(Unknown total file size)" if file_size == 0 else ""
    r.raw.read = functools.partial(r.raw.read, decode_content=True)  # Decompress if needed
    with tqdm.wrapattr(r.raw, "read", total=file_size, desc=desc) as r_raw:
        with path.open("wb") as f:
            shutil.copyfileobj(r_raw, f)
    return path

def unzip_in_place(filename: os.PathLike):
    path = pathlib.Path(filename).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(path.parent)
    return path.parent

def postprocess_data(path: os.PathLike):
    A = np.load(os.path.join(path, "adj_mat.npy"))
    X = np.load(os.path.join(path, "node_values.npy"))# Time - Nodes - Features
    X = X.astype(np.float32)

    # Normalise as in DCRNN paper (via Z-Score Method)
    means = np.mean(X, axis=(0, 1))
    X = X - means.reshape(1, 1, -1)
    stds = np.std(X, axis=(0, 1))
    X = X / stds.reshape(1, 1, -1)
    #Save A and X with savez, where A is the adjacency matrix and X is the node features
    np.savez(os.path.join(path, "metr_LA.npz"), adj_mat=A, node_features=X)

def cleanup(path: os.PathLike):
    #Remove the files adj_mat.npy, node_values.npy and METR-LA.zip from path
    logging.info("Removing files from %s", path)
    os.remove(os.path.join(path, "adj_mat.npy"))
    logging.info("Removed adj_mat.npy")
    os.remove(os.path.join(path, "node_values.npy"))
    logging.info("Removed node_values.npy")
    os.remove(os.path.join(path, "METR-LA.zip"))
    logging.info("Removed METR-LA.zip")

if __name__ == '__main__':
    model_path, _ = os.path.split(os.path.dirname(__file__))
    data_path = os.path.join(model_path, 'data/')
    file_url = 'https://graphmining.ai/temporal_datasets/METR-LA.zip'
    file_name = 'METR-LA.zip'
    if not os.path.exists(data_path):  
        os.makedirs(data_path)
        download(file_url, os.path.join(data_path, file_name))
        unzip_in_place(os.path.join(data_path, file_name))
        postprocess_data(data_path)
        cleanup(data_path)
    else:
        logging.warn("Warning: data folder already exists. Remove it manually if you want to download the data again.")