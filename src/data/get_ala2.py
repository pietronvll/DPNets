import functools
import pathlib
import shutil
import requests
import os
from tqdm import tqdm
from warnings import warn

def download(url, filename):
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

def get(project_dir):
    base_url = "http://ftp.imp.fu-berlin.de/pub/cmb-data/"
    files = [
        "alanine-dipeptide-3x250ns-backbone-dihedrals.npz",
        "alanine-dipeptide-3x250ns-heavy-atom-distances.npz",
    ]
    data_path = project_dir + '/data/raw/ala2'
    if not os.path.exists(data_path):  
        os.makedirs(data_path)
    else:
        warn("Warning: data folder already exists. Removing it and downloading new data.")
        shutil.rmtree(data_path)
        #Remove existing files
    for file in files:
        download(base_url + file, data_path + '/' + file)

if __name__ == "__main__":
    project_dir = str(pathlib.Path(__file__).resolve().parents[2])
    get(project_dir)