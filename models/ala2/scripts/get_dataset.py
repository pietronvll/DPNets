import functools
import pathlib
import shutil
import requests
import os
from warnings import warn
from rich.progress import Progress, DownloadColumn, TextColumn, TransferSpeedColumn, TimeRemainingColumn

base_url = "http://ftp.imp.fu-berlin.de/pub/cmb-data/"
files = [
    "alanine-dipeptide-3x250ns-backbone-dihedrals.npz",
    "alanine-dipeptide-3x250ns-heavy-atom-distances.npz",
    "alanine-dipeptide-3x250ns-heavy-atom-positions.npz"
]

def download(base_url, data_path, filename):
    # Adapted from https://stackoverflow.com/questions/37573483/progress-bar-while-download-file-over-http-with-requests
    url = base_url + filename
    r = requests.get(url, stream=True, allow_redirects=True)
    if r.status_code != 200:
        r.raise_for_status()  # Will only raise for 4xx codes, so...
        raise RuntimeError(f"Request to {url} returned status code {r.status_code}")
    file_size = int(r.headers.get('Content-Length', 0))

    full_path = data_path / filename
    path = pathlib.Path(full_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    r.raw.read = functools.partial(r.raw.read, decode_content=True)  # Decompress if needed

    with Progress(
        TextColumn("[bold blue]Downloading {task.fields[filename]}", justify="right"),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn()
    ) as progress:
        task = progress.add_task("Downloading...", filename=filename, total=file_size, completed=0)
        with path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                progress.update(task, advance=len(chunk))

    return path

if __name__ == '__main__':
    model_path = pathlib.Path(__file__).parent.parent
    data_path = model_path / 'data'
    if not os.path.exists(data_path):  
        os.makedirs(data_path)
    else:
        warn("Warning: data folder already exists. Removing it and downloading new data.")
        shutil.rmtree(data_path)
        #Remove existing files
    for file in files:
        download(base_url, data_path, file)