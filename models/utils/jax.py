import os
from pathlib import Path
from typing import Optional, Any
from rich.console import Console
from rich.text import Text
import jax
import jax.numpy as jnp
from orbax.checkpoint import Checkpointer, CheckpointManager, CheckpointManagerOptions, PyTreeCheckpointHandler

def batch_iterator(num_samples:int, batch_size:int, shuffle:bool=False, key=None):
    idxs = jnp.arange(num_samples)
    if shuffle:
        idxs = jax.random.permutation(key, idxs)
    for i in range(num_samples // batch_size):
        yield idxs[batch_size*i:batch_size*(i+1)]

def init_ckptmanager(run_name:str, ckpt_dir: Path, options: CheckpointManagerOptions) -> CheckpointManager:
    run_ckpt_dir = ckpt_dir / run_name
    if not run_ckpt_dir.exists():
        run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    return CheckpointManager(run_ckpt_dir, Checkpointer(PyTreeCheckpointHandler()), options = options)

def training_greeting(run_name:str, net_structure:Optional[Any] = None):
    if net_structure is not None:
        print(net_structure)
    console = Console()
    text = Text()
    text.append("Training loop: ", style='magenta')
    text.append(f"{run_name}", style='bold green')
    console.print(text)