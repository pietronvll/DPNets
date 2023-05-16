import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"
from typing import Mapping
from pathlib import Path
from orbax.checkpoint import CheckpointManager, CheckpointManagerOptions, Checkpointer, PyTreeCheckpointHandler


if __name__ == '__main__':
    run_slug = 'drawn-shape-74'
    ckpt_path = Path(f'/home/novelli/koopnet/models/fluid/checkpoints/{run_slug}') 
    def best_fn(metrics: Mapping[str, float]) -> float:
        return metrics['P']
    options = CheckpointManagerOptions(max_to_keep=5, best_fn=best_fn, best_mode='max')
    mngr = CheckpointManager(ckpt_path, Checkpointer(PyTreeCheckpointHandler()), options = options)
    restored = mngr.restore(mngr.best_step())
    print(restored)