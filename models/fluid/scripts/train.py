import os
from pathlib import Path
from typing import Mapping
import logging
import jax
import optax
import jax.numpy as jnp
import wandb
import rich.progress
from rich.console import Console
from rich.text import Text
from jaxtyping import Key, Float, Array
from koopnet.io import load_json, batch_iterator
from koopnet.typing import JsonObj
from models.fluid.utils.io import load_data, merge_channels
from models.fluid.utils.nn import CNN
from models.fluid.utils.misc import deep_proj_P, deep_proj_S, metric_reg, fro_metric_reg
from flax.training.train_state import TrainState
from orbax.checkpoint import CheckpointManager, CheckpointManagerOptions, Checkpointer, PyTreeCheckpointHandler
jax.config.update("jax_debug_nans", True)

CPU_DEVICE = jax.devices('cpu')[0]
precision = jax.lax.Precision.HIGHEST
model_dir = Path(__file__).parent.parent


def loop(configs: JsonObj, key: Key):
    #Data loading
    full_data = load_data(model_dir)
    dataset = merge_channels(full_data)
    #Init logger
    run = wandb.init(project=configs.project_name, config=configs.to_dict(), entity='csml')
    logging.info(f"wandb run {run.name} started")
    #Init checkpointer
    ckpt_manager = init_ckptmanager(run.name)
    #Init train state
    net = CNN(configs.num_features)
    print(net.tabulate(key, dataset[0][None, ...]))
    variables = net.init(key, dataset[0][None, ...])
    tx = optax.adam(learning_rate=configs.lr)
    state = TrainState.create(apply_fn=net.apply, params=variables['params'], tx=tx)

    #Single step of training
    @jax.jit
    def step(state: TrainState, batch: Float[Array, "B H W C"]) -> tuple[float, TrainState]:
        X, Y = batch
        n_X = jax.lax.rsqrt(float(X.shape[0]))
        n_Y = jax.lax.rsqrt(float(Y.shape[0]))
        def loss_fn(params: dict):
            phi_X = n_X*state.apply_fn({'params': params}, X)
            phi_Y = n_Y*state.apply_fn({'params': params}, Y)

            in_cov = jnp.dot(phi_X.T, phi_X)
            out_cov = jnp.dot(phi_Y.T, phi_Y)
            cross_cov = jnp.dot(phi_X.T, phi_Y)
            P = deep_proj_P(in_cov, out_cov, cross_cov)
            S = deep_proj_S(in_cov, out_cov, cross_cov)
            reg = 0.5*(fro_metric_reg(in_cov, configs.metric_reg) + fro_metric_reg(out_cov, configs.metric_reg))*configs.metric_reg
            loss = -P + reg
            metrics = {'train/loss': loss, 'train/P': P, 'train/S': S, 'train/reg': reg, 'train/cond': jnp.linalg.cond(in_cov), 'train/rank': jnp.linalg.matrix_rank(in_cov)}
            cov_eigvalsh = jnp.linalg.eigvalsh(in_cov)
            return loss, (metrics, cov_eigvalsh)
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        metrics, cov_eigvalsh = aux
        return (loss, metrics, grads, cov_eigvalsh), state
    
    #Progress bar
    console = Console()
    text = Text()
    text.append(f"Training loop: ", style='magenta')
    text.append(f"{run.name}", style='bold green')
    console.print(text)
    pbar = init_pbar()
    with pbar:
        training_task = pbar.add_task(description="Training", total = configs.training.max_epochs, loss=.0)
        epoch_task = pbar.add_task(description="Epoch", total = len(dataset)//configs.training.batch_size, loss=.0)
        #Actual training loop
        for epoch in range(configs.training.max_epochs):
            key, tr_key = jax.random.split(key)
            train_sampler = batch_iterator(len(dataset) - 1, configs.training.batch_size, key=tr_key, shuffle=configs.training.shuffle)
            #Epoch-wise loop
            for batch_idxs in train_sampler:
                X = dataset[batch_idxs]
                Y = dataset[batch_idxs + 1]
                train_batch = (X, Y)
                (loss, metrics, grads, cov_eigvalsh), state = step(state, train_batch)
                if state.step%configs.training.log_every == 0:  
                    #Logging                      
                    try:
                        wandb.log(metrics, step = state.step)
                        wandb.log({'train/cov_eigvalsh': wandb.Histogram(cov_eigvalsh)}, step = state.step)
                        wandb.log({'train/feats': wandb.Histogram(state.apply_fn({'params': state.params}, X))}, step = state.step)
                        wandb.log(grad_pytree_to_wandb(grads), step = state.step)
                    except:
                        pass
                pbar.update(epoch_task, advance=1, loss=loss)
            #Checkpointing
            ckpt = {'state': state}
            ckpt_manager.save(epoch, ckpt, metrics = {'P': float(metrics['train/P'])})
            #Resetting progress bar
            pbar.reset(epoch_task)
            pbar.update(training_task, advance=1, loss=loss)
    wandb.finish()

def grad_pytree_to_wandb(grad: dict) -> dict:
    kernels =  {'grads/' + k + '/kernel': wandb.Histogram(v['kernel']) for k, v in grad.items()}
    biases = {}
    for k, v in grad.items():
        if 'bias' in v:
            biases['grads/' + k + '/bias'] =  wandb.Histogram(v['bias']) 
    return kernels | biases

def init_ckptmanager(run_name:str) -> CheckpointManager:
    def best_fn(metrics: Mapping[str, float]) -> float:
        return metrics['P']
    options = CheckpointManagerOptions(max_to_keep=5, best_fn=best_fn, best_mode='max')
    ckpt_dir = mk_ckptdir(run_name)
    return CheckpointManager(ckpt_dir, Checkpointer(PyTreeCheckpointHandler()), options = options)

def mk_ckptdir(run_name:str) -> os.PathLike:
    #Check if the checkpoint directory exists
    ckptdir = model_dir / 'checkpoints' / run_name
    if not ckptdir.exists():
        ckptdir.mkdir(parents=True, exist_ok=True)
    return ckptdir

def init_pbar() -> rich.progress.Progress:
    progress = rich.progress.Progress(
        rich.progress.SpinnerColumn(),
        rich.progress.TextColumn("[grey93]{task.description}", justify="right"),
        rich.progress.BarColumn(complete_style="grey93"),
        rich.progress.MofNCompleteColumn(),
        rich.progress.TextColumn("[grey93]{task.fields[loss]:.3f}", justify="left"),
        transient=True,
    )
    return progress

if __name__ == "__main__":
    configs = load_json(model_dir / 'configs.json')
    key = jax.random.PRNGKey(configs.seed)
    loop(configs, key)