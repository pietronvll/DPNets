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
from models.fluid.utils.misc import deep_proj_P, deep_proj_S, metric_reg, fro_metric_reg, chapman_kolmogorov_reg
from flax.training.train_state import TrainState
from orbax.checkpoint import CheckpointManager, CheckpointManagerOptions, Checkpointer, PyTreeCheckpointHandler
jax.config.update("jax_debug_nans", True)

precision = jax.lax.Precision.HIGHEST
model_dir = Path(__file__).parent.parent


def loop(configs: JsonObj, key: Key):
    #Data loading
    full_data = load_data(model_dir)
    dataset, _ = merge_channels(full_data, split='train', subsample = configs.subsample)
    #Init logger
    run = wandb.init(project=configs.project_name, config=configs.to_dict(), entity='csml')
    logging.info(f"wandb run {run.name} started")
    #Init checkpointer
    ckpt_manager = init_ckptmanager(run.name)
    #Init train state
    net = CNN(configs.num_features)
    print(net.tabulate(key, dataset[0][None, ...]))
    parameters = {}
    for i in range(configs.max_lagtime + 1):
        parameters[f'params_{i + 1}'] = net.init(key, dataset[0][None, ...])['params']
    tx = optax.adam(learning_rate=configs.lr)
    state = TrainState.create(apply_fn=net.apply, params=parameters, tx=tx)

    #Single step of training
    @jax.jit
    def step(state: TrainState, batch: list[Float[Array, "B H W C"]]) -> tuple[float, TrainState]:
        cov_normalization = jax.lax.rsqrt(float(batch[0].shape[0]))
        def loss_fn(variables: dict):
            phi = [cov_normalization*state.apply_fn({'params': variables[f'params_{i + 1}']}, batch[i]) for i in range(configs.max_lagtime + 1)]
            covs = [jnp.matmul(phi[i].T, phi[i], precision=precision) for i in range(configs.max_lagtime + 1)]
            cross_covs = [jnp.matmul(phi[i].T, phi[i + 1], precision=precision) for i in range(configs.max_lagtime)]
            P = deep_proj_P(covs[0], covs[1], cross_covs[0])
            S = deep_proj_S(covs[0], covs[1], cross_covs[0])
            reg = fro_metric_reg(covs[0], configs.metric_reg)*configs.metric_reg
            loss = -S + reg
            metrics = {'train/P': P, 'train/S': S, 'train/reg': reg, 'train/cond': jnp.linalg.cond(covs[0]), 'train/rank': jnp.linalg.matrix_rank(covs[0])}
            cov_eigvalsh = jnp.linalg.eigvalsh(covs[0])
            if len(cross_covs) == 2:
                cross_cov_2 = jnp.matmul(phi[0].T, phi[2], precision=precision)
                ck_reg = chapman_kolmogorov_reg(*cross_covs, cross_cov_2, configs.ck_reg)
                loss += ck_reg -deep_proj_S(covs[0], covs[2], cross_cov_2)
                metrics['train/ck_reg'] = ck_reg        
            return loss, (metrics, cov_eigvalsh)
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        state = state.apply_gradients(grads=grads)
        metrics, cov_eigvalsh = aux
        return (loss, metrics, grads, cov_eigvalsh), state
    
    #Progress bar
    console = Console()
    text = Text()
    text.append("Training loop: ", style='magenta')
    text.append(f"{run.name}", style='bold green')
    console.print(text)
    pbar = init_pbar()

    batch_size = configs.training.batch_size if configs.training.batch_size > 0 else len(dataset) - configs.max_lagtime
    with pbar:

        training_task = pbar.add_task(description="Training", total = configs.training.max_epochs, P=.0, S=.0, reg=.0, ck_reg=.0, cond=.0, rank=0)
        #epoch_task = pbar.add_task(description="Epoch", total = len(dataset)//batch_size, loss=.0)
        #Actual training loop
        for epoch in range(configs.training.max_epochs):
            key, tr_key = jax.random.split(key)
            train_sampler = batch_iterator(len(dataset) - configs.max_lagtime, batch_size, key=tr_key, shuffle=configs.training.shuffle)
            #Epoch-wise loop
            for batch_idxs in train_sampler:
                batch = [dataset[batch_idxs + i] for i in range(configs.max_lagtime + 1)]
                (loss, metrics, grads, cov_eigvalsh), state = step(state, batch)
                if state.step%configs.training.log_every == 0:  
                    #Logging                      
                    try:
                        wandb.log(metrics, step = state.step)
                        wandb.log({'train/cov_eigvalsh': wandb.Histogram(cov_eigvalsh)}, step = state.step)
                        wandb.log(grad_pytree_to_wandb(grads), step = state.step)
                    except Exception:
                        pass
                #pbar.update(epoch_task, advance=1, loss=loss)
            #Checkpointing
            ckpt = {'state': state, 'epoch': epoch}
            ckpt_manager.save(epoch, ckpt, metrics = {'P': float(metrics['train/P'])})
            #Resetting progress bar
            #pbar.reset(epoch_task)
            if 'train/ck_reg' not in metrics.keys():
                metrics['train/ck_reg'] = 0.
            rich_compliant_metrics = {k.split('/')[1]: v for k, v in metrics.items()}
            pbar.update(training_task, advance=1, **rich_compliant_metrics)
    wandb.finish()

def grad_pytree_to_wandb(grad: dict) -> dict:
    kernels =  {'grads/' + k + '/kernel': wandb.Histogram(v['kernel']) for k, v in grad['params_in'].items()}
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
        rich.progress.TextColumn("[grey93]P:{task.fields[P]:.2e} - S:{task.fields[S]:.2e} - reg:{task.fields[reg]:.2e} - ck:{task.fields[ck_reg]:.2e} - cond:{task.fields[cond]:.2e}", justify="left"),
        transient=True,
    )
    return progress

if __name__ == "__main__":
    configs = load_json(model_dir / 'configs.json')
    key = jax.random.PRNGKey(configs.seed)
    loop(configs, key)
