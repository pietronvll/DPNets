import os
from pathlib import Path
from typing import Mapping
import logging
import jax
import optax
import jax.numpy as jnp
import wandb
import rich.progress
from jaxtyping import Key, Float, Array
from koopnet.io import load_json, batch_iterator
from koopnet.typing import JsonObj
from models.langevin.utils.io import load_data
from models.langevin.utils.nn import MLP
from models.langevin.utils.misc import dpot, d2pot, deep_proj_P, deep_proj_S, metric_reg
from flax.training.train_state import TrainState
from orbax.checkpoint import CheckpointManager, CheckpointManagerOptions, Checkpointer, PyTreeCheckpointHandler

precision = jax.lax.Precision.HIGHEST
model_dir = Path(__file__).parent.parent #models/langevin

def loop(configs: JsonObj, key: Key):
    #Data loading
    train_dataset, metadata = load_data(model_dir, split = 'train')
    val_dataset, _ = load_data(model_dir, split = 'val')
    inv_gamma = 1.0/metadata['gamma']
    kBT = metadata['kBT']
    #Init logger
    run = wandb.init(project=configs.project_name, config=configs.to_dict(), entity='csml')
    logging.info(f"wandb run {run.name} started")
    #Init checkpointer
    ckpt_manager = init_ckptmanager(configs, run.name)
    #Init train state
    net = MLP(configs.mlp_layers)
    print(net.tabulate(key, train_dataset[0]))
    variables = net.init(key, train_dataset[0])
    tx = optax.adam(learning_rate=configs.lr)
    state = TrainState.create(apply_fn=net.apply, params=variables['params'], tx=tx)

    _dnet = jax.jacfwd(net.apply, argnums=1)
    dnet = jax.vmap(_dnet, in_axes=(None, 0))
    d2net = jax.vmap(jax.jacfwd(_dnet, argnums=1), in_axes=(None, 0))

    @jax.jit
    def step(state: TrainState, batch: Float[Array, "n"]) -> tuple[float, TrainState]:
        cov_norm = jax.lax.rsqrt(float(batch.shape[0]))
        def loss_fn(params: dict):
            variables = {'params': params}
            # Batch [n, 1]
            psi = state.apply_fn(variables, batch)*cov_norm # [n, d]
            dPsi = jnp.squeeze(dnet(variables, batch)) # [n, d]
            d2Psi = jnp.squeeze(d2net(variables, batch)) # [n, d]
            dV = dpot(jnp.squeeze(batch))
            d2V = d2pot(jnp.squeeze(batch))*kBT  
            dX = (((dV*dPsi.T) + d2Psi.T + d2V).T)*inv_gamma*cov_norm
            cov = jnp.matmul(psi.T, psi, precision=precision)
            dCov = jnp.matmul(psi.T, dX, precision=precision)
            return -1*deep_proj_S(cov, dCov) + metric_reg(cov, configs.metric_reg)
        value, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        return value, state
    
    @jax.jit
    def eval_metrics(state: TrainState, batch: Float[Array, "n"]) -> tuple[float]:
        cov_norm = jax.lax.rsqrt(float(batch.shape[0]))
        variables = {'params': state.params}
        # Batch [n, 1]
        psi = state.apply_fn(variables, batch)*cov_norm # [n, d]
        dPsi = jnp.squeeze(dnet(variables, batch)) # [n, d]
        d2Psi = jnp.squeeze(d2net(variables, batch)) # [n, d]
        dV = dpot(jnp.squeeze(batch))
        d2V = d2pot(jnp.squeeze(batch))*kBT  
        dX = (((dV*dPsi.T) + d2Psi.T + d2V).T)*inv_gamma*cov_norm
        cov = jnp.matmul(psi.T, psi, precision=precision)
        dCov = jnp.matmul(psi.T, dX, precision=precision)
        return deep_proj_S(cov, dCov), deep_proj_P(cov, dCov), metric_reg(cov, configs.metric_reg)

    
    key, val_key = jax.random.split(key)
    val_sampler = batch_iterator(len(val_dataset), configs.validation.batch_size, key=val_key, shuffle=configs.validation.shuffle)
    pbar = init_pbar()
    with pbar:
        for epoch in pbar.track(range(configs.training.max_epochs), description="Epochs"):
            key, tr_key = jax.random.split(key)
            train_sampler = batch_iterator(len(train_dataset), configs.training.batch_size, key=tr_key, shuffle=configs.training.shuffle)
            for batch_idxs in train_sampler:
                train_batch = train_dataset[batch_idxs]
                _, state = step(state, train_batch)      
                if state.step%configs.training.log_every == 0:            
                    S, P, reg = eval_metrics(state, train_batch)
                    metrics = {'train/S': S, 'train/P': P, 'train/reg': reg}
                    #Logging
                    wandb.log(metrics, step = state.step)
        #Validation at the end of any epoch
        if epoch%10 == 0:
            try:
                val_batch = val_dataset[next(val_sampler)]
            except StopIteration:
                key, val_key = jax.random.split(key)
                val_sampler = batch_iterator(len(val_dataset), configs.validation.batch_size, key=val_key, shuffle=configs.validation.shuffle)
                val_batch = val_dataset[next(val_sampler)]
            S, P, reg = eval_metrics(state, val_batch)
            metrics = {'val/S': S, 'val/P': P, 'val/reg': reg}
            #Checkpointing
            orbax_metrics = {'val_S': S, 'val_P': P, 'val_reg': reg}
            ckpt = {'state': state, 'metrics': orbax_metrics, 'configs': configs.to_dict(), 'data_info': metadata}
            #ckpt_manager.save(state.step, ckpt, metrics=orbax_metrics)
            #Logging
            wandb.log(metrics, step = state.step)
    wandb.finish()

def init_ckptmanager(configs: JsonObj, run_name:str) -> CheckpointManager:
    def best_fn(metrics: Mapping[str, float]) -> float:
        return metrics['val_P']
    options = CheckpointManagerOptions(max_to_keep=5, best_fn=best_fn)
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
        rich.progress.TextColumn("[green]{task.description}", justify="right"),
        rich.progress.BarColumn(complete_style="green"),
        rich.progress.MofNCompleteColumn(),
        transient=True
    )
    return progress

if __name__ == "__main__":
    configs = load_json(model_dir / 'configs.json')
    loop(configs, jax.random.PRNGKey(configs.seed))