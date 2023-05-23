from pathlib import Path
import wandb
from functools import partial
from models.utils.io import load_json
from models.utils.jax import batch_iterator, init_ckptmanager, training_greeting
from models.utils.misc import rich_pbar
from models.utils.typing import JSONNamespace
from DPNets.jax.scores import DPNets_P, DPNets_S, vn_metric_reg
from models.ala2.utils.nets import MLP
from models.ala2.utils.io import load_ala2_data, scale_dataset
from flax.training.train_state import TrainState
import optax
from orbax.checkpoint import CheckpointManagerOptions
import jax
import jax.numpy as jnp

model_path = Path(__file__).parent.parent

def loop(configs: JSONNamespace):
    #Loading data
    data = load_ala2_data(model_path, 'distances')
    data, (mean, std) = scale_dataset(data)
    #Init model and optimizer
    key = jax.random.PRNGKey(0)
    net = MLP(configs.network.layer_widths)
    variables = net.init(key, data.train[0])
    tx = optax.adam(learning_rate=configs.opt.learning_rate)
    state = TrainState.create(apply_fn=net.apply, params=variables['params'], tx=tx)
    #Init WANDB
    run = wandb.init(project=configs.project_name, config=configs.to_dict(), entity=configs.entity)
    #Init checkpoint manager
    ckpt_dir = model_path / 'checkpoints'
    options = CheckpointManagerOptions(max_to_keep=5, best_fn= lambda m: float(m['P']), best_mode='max')
    ckpt_manager = init_ckptmanager(run.name, ckpt_dir, options)

    @partial(jax.jit, static_argnums=(2,))
    def step(state: TrainState, batch: tuple, val: bool = False) -> tuple[float, TrainState]:
        X, Y = batch
        n_X = jax.lax.rsqrt(float(X.shape[0]))
        n_Y = jax.lax.rsqrt(float(Y.shape[0]))
        split = 'train'
        if val:
            split = 'val'
        def loss_fn(params: dict):     
            phi_X = n_X*state.apply_fn({'params': params}, X)
            phi_Y = n_Y*state.apply_fn({'params': params}, Y)
            in_cov = jnp.dot(phi_X.T, phi_X)
            out_cov = jnp.dot(phi_Y.T, phi_Y)
            cross_cov = jnp.dot(phi_X.T, phi_Y)
            S = DPNets_S(in_cov, out_cov, cross_cov)
            P = DPNets_P(in_cov, out_cov, cross_cov, epsilon=0)
            vn_reg = vn_metric_reg(in_cov, configs.training.von_neumann_reg)
            metrics = {
                split + '/S': S,
                split + '/P': P,
                split + '/vn_reg': vn_reg
            }
            return -S + vn_reg, metrics 
        if val:
            value, metrics = loss_fn(state.params)
        else:
            (value, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
            state = state.apply_gradients(grads=grads)
        return value, state, metrics

    metrics_schema = {'S': 0, 'P': 0, 'vn_reg': 0}
    pbar = rich_pbar(metrics_schema)
    n_train = data.train.shape[0] - configs.training.lagtime
    net_structure = net.tabulate(key, data.train[0])
    training_greeting(run.name, net_structure)

    with pbar:
        num_batches = configs.training.epochs*n_train//configs.training.batch_dim
        training_task = pbar.add_task(description="Training", total = num_batches, **metrics_schema)
        for epoch in range(configs.training.epochs):
            key, _k = jax.random.split(key)
            idxs = batch_iterator(n_train, configs.training.batch_dim, key=_k, shuffle=True)
            for batch_idxs in idxs:
                batch = (data.train[batch_idxs], data.train[batch_idxs + configs.training.lagtime])
                _, state, train_metrics = step(state, batch, val=False)
                if state.step%configs.training.log_every == 0:
                    val_batch = (data.test[batch_idxs], data.test[batch_idxs + configs.training.lagtime])
                    _, _, val_metrics = step(state, val_batch, val=True)
                    metrics = val_metrics | train_metrics                    
                    wandb.log(metrics, step=state.step)
                train_metrics = {k[6:]: float(v) for k, v in train_metrics.items()}  
                pbar.update(training_task, advance=1, **train_metrics) 
            #Remove 'train/' prefix from metrics
            #Checkpointing
            if epoch >= 5: #Skip first 5 epochs
                ckpt_manager.save(epoch, state, metrics = train_metrics)
            #Update progress bar
    wandb.finish()

if __name__ == '__main__':
    configs = load_json(model_path / 'configs.json')
    loop(configs)
    wandb.finish()