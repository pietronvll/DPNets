from pathlib import Path
from functools import partial
import wandb
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Key, Float, Array
from DPNets.jax.scores import DPNets_P, DPNets_S, fro_metric_reg, chapman_kolmogorov_reg
from models.utils.jax import training_greeting, batch_iterator, init_ckptmanager
from models.utils.misc import rich_pbar
from models.utils.io import load_json
from models.utils.typing import JSONNamespace
from models.traffic.utils.io import METR_LA
from models.traffic.utils.nn import Transformer
from flax.training.train_state import TrainState
from orbax.checkpoint import CheckpointManagerOptions

jax.config.update('jax_debug_nans', True)
precision = jax.lax.Precision.HIGHEST
model_path = Path(__file__).parent.parent


def loop(configs: JSONNamespace):
    #Key preparation
    root_key = jax.random.PRNGKey(seed=configs.seed)
    main_key, params_key, dropout_key = jax.random.split(key=root_key, num=3)
    #Data loading
    data_path = model_path / 'data'
    dataset = METR_LA(data_path, window=configs.window, memory=configs.memory, split='train')
    #Init model and optimizer
    transformer_args = {
        'num_heads': configs.num_heads,
        'qkv_dim': configs.qkv_dim,
        'dropout_rate': configs.dropout_rate,
        'num_blocks': configs.num_blocks,
        'output_dim': configs.output_dim
    }
    net = Transformer(**transformer_args)
    parameters = {}
    params_keys = jax.random.split(params_key, num = configs.window)
    _x = dataset[0][None, ...]
    for i in range(configs.window):
        parameters[f'params_{i + 1}'] = net.init(params_keys[i], _x, train=False)['params']
    tx = optax.adam(learning_rate=configs.lr)
    state = TrainState.create(apply_fn=net.apply, params=parameters, tx=tx)
    #Init WANDB
    run = wandb.init(project=configs.project_name, config=configs.to_dict(), entity=configs.entity)
    #Init checkpoint manager
    ckpt_dir = model_path / 'checkpoints'
    options = CheckpointManagerOptions(max_to_keep=5, best_fn= lambda m: float(m['P']), best_mode='max')
    ckpt_manager = init_ckptmanager(run.name, ckpt_dir, options)

    #Single step of training
    @partial(jax.jit, static_argnums=(2,))
    def step(state: TrainState, batch: list[Float[Array, "W N D"]], train: bool = True) -> tuple[float, TrainState]:
        cov_normalization = jax.lax.rsqrt(float(batch[0].shape[0]))
        dropout_rngs = jax.random.split(jax.random.fold_in(dropout_key, state.step), n = configs.window)   
        if train:
            split = 'train'
        else:
            split = 'val'
        def loss_fn(variables: dict):
            phi = [cov_normalization*state.apply_fn({'params': variables[f'params_{i + 1}']}, batch[i], train = train, rngs={"dropout": dropout_rngs[i]}) for i in range(configs.window)]
            covs = [jnp.matmul(phi[i].T, phi[i], precision=precision) for i in range(configs.window)]
            cross_covs = [jnp.matmul(phi[i].T, phi[i + 1], precision=precision) for i in range(configs.window - 1)]
            P = DPNets_P(covs[0], covs[1], cross_covs[0])
            S = DPNets_S(covs[0], covs[1], cross_covs[0])
            reg = fro_metric_reg(covs[0], configs.metric_reg)
            loss = -S + reg
            metrics = {split + '/P': P, split + '/S': S, split + '/reg': reg, split + '/cond': jnp.linalg.cond(covs[0]), split + '/rank': jnp.linalg.matrix_rank(covs[0])}
            if len(cross_covs) > 1:
                cross_cov_2 = jnp.matmul(phi[0].T, phi[2], precision=precision)
                ck_reg = chapman_kolmogorov_reg(cross_covs[0], cross_covs[1], cross_cov_2, configs.ck_reg)
                loss += ck_reg -DPNets_S(covs[0], covs[2], cross_cov_2)
                metrics[split + '/ck_reg'] = ck_reg        
            return loss, metrics
        if train:
            (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
            state = state.apply_gradients(grads=grads)
        else:
            _, metrics = loss_fn(state.params)
        return metrics, state
    
    metrics_schema = {'S': 0, 'P': 0, 'reg': 0, 'cond': 0, 'rank': 0}
    if configs.window > 2:
        metrics_schema['ck_reg'] = 0
    pbar = rich_pbar(metrics_schema)
    net_structure = net.tabulate(key, dataset[0][None, ...])
    training_greeting(run.name, net_structure)
    batch_size = configs.training.batch_size if configs.training.batch_size > 0 else len(dataset) - configs.window - 1
    with pbar:
        training_task = pbar.add_task(description="Training", total = configs.training.epochs, **metrics_schema)
        epoch_task = pbar.add_task(description="Epoch", total = len(dataset)//batch_size, **metrics_schema)
        #Actual training loop
        for epoch in range(configs.training.epochs):
            key, tr_key = jax.random.split(key)
            train_sampler = batch_iterator(len(dataset) - configs.window - 1, batch_size, key=tr_key, shuffle=configs.training.shuffle)
            #Epoch-wise loop
            for batch_idxs in train_sampler:
                batch = [dataset[batch_idxs + i] for i in range(configs.window)]
                train_metrics, state = step(state, batch, train=True)
                if state.step%configs.training.log_train_every == 0:  
                    wandb.log(train_metrics, step = state.step)
                train_metrics = {k[6:]: float(v) for k, v in train_metrics.items()}  
                pbar.update(epoch_task, advance=1, **train_metrics) 
            pbar.update(training_task, advance=1, **train_metrics)
            #Checkpointing
            if epoch >= 5: #Skip first 5 epochs
                ckpt_manager.save(epoch, state, metrics = train_metrics)
            #Resetting progress bar
            pbar.reset(epoch_task)
    wandb.finish()

if __name__ == "__main__":
    configs = load_json(model_path / 'configs.json')
    loop(configs)
