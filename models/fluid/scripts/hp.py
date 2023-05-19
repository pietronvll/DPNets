from pathlib import Path
from functools import partial
import wandb
import jax
import jax.numpy as jnp
import optax
import pandas as pd
from kooplearn.jax.estimators import tikhonov_regression, predict
from jaxtyping import Key, Float, Array
from DPNets.jax.scores import DPNets_P, DPNets_S, fro_metric_reg, chapman_kolmogorov_reg
from models.utils.jax import training_greeting, batch_iterator, init_ckptmanager
from models.utils.misc import rich_pbar
from models.utils.io import load_json
from models.utils.typing import JSONNamespace
from models.fluid.utils.io import load_data, merge_channels
from models.fluid.utils.nn import CNN
from flax.training.train_state import TrainState

precision = jax.lax.Precision.HIGHEST
model_path = Path(__file__).parent.parent

def loop(configs: JSONNamespace, key: Key):
    #Data loading
    full_data = load_data(model_path)
    dataset, (mean, std) = merge_channels(full_data, split='train', subsample = configs.subsample)
    test_data, _ = merge_channels(full_data, split='test', subsample=configs['subsample'])
    #Init model and optimizer
    net = CNN(configs.num_features)
    parameters = {}
    for i in range(configs.max_lagtime + 1):
        parameters[f'params_{i + 1}'] = net.init(key, dataset[0][None, ...])['params']
    tx = optax.adam(learning_rate=configs.lr)
    state = TrainState.create(apply_fn=net.apply, params=parameters, tx=tx)

    #Single step of training
    @partial(jax.jit, static_argnums=(2,))
    def step(state: TrainState, batch: list[Float[Array, "B H W C"]], train: bool = True) -> tuple[float, TrainState]:
        cov_normalization = jax.lax.rsqrt(float(batch[0].shape[0]))
        if train:
            split = 'train'
        else:
            split = 'val'
        def loss_fn(variables: dict):
            phi = [cov_normalization*state.apply_fn({'params': variables[f'params_{i + 1}']}, batch[i]) for i in range(configs.max_lagtime + 1)]
            covs = [jnp.matmul(phi[i].T, phi[i], precision=precision) for i in range(configs.max_lagtime + 1)]
            cross_covs = [jnp.matmul(phi[i].T, phi[i + 1], precision=precision) for i in range(configs.max_lagtime)]
            P = DPNets_P(covs[0], covs[1], cross_covs[0])
            S = DPNets_S(covs[0], covs[1], cross_covs[0])
            reg = fro_metric_reg(covs[0], configs.metric_reg)*configs.metric_reg
            loss = -P + reg
            metrics = {split + '/P': P, split + '/S': S, split + '/reg': reg, split + '/cond': jnp.linalg.cond(covs[0]), split + '/rank': jnp.linalg.matrix_rank(covs[0])}
            if len(cross_covs) == 2:
                cross_cov_2 = jnp.matmul(phi[0].T, phi[2], precision=precision)
                ck_reg = chapman_kolmogorov_reg(*cross_covs, cross_cov_2, configs.ck_reg)
                loss += ck_reg -DPNets_S(covs[0], covs[2], cross_cov_2)
                metrics[split + '/ck_reg'] = ck_reg        
            return loss, metrics
        if train:
            (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
            state = state.apply_gradients(grads=grads)
        else:
            loss, metrics = loss_fn(state.params)
        return loss, metrics, state
    
    
    training_greeting(run.name)
    effective_n = len(dataset) - configs.max_lagtime
    failed = False
    #Actual training loop
    for epoch in range(configs.training.max_epochs):
        key, tr_key = jax.random.split(key)
        train_sampler = batch_iterator(effective_n, effective_n, key=tr_key, shuffle=configs.training.shuffle)
        idxs = next(train_sampler)
        #Epoch-wise loop
        batch = [dataset[idxs + i] for i in range(configs.max_lagtime + 1)]
        loss, train_metrics, state = step(state, batch, train=True)
        if jnp.isnan(loss).item():
            failed = True
        train_metrics = {k[6:]: float(v) for k, v in train_metrics.items()}
        break
    
    hp_metrics = {'S': 0, 'P': 0, 'reg': 0, 'cond': 0, 'rank': 0}
    if configs.max_lagtime > 1:
        hp_metrics['ck_reg'] = 0
        
    if not failed:
        num_forward_steps = 3        
        W, H = dataset.shape[1:3]
        train_Y = jnp.reshape(dataset[1:, ..., -1], (-1, W*H)) #Loading the last channel, corresponding to concentration
        test_Y = jnp.reshape(test_data[..., -1], (-1, W*H))
        #Evaluate the model
        params = state.params['params_1']
        train_features = state.apply_fn({'params': params}, dataset)
        test_features = state.apply_fn({'params': params}, test_data)
        train_covs = compute_covs(train_features)
        koopman = tikhonov_regression(train_covs[0], 1e-4)
        test_features_X = test_features[:-num_forward_steps]
        Y_pred = predict(test_features_X, koopman, train_features[1:], train_features[:-1], train_Y, num_steps=num_forward_steps)
        Y_true = test_Y[num_forward_steps:]
        #Compute the error
        mse = jnp.mean(jnp.square(Y_pred - Y_true))
        hp_metrics = train_metrics
        hp_metrics['mse'] = mse

    return failed, state.step, hp_metrics

def compute_covs(features: Float[Array, 'n d'], lagtime: int = 1) -> tuple:
    X = features[:-lagtime]
    Y = features[lagtime:]
    cov_normalization = jax.lax.rsqrt(float(X.shape[0]))
    X *= cov_normalization
    Y *= cov_normalization
    cov = jnp.matmul(X.T, X, precision=precision)
    cross_cov = jnp.matmul(X.T, Y, precision=precision)
    return cov, cross_cov

if __name__ == "__main__":
    configs = load_json(model_path / 'configs.json')
    key = jax.random.PRNGKey(configs.seed)
    loop(configs, key)
