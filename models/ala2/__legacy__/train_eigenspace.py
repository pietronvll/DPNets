import os
from types import SimpleNamespace
from typing import Optional
from models.utils.io import load_json
from koopnet.feature_learning import eigenspace_loss
import models.ala2.model
from models.ala2.utils.typing import TrainingState
from models.ala2.utils.io import load_ala2_dataset, lagged_dataset, save_model

from jaxtyping import Float, Array
import jax.numpy as jnp
import jax
import haiku as hk
import optax
import numpy as np
from torch.utils.tensorboard import SummaryWriter

def training_loop(configs:SimpleNamespace) -> hk.Params:
    feature_map = hk.without_apply_rng(hk.transform(lambda x: models.ala2.model.net(x, configs)))
    optimizer = optax.adam(learning_rate=configs.opt.learning_rate)
    datasets = load_ala2_dataset()
    writer = SummaryWriter()
    X_train, Y_train = lagged_dataset(datasets.train.distances, lagtime=configs.training.lagtime)
    num_training_samples = X_train.shape[0]
    X_test, Y_test = lagged_dataset(datasets.test.distances, lagtime=configs.training.test_lagtime)

    def loss_fn(params:hk.Params, input_data: Float[Array, 'n d'], output_data: Float[Array, 'n d']) -> Float:
        _num_data = float(input_data.shape[0])
        phi_X = feature_map.apply(params, input_data)
        phi_Y = feature_map.apply(params, output_data)
        num_features = configs.network.layer_widths[-1]//2
        left_X = phi_X[:, :num_features]
        right_X = phi_X[:, num_features:]
        right_Y = phi_Y[:, num_features:]

        # #Mean
        # phi_X = phi_X - jnp.mean(phi_X, axis = 0)
        # phi_Y = phi_Y - jnp.mean(phi_Y, axis = 0)

        right_cov_X = jax.lax.reciprocal(_num_data)*jnp.dot(right_X.T, right_X)
        left_right_cov_X = jax.lax.reciprocal(_num_data)*jnp.dot(left_X.T, right_X)
        left_right_cov_XY = jax.lax.reciprocal(_num_data)*jnp.dot(left_X.T, right_Y)
        
        return eigenspace_loss(right_cov_X, left_right_cov_X, left_right_cov_XY)
    
    @jax.jit
    def update(state: TrainingState, input_data: Float[Array, 'n d'], output_data: Float[Array, 'n d']) -> TrainingState:
        """Learning rule (stochastic gradient descent)."""
        loss_value, grads = jax.value_and_grad(loss_fn)(state.params, input_data, output_data)
        updates, opt_state = optimizer.update(grads, state.opt_state)
        params = optax.apply_updates(state.params, updates)
        return loss_value, TrainingState(params, opt_state)

    def batch_dataset(num_samples:int, num_batches:int, shuffle:bool=False, key=None):
        idxs = jnp.arange(num_samples)
        if shuffle:
            idxs = jax.random.permutation(key, idxs)
        for i in range(num_samples // num_batches):
            yield idxs[num_batches*i:num_batches*(i+1)]

    initial_params = feature_map.init(jax.random.PRNGKey(seed=0),X_train[0])
    initial_opt_state = optimizer.init(initial_params)
    state = TrainingState(initial_params, initial_opt_state)
    steps = 0
    key = jax.random.PRNGKey(seed=0)
    # Training & evaluation loop.
    for epoch in range(configs.training.epochs):
        key, _k = jax.random.split(key)
        idxs = batch_dataset(num_training_samples, configs.training.batch_dim, key=_k, shuffle=True)
        for batch_idxs in idxs:
            batch_X = X_train[batch_idxs]
            batch_Y = Y_train[batch_idxs]
            loss_value, state = update(state, batch_X, batch_Y)
            steps = steps + 1
            if steps%configs.training.log_every == 0:
                tr_loss = np.asarray(loss_value)
                ts_loss = np.asarray(loss_fn(state.params, X_test[batch_idxs], Y_test[batch_idxs]))

                print(f"{steps}: eigenspace_loss {ts_loss:.3f}")
                writer.add_scalars("Score", {
                    'train': tr_loss,
                    'test': ts_loss,
                }, steps) 
    return state.params

if __name__ == '__main__':
    cfg_path = os.path.join(os.path.dirname(__file__), 'configs.json')
    configs = load_json(cfg_path)
    params = training_loop(configs)
    base_path = os.path.join(os.path.dirname(__file__), 'trained_models')
    save_model(params, configs, models.ala2.model, base_path)