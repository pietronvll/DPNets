import os
from types import SimpleNamespace
from typing import Optional
from genlearn.io import load_json
from genlearn.feature_learning import VN_relaxation, VAMP_score
import models.ala2.model
from models.ala2.types import TrainingState
from models.ala2.io import load_ala2_dataset, lagged_dataset, save_model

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

        # #Mean
        # phi_X = phi_X - jnp.mean(phi_X, axis = 0)
        # phi_Y = phi_Y - jnp.mean(phi_Y, axis = 0)

        input_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_X.T, phi_X)
        output_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_Y.T, phi_Y)
        cross_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_X.T, phi_Y)
        #return VN_relaxation(input_covariance, output_covariance, cross_covariance, vn_reg = configs.opt.reg)
        return VAMP_score(input_covariance, output_covariance, cross_covariance, strategy='pinv')
    
    @jax.jit
    def update(state: TrainingState, input_data: Float[Array, 'n d'], output_data: Float[Array, 'n d']) -> TrainingState:
        """Learning rule (stochastic gradient descent)."""
        loss_value, grads = jax.value_and_grad(loss_fn)(state.params, input_data, output_data)
        updates, opt_state = optimizer.update(grads, state.opt_state)
        params = optax.apply_updates(state.params, updates)
        return loss_value, TrainingState(params, opt_state)

    def batch_dataset(num_samples:int, num_batches:int, shuffle:bool=False, seed:Optional[int]= 0):
        idxs = jnp.arange(num_samples)
        if shuffle:
            key = jax.random.PRNGKey(seed=seed)
            idxs = jax.random.permutation(key, idxs)
        for i in range(num_samples // num_batches):
            yield idxs[num_batches*i:num_batches*(i+1)]

    initial_params = feature_map.init(jax.random.PRNGKey(seed=0),X_train[0])
    initial_opt_state = optimizer.init(initial_params)
    state = TrainingState(initial_params, initial_opt_state)
    steps = 0
    # Training & evaluation loop.
    for epoch in range(configs.training.epochs):
        idxs = batch_dataset(num_training_samples, configs.training.batch_dim)
        for batch_idxs in idxs:
            batch_X = X_train[batch_idxs]
            batch_Y = Y_train[batch_idxs]
            loss_value, state = update(state, batch_X, batch_Y)
            steps = steps + 1
            if steps%configs.training.log_every == 0:
                tr_loss = np.asarray(loss_value)
                ts_loss = np.asarray(loss_fn(state.params, X_test[batch_idxs], Y_test[batch_idxs]))
                
                _num_data = float(X_test[batch_idxs].shape[0])
                phi_X = feature_map.apply(state.params, X_test[batch_idxs])
                phi_Y = feature_map.apply(state.params, Y_test[batch_idxs])
                input_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_X.T, phi_X)
                output_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_Y.T, phi_Y)
                cross_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_X.T, phi_Y)

                vmp_pinv = -1.0*np.asarray(VAMP_score(input_covariance, output_covariance, cross_covariance, strategy='pinv'))
                #vmp_trunc = -1.0*np.asarray(VAMP_score(input_covariance, output_covariance, cross_covariance, strategy='trunc'))

                print(f"{steps}: reVAMP {-1.0*ts_loss:.3f} \t VAMP {vmp_pinv:.3f}")
                writer.add_scalars("Score", {
                    'train': -1.0*tr_loss,
                    'test': -1.0*ts_loss,
                    'VAMP2': vmp_pinv
                }, steps) 
    return state.params

if __name__ == '__main__':
    cfg_path = os.path.join(os.path.dirname(__file__), 'configs.json')
    configs = load_json(cfg_path)
    params = training_loop(configs)
    base_path = os.path.join(os.path.dirname(__file__), 'trained_models')
    save_model(params, configs, models.ala2.model, base_path)