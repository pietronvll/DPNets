import os
from types import SimpleNamespace
from genlearn.io import load_json
from genlearn.feature_learning import VN_relaxation, VAMP_score
import models.md.model
from models.md.types import TrainingState
from models.md.io import mdanalysis_dataloader, heavy_atom_distance_series, save_model

from jaxtyping import Float, Array
import jax.numpy as jnp
import jax
import haiku as hk
import optax
import numpy as np
import h5py
from torch.utils.tensorboard import SummaryWriter

def training_loop(configs:SimpleNamespace) -> hk.Params:
    feature_map = hk.without_apply_rng(hk.transform(lambda x: models.md.model.net(x, configs)))
    optimizer = optax.adam(learning_rate=configs.opt.learning_rate)
    writer = SummaryWriter()
    coordinates, box = heavy_atom_distance_series(configs.data.topology, configs.data.trajectory)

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
        return VN_relaxation(input_covariance, output_covariance, cross_covariance, vn_reg = configs.opt.reg)
    
    @jax.jit
    def update(state: TrainingState, input_data: Float[Array, 'n d'], output_data: Float[Array, 'n d']) -> TrainingState:
        """Learning rule (stochastic gradient descent)."""
        loss_value, grads = jax.value_and_grad(loss_fn)(state.params, input_data, output_data)
        updates, opt_state = optimizer.update(grads, state.opt_state)
        params = optax.apply_updates(state.params, updates)
        return loss_value, TrainingState(params, opt_state)

    num_atoms = coordinates.shape[0]
    num_distances = num_atoms * (num_atoms - 1) // 2
    initial_params = feature_map.init(jax.random.PRNGKey(seed=0), jnp.empty(num_distances,))
    initial_opt_state = optimizer.init(initial_params)
    state = TrainingState(initial_params, initial_opt_state)
    steps = 0
    key = jax.random.PRNGKey(seed = configs.data.prng_seed)
    # Training & evaluation loop.
    for epoch in range(configs.training.epochs):
        key, _k = jax.random.split(key)
        dataset = mdanalysis_dataloader(coordinates, box, configs.data.batch_size, configs.data.lagtime, shuffle = configs.data.shuffle, key=_k)
        for (X, Y) in dataset:
            loss_value, state = update(state, X, Y)
            steps = steps + 1
            if steps%configs.training.log_every == 0:
                tr_loss = np.asarray(loss_value)
                _num_data = float(X.shape[0])
                phi_X = feature_map.apply(state.params, X)
                phi_Y = feature_map.apply(state.params, Y)
                input_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_X.T, phi_X)
                output_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_Y.T, phi_Y)
                cross_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_X.T, phi_Y)
                vmp_pinv = np.asarray(VAMP_score(input_covariance, output_covariance, cross_covariance, strategy='pinv'))
                print(f"{steps}: reVAMP {-1.0*tr_loss:.3f} \t VAMP {-1.0*vmp_pinv:.3f}")
                writer.add_scalars("Score", {
                    'train': -1.0*tr_loss,
                    'VAMP2': -1.0*vmp_pinv
                }, steps) 
    return state.params

if __name__ == '__main__':
    cfg_path = os.path.join(os.path.dirname(__file__), 'configs.json')
    configs = load_json(cfg_path)
    params = training_loop(configs)
    base_path = os.path.join(os.path.dirname(__file__), 'trained_models')
    save_model(params, configs, models.md.model, base_path)