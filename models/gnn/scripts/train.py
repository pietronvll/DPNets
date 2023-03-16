import os
from types import SimpleNamespace
from koopnet.io import load_json
from koopnet.feature_learning import VN_relaxation, VAMP_score
import models.gnn.utils.nets
from models.gnn.utils.typing import TrainingState
from models.gnn.utils.io import mdanalysis_dataloader, heavy_atom_distance_series, save_model

from jaxtyping import Float, Array
import jax.numpy as jnp
import jax
import haiku as hk
import optax
import numpy as np
from datetime import datetime
import tensorflow as tf

def training_loop(configs:SimpleNamespace, base_path:str) -> hk.Params:
    feature_map = hk.without_apply_rng(hk.transform(lambda x: models.gnn.utils.nets.net(x, configs)))
    optimizer = optax.adam(learning_rate=configs.opt.learning_rate)
    distances = heavy_atom_distance_series(configs.data.topology, configs.data.trajectory, standardize = configs.data.standardize)

    @jax.jit
    def cov(params:hk.Params, X: Float[Array, 'n d'], Y: Float[Array, 'n d']) -> Float[Array, 'd d']:
        _num_data = float(X.shape[0])
        phi_X = feature_map.apply(params, X)
        phi_Y = feature_map.apply(params, Y)
        return jax.lax.reciprocal(_num_data)*jnp.dot(phi_X.T, phi_Y)

    @jax.jit
    def loss_fn(params:hk.Params, input_data: Float[Array, 'n d'], output_data: Float[Array, 'n d']) -> Float:
        input_covariance = cov(params, input_data, input_data)
        output_covariance = cov(params, output_data, output_data)
        cross_covariance = cov(params, input_data, output_data)
        return VN_relaxation(input_covariance, output_covariance, cross_covariance, vn_reg = configs.opt.reg)
    
    @jax.jit
    def update(state: TrainingState, input_data: Float[Array, 'n d'], output_data: Float[Array, 'n d']) -> TrainingState:
        """Learning rule (stochastic gradient descent)."""
        loss_value, grads = jax.value_and_grad(loss_fn)(state.params, input_data, output_data)
        updates, opt_state = optimizer.update(grads, state.opt_state)
        params = optax.apply_updates(state.params, updates)
        return loss_value, TrainingState(params, opt_state)

    @jax.jit
    def evaluate(state: TrainingState, input_data: Float[Array, 'n d'], output_data: Float[Array, 'n d']) -> Float:
        input_covariance = cov(state.params, input_data, input_data)
        output_covariance = cov(state.params, output_data, output_data)
        cross_covariance = cov(state.params, input_data, output_data)
        bare_reVAMP = VN_relaxation(input_covariance, output_covariance, cross_covariance, vn_reg = 0.0)
        VAMP = VAMP_score(input_covariance, output_covariance, cross_covariance, strategy='pinv')
        return bare_reVAMP, VAMP

    initial_params = feature_map.init(jax.random.PRNGKey(seed=0), jnp.empty(distances.shape[1:],))
    initial_opt_state = optimizer.init(initial_params)
    state = TrainingState(initial_params, initial_opt_state)
    processed_frames = 0
    key = jax.random.PRNGKey(seed = configs.data.prng_seed)
    # Training & evaluation loop.
    print("Starting training loop...")
    batch_idx = 0

    VAMP_writer = tf.summary.create_file_writer(base_path + "/VAMP")
    reVAMP_writer = tf.summary.create_file_writer(base_path + "/reVAMP")
    bare_reVAMP_writer = tf.summary.create_file_writer(base_path + "/bare_reVAMP")

    for epoch in range(configs.training.epochs):
        key, _k = jax.random.split(key)
        dataset = mdanalysis_dataloader(distances, configs.data.batch_size, configs.data.lagtime, shuffle = configs.data.shuffle, key=_k)
        for (X, Y) in dataset:
            batch_idx += 1
            reVAMP, state = update(state, X, Y)
            processed_frames += X.shape[0]
            if batch_idx%configs.training.log_every == 0:
                bare_reVAMP, VAMP = evaluate(state, X, Y)
                print(f"Epoch[{epoch}/{configs.training.epochs}], Frames:{processed_frames:.2e}: reVAMP {-1.0*bare_reVAMP.item():.3f} \t VAMP {-1.0*VAMP.item():.3f}")
                with VAMP_writer.as_default():
                    tf.summary.scalar("score", -1.0*VAMP.item(), step=processed_frames)
                with reVAMP_writer.as_default():
                    tf.summary.scalar("score", -1.0*reVAMP.item(), step=processed_frames)
                with bare_reVAMP_writer.as_default():
                    tf.summary.scalar("score", -1.0*bare_reVAMP.item(), step=processed_frames)
    return state.params

if __name__ == '__main__':
    cfg_path = os.path.join(os.path.dirname(__file__), 'configs.json')
    configs = load_json(cfg_path)
    timestamp = datetime.now().strftime("%H%M_%-d%b%-y")
    base_path = os.path.join(os.path.dirname(__file__), "runs/", timestamp)
    params = training_loop(configs, base_path)
    save_model(params, configs, models.gnn.utils.nets, base_path)