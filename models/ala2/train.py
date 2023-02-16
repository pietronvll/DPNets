import os
from types import SimpleNamespace
from typing import NamedTuple
from genlearn.io import load_json
from genlearn.feature_learning import RRR_VAMP_score

import jax.numpy as jnp
import jax
from jaxtyping import Float, Array
import haiku as hk
import optax
import numpy as np
from torch.utils.tensorboard import SummaryWriter

#Defining the feature map architecture


class TrainingState(NamedTuple):
    params:hk.Params
    opt_state:optax.OptState

class ALA2_data(NamedTuple):
    dihedrals: Float[Array, '...']
    distances: Float[Array, '...']
    positions: Float[Array, '...']

class ML_Datasets(NamedTuple):
    train: Float[Array, '...']
    test: Float[Array, '...']
    validation: Float[Array, '...']

def load_ala2_dataset() -> ML_Datasets:
    rel_path = os.path.join(os.path.dirname(__file__), 'data/')
    files = {
        "dihedrals": "alanine-dipeptide-3x250ns-backbone-dihedrals.npz",
        "distances": "alanine-dipeptide-3x250ns-heavy-atom-distances.npz",
        "positions": "alanine-dipeptide-3x250ns-heavy-atom-positions.npz",
    }
    array_names = [f"arr_{idx}" for idx in range(3)]
    tmp_traj = []
    for aname in array_names:
        _ala2 = ALA2_data(
            dihedrals = jnp.load(os.path.join(rel_path, files["dihedrals"]))[aname],
            distances = jnp.load(os.path.join(rel_path, files["distances"]))[aname],
            positions = jnp.load(os.path.join(rel_path, files["positions"]))[aname],
        )
        tmp_traj.append(_ala2)
    return ML_Datasets(tmp_traj[0], tmp_traj[1], tmp_traj[2])

def lagged_dataset(trajectory: Float[Array, '...'], lagtime: int = 1, num_points: int = -1)-> tuple:
    _t = trajectory[::lagtime]
    if num_points < 0: #return all
        return (_t[:-1], _t[1:])
    else:
        return (_t[:-1][:num_points], _t[1:][:num_points])

def training_loop(configs:SimpleNamespace) -> hk.Params:
    def _net(x):
        mlp = hk.nets.MLP(output_sizes=configs.network.layer_widths, name=configs.network.name)
        net = hk.Sequential([mlp, jax.nn.softmax, jnp.sqrt])
        return net(x)
    feature_map = hk.without_apply_rng(hk.transform(_net))
    optimizer = optax.adam(learning_rate=configs.opt.learning_rate)
    datasets = load_ala2_dataset()
    writer = SummaryWriter()
    X_train, Y_train = lagged_dataset(datasets.train.distances, lagtime=configs.training.lagtime)
    X_test, Y_test = lagged_dataset(datasets.test.distances, lagtime=configs.training.test_lagtime)

    def loss_fn(params:hk.Params, input_data: Float[Array, 'n d'], output_data: Float[Array, 'n d']) -> Float:
        _num_data = float(input_data.shape[0])
        phi_X = feature_map.apply(params, input_data)
        phi_Y = feature_map.apply(params, output_data)

        #Mean
        phi_X = phi_X - jnp.mean(phi_X, axis = 0)
        phi_Y = phi_Y - jnp.mean(phi_Y, axis = 0)

        input_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_X.T, phi_X)
        cross_covariance = jax.lax.reciprocal(_num_data)*jnp.dot(phi_X.T, phi_Y)
        return -1.0*RRR_VAMP_score(input_covariance, cross_covariance, tikhonov_reg=configs.opt.tikhonov_reg, p=configs.opt.VAMP_order)
    
    @jax.jit
    def update(state: TrainingState, input_data: Float[Array, 'n d'], output_data: Float[Array, 'n d']) -> TrainingState:
        """Learning rule (stochastic gradient descent)."""
        loss_value, grads = jax.value_and_grad(loss_fn)(state.params, input_data, output_data)
        updates, opt_state = optimizer.update(grads, state.opt_state)
        params = optax.apply_updates(state.params, updates)
        return loss_value, TrainingState(params, opt_state)
    
    initial_params = feature_map.init(jax.random.PRNGKey(seed=0),X_train[0])
    initial_opt_state = optimizer.init(initial_params)
    state = TrainingState(initial_params, initial_opt_state)
    # Training & evaluation loop.
    for step in range(configs.training.iterations):
        loss_value, state = update(state, X_train, Y_train)
        if step%10 == 0:
            writer.add_scalar("VAMP/training", np.asarray(loss_value), step)
            writer.add_scalar("VAMP/test", loss_fn(state.params, X_test, Y_test), step)
    print(feature_map.apply(state.params, X_train))      

if __name__ == '__main__':
    cfg_path = os.path.join(os.path.dirname(__file__), 'configs.json')
    configs = load_json(cfg_path)
    training_loop(configs)