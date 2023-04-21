import os
import wandb
from koopnet.io import load_json, batch_iterator
from koopnet.typing import JsonObj
from koopnet.feature_learning import reVAMP, VAMP_2
from flax.training.train_state import TrainState
import optax
import jax
import jax.numpy as jnp
import logging

def loop(configs: JsonObj):
    data = load_ala2_data('distances')
    key = jax.random.PRNGKey(0)
    net = MLP(configs.network.layer_widths)
    print(net.tabulate(key, data.train[0]))
    variables = net.init(key, data.train[0])
    tx = optax.adam(learning_rate=configs.opt.learning_rate)
    state = TrainState.create(apply_fn=net.apply, params=variables['params'], tx=tx)

    @jax.jit
    def step(state: TrainState, batch: tuple) -> tuple[float, TrainState]:
        X, Y = batch
        n_X = jax.lax.rsqrt(float(X.shape[0]))
        n_Y = jax.lax.rsqrt(float(Y.shape[0]))

        def loss_fn(params: dict):     
            phi_X = n_X*state.apply_fn({'params': params}, X)
            phi_Y = n_Y*state.apply_fn({'params': params}, Y)

            in_cov = jnp.dot(phi_X.T, phi_X)
            out_cov = jnp.dot(phi_Y.T, phi_Y)
            cross_cov = jnp.dot(phi_X.T, phi_Y)
            return reVAMP(in_cov, out_cov, cross_cov, vn_reg = configs.training.von_neumann_reg)

        value, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        return value, state
    
    def evaluate(state: TrainState, batch: tuple, test_batch: tuple):
        def covs_fn(params: dict, batch: tuple) -> tuple:
            X, Y = batch
            n_X = jax.lax.rsqrt(float(X.shape[0]))
            n_Y = jax.lax.rsqrt(float(Y.shape[0]))
            phi_X = n_X*state.apply_fn({'params': params}, X)
            phi_Y = n_Y*state.apply_fn({'params': params}, Y)
            in_cov = jnp.dot(phi_X.T, phi_X)
            out_cov = jnp.dot(phi_Y.T, phi_Y)
            cross_cov = jnp.dot(phi_X.T, phi_Y)
            return in_cov, out_cov, cross_cov
        train_VAMP = VAMP_2(*covs_fn(state.params, batch), strategy='pinv')
        test_VAMP = VAMP_2(*covs_fn(state.params, test_batch), strategy='pinv')
        test_loss = reVAMP(*covs_fn(state.params, test_batch), vn_reg = configs.training.von_neumann_reg)
        return train_VAMP, test_VAMP, test_loss

    n_train = data.train.shape[0] - configs.training.lagtime
    for epoch in range(configs.training.epochs):
        key, _k = jax.random.split(key)
        idxs = batch_iterator(n_train, configs.training.batch_dim, key=_k, shuffle=True)
        for batch_idxs in idxs:
            batch = (data.train[batch_idxs], data.train[batch_idxs + configs.training.lagtime])
            train_loss, state = step(state, batch)      
            if state.step%configs.training.log_every == 0:
                test_batch = (data.test[batch_idxs], data.test[batch_idxs + configs.training.lagtime])
                train_VAMP, test_VAMP, test_loss = evaluate(state, batch, test_batch)
                print(f"{state.step}: reVAMP {-test_loss:.3f} \t VAMP_2 {-test_VAMP:.3f}")
                wandb.log({
                    'train_loss': -train_loss, 
                    'test_loss': -test_loss, 
                    'train_VAMP': -train_VAMP, 
                    'test_VAMP': -test_VAMP
                }, step=state.step)
    return state

if __name__ == "__main__":
    model_path, _ = os.path.split(os.path.dirname(__file__))  
    configs = load_json(os.path.join(model_path, 'configs.json'))
    numeric_level = getattr(logging, configs.misc.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError('Invalid log level: %s' % configs.misc.logging_level.upper())
    logging.basicConfig(level=numeric_level)
    wandb.init(project=configs.project_name, config=configs.to_dict(), entity='csml')
    loop(configs)
    wandb.finish()