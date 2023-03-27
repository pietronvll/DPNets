import os
import wandb
from koopnet.io import load_json
from koopnet.typing import JsonObj
from koopnet.feature_learning import reVAMP, VAMP_2
from models.gnn.utils.nets import GraphNet
from models.gnn.utils.io import trajectory_to_graphs_list, graph_batcher, unbatch_in_out
from flax.training.train_state import TrainState
import optax
import jax
import jax.numpy as jnp
import jraph
import logging

def loop(configs: JsonObj):
    graph_list = trajectory_to_graphs_list(configs.data.topology, configs.data.trajectory, configs.data.cutoff)
    key = jax.random.PRNGKey(configs.training.PRNG_seed)
    key, subkey = jax.random.split(key)
    net = GraphNet(configs.network.embedding_dim, configs.network.latent_dims)
    print(net.tabulate(key, graph_list[0]))
    variables = net.init(key, graph_list[0])
    tx = optax.adam(learning_rate=configs.opt.learning_rate)
    state = TrainState.create(apply_fn=net.apply, params=variables['params'], tx=tx)

    @jax.jit
    def step(state: TrainState, batch: jraph.GraphsTuple) -> tuple[float, TrainState]:
        #TO DO
        n_graph = batch.n_graph - jraph.get_number_of_padding_with_graphs_graphs(batch)        
        def loss_fn(params: dict):     
            featurized_graph = state.apply_fn({'params': params}, batch)
            pass

        value, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        return value, state
    
    def evaluate(state: TrainState, batch: tuple, test_batch: tuple):
        #TO DO
        pass

    for epoch in range(configs.training.epochs):
        key, subkey = jax.random.split(key)
        batch_iterator = graph_batcher(
            graph_list, 
            configs.training.batch_size, 
            lagtime = configs.data.lagtime, 
            shuffle = configs.training.shuffle, 
            key = subkey
        )
        for batch in batch_iterator:
            train_loss, state = step(state, batch)      
            if state.step%configs.training.log_every == 0:
                #TO DO: Add train-test splits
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

if __name__ == '__main__':
    model_path, _ = os.path.split(os.path.dirname(__file__))  
    configs = load_json(os.path.join(model_path, 'configs.json'))
    numeric_level = getattr(logging, configs.misc.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError('Invalid log level: %s' % configs.misc.logging_level.upper())
    logging.basicConfig(level=numeric_level)
    wandb.init(project=configs.project_name, config=configs.to_dict(), entity='csml')
    loop(configs)
    wandb.finish()