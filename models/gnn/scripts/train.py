import os
import wandb
from koopnet.io import load_json
from koopnet.typing import JsonObj
from koopnet.feature_learning import reVAMP, VAMP_2
from models.gnn.utils.nets import GraphNet
from models.gnn.utils.io import trajectory_to_graphs_list, graph_batcher, unbatch_nodes
from models.gnn.utils.kernels import gaussian_gram_matrix_segmented
from models.gnn.utils.typing import SegmentedArray
from flax.training.train_state import TrainState
import optax
import jax
import jax.numpy as jnp
import jraph
import logging

def loop(configs: JsonObj):
    graph_list = trajectory_to_graphs_list(configs.data.topology, configs.data.trajectory, configs.data.cutoff, stop = 10000)
    key = jax.random.PRNGKey(configs.training.PRNG_seed)
    key, subkey = jax.random.split(key)
    net = GraphNet(configs.network.embedding_dim, configs.network.latent_dims)
    logging.info("Created model")
    apply_fn = jax.jit(net.apply)
    logging.info("Jitted apply function")
    print(net.tabulate(key, graph_list[0]))
    variables = net.init(key, graph_list[0])
    tx = optax.adam(learning_rate=configs.opt.learning_rate)
    state = TrainState.create(apply_fn=apply_fn, params=variables['params'], tx=tx)

    def MMD_kernel(X:SegmentedArray, Y:SegmentedArray):
        num_segments_x = jnp.max(X.segments) + 1
        num_segments_y = jnp.max(Y.segments) + 1
        K = gaussian_gram_matrix_segmented(
            configs.kernel.lengthscale, 
            X.features, 
            Y.features, 
            X.segments, 
            Y.segments,
            X.weights,
            Y.weights,
            num_segments_x.item(),
            num_segments_y.item()
        )
        return K

    def step(state: TrainState, batch: jraph.GraphsTuple) -> tuple[float, TrainState]:
        def loss_fn(params: dict):
            #Gaussian MMD     
            featurized_graph = state.apply_fn({'params': params}, batch)
            ins, outs = unbatch_nodes(featurized_graph)
            in_K = MMD_kernel(ins, ins)
            out_K = MMD_kernel(outs, outs)
            cross_K = MMD_kernel(ins, outs)
            return reVAMP(in_K, out_K, cross_K, vn_reg = configs.training.von_neumann_reg)

        value, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        return value, state
    
    def evaluate(state: TrainState, batch: jraph.GraphsTuple) -> float:
        featurized_graph = state.apply_fn({'params': state.params}, batch)
        ins, outs = unbatch_nodes(featurized_graph)
        in_K = MMD_kernel(ins, ins)
        out_K = MMD_kernel(outs, outs)
        cross_K = MMD_kernel(ins, outs)
        return VAMP_2(in_K, out_K, cross_K, strategy='pinv')
    logging.info("Starting training")
    for epoch in range(configs.training.epochs):
        key, subkey = jax.random.split(key)
        batch_iterator = graph_batcher(
            graph_list, 
            configs.training.batch_size, 
            lagtime = configs.data.lagtime, 
            shuffle = configs.training.shuffle, 
            key = subkey
        )
        logging.info(f"Created batch iterato. Starting epoch {epoch}.")
        for batch in batch_iterator:
            train_loss, state = step(state, batch)      
            if state.step%configs.training.log_every == 0:
                #TO DO: Add train-test splits
                train_VAMP = evaluate(state, batch)
                print(f"{state.step}: reVAMP {-train_loss:.3f} \t VAMP_2 {-train_VAMP:.3f}")
                wandb.log({
                    'train_loss': -train_loss, 
                    'train_VAMP': -train_VAMP, 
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