import functools
from typing import Optional
from multiprocessing.pool import Pool

from jaxtyping import Float, Array

import jax
import jax.numpy as jnp
import numpy as np
import jraph
import MDAnalysis as mda
from models.gnn.utils.typing import GraphSize
import logging

def radius_graph(coords, cutoff = 1.0, box = None):
    p, d = mda.lib.distances.self_capped_distance(coords, cutoff, box= box)
    #Make the graph undirected
    _senders_receivers = np.concatenate([p, p[:,[1,0]]], axis=0)
    _edges = np.concatenate([d, d], axis=0)
    return _senders_receivers, np.expand_dims(_edges, axis = 1)

def timelagged_radius_graph(
        in_idx: int, 
        lagtime: int = 1, 
        timeseries: Array = jnp.array([]), 
        node_features: Array = jnp.array([]), 
        cutoff: float = 1.0, 
        box: Optional[Array] = None
    ) -> jraph.GraphsTuple:
    in_sr, in_edges = radius_graph(timeseries[in_idx], cutoff, box)
    out_sr, out_edges = radius_graph(timeseries[in_idx + lagtime], cutoff, box)
    
    in_graph = jraph.GraphsTuple(
        n_node = np.asarray([node_features.shape[0]]),
        n_edge = np.asarray([in_edges.shape[0]]),
        nodes = node_features,
        edges = in_edges,
        senders = in_sr[:,0],
        receivers = in_sr[:,1],
        globals = in_idx
    )
    
    out_graph = jraph.GraphsTuple(
        n_node = np.asarray([node_features.shape[0]]),
        n_edge = np.asarray([out_edges.shape[0]]),
        nodes = node_features,
        edges = out_edges,
        senders = out_sr[:,0],
        receivers = out_sr[:,1],
        globals = in_idx + lagtime
    )
    return jraph.batch([in_graph, out_graph])

def trajectory_to_graphs_list(
        topology: str, 
        trajectory: str, 
        cutoff: float,
        batch_size: int, 
        lagtime: int = 1, 
        shuffle: bool = True, 
        chunksize: int = 2048, 
        key: Optional[Array] = None
    ):
    u = mda.Universe(topology, trajectory)
    timeseries = u.trajectory.timeseries(order='fac')
    
    if key is None:
        key_budget = jax.random.PRNGKey(0)
    else:
        key_budget, key = jax.random.split(key)

    #Using chunksize as a number of graphs to sample.
    max_size = estimate_pad_budget(timeseries, cutoff, u.trajectory.dimensions, batch_size, chunksize, key_budget)
    logging.info(f"Estimated padding budget for batch_size={batch_size}.\n\tn_edge={max_size.n_edge}\n\tn_node={max_size.n_node}")
    node_features = np.expand_dims(u.atoms.masses, axis=1)
    num_samples = len(u.trajectory.n_frames) - lagtime
    idxs = jnp.arange(num_samples)
    if shuffle:
        idxs = jax.random.permutation(key, idxs)
    with Pool() as pool:
        time_lagged_iter = pool.imap(
            functools.partial(timelagged_radius_graph, lagtime=lagtime, timeseries=timeseries, node_features=node_features, cutoff=cutoff, box=u.trajectory.dimensions),
            idxs,
            chunksize=chunksize
        )
        return jraph.dynamically_batch(time_lagged_iter, max_size.n_node, max_size.n_edge, max_size.n_graph)

def graph_size(graph: jraph.GraphsTuple):
  """Returns the number of nodes, edges and graphs in a GraphsTuple."""
  #Adapted from https://github.com/google/flax/blob/main/examples/ogbg_molpcba/input_pipeline.py
  return GraphSize(
      n_node=np.sum(graph.n_node),
      n_edge=np.sum(graph.n_edge),
      n_graph=np.shape(graph.n_node)[0])

def estimate_pad_budget(timeseries: Array, cutoff: float, box: Array, batch_size: int, n_graph_samples: int, key) -> GraphSize:
    #Inspired from https://github.com/google/flax/blob/main/examples/ogbg_molpcba/input_pipeline.py
    def next_multiple_of_64(val: float):
        """Returns the next multiple of 64 after val."""
        return 64 * (1 + int(val // 64))

    sample_idxs = jax.random.choice(key, timeseries.shape[0], shape=(n_graph_samples,))
    total_num_edges = 0
    with Pool() as pool:
        for res in pool.imap(functools.partial(radius_graph, cutoff = cutoff, box=box), timeseries[sample_idxs]):
            _, edges = res
            total_num_edges += edges.shape[0]
    avg_num_edges = total_num_edges / n_graph_samples
    avg_num_nodes = timeseries.shape[1]
    return GraphSize(
        n_node = next_multiple_of_64(avg_num_nodes * batch_size),
        n_edge = next_multiple_of_64(avg_num_edges * batch_size),
        n_graph = batch_size
    )

def unbatch_in_out(graphs_batch: jraph.GraphsTuple) -> tuple[jraph.GraphsTuple, jraph.GraphsTuple]:
    """Unbatch a GraphsTuple into a tuple of GraphsTuple."""
    pass