import functools
from typing import Optional, Iterable
from multiprocessing.pool import Pool

from jaxtyping import Float, Array

import jax
import jax.numpy as jnp
from jax._src.prng import PRNGKeyArray
import numpy as np
import jraph
import MDAnalysis as mda
from models.jax_gnn.utils.typing import GraphSize, SegmentedArray
import logging
from tqdm import tqdm

def radius_graph_to_graphs_tuple(nodes: Array, edges: Array, senders: Array, receivers: Array, globals: Optional[Array] = None) -> jraph.GraphsTuple:
    return jraph.GraphsTuple(
        n_node = np.asarray([nodes.shape[0]]),
        n_edge = np.asarray([edges.shape[0]]),
        nodes = nodes,
        edges = edges,
        senders = senders,
        receivers = receivers,
        globals = globals
    )

def radius_graph(coords, cutoff = 1.0, box = None):
    p, d = mda.lib.distances.self_capped_distance(coords, cutoff, box= box)
    #Make the graph undirected
    _senders_receivers = np.concatenate([p, p[:,[1,0]]], axis=0)
    _edges = np.concatenate([d, d], axis=0)
    return _senders_receivers, np.expand_dims(_edges, axis = 1)

def trajectory_to_graphs_list(
        topology: str, 
        trajectory: str, 
        cutoff: float,
        start: Optional[int] = None,
        stop: Optional[int] = None,
        chunksize: int = 2048, 
    ):
    u = mda.Universe(topology, trajectory)
    timeseries = u.trajectory.timeseries(start = start, stop = stop, order='fac')
    node_features = np.expand_dims(u.atoms.masses, axis=1)
    graph_list = []
    with Pool() as pool:
        coords_to_graph_iter = pool.imap(
            functools.partial(radius_graph, cutoff=cutoff, box=u.trajectory.dimensions),
            timeseries,
            chunksize=chunksize
        )
        for idx, res in tqdm(enumerate(coords_to_graph_iter), total=timeseries.shape[0], desc=f"Processing trajectory: creating graphs with cutoff radius {cutoff} {u.trajectory.units['length']}"):
            senders_receivers, edges = res
            graph = radius_graph_to_graphs_tuple(node_features, edges, senders_receivers[:,0], senders_receivers[:,1], globals=np.array([idx]))
            graph_list.append(graph)
    del timeseries                 
    return graph_list

def graph_batcher(
        graph_list: list[jraph.GraphsTuple],
        batch_size: int,
        lagtime: int = 1,
        shuffle: bool = False,
        key: Optional[Array] = None
) -> Iterable:
    if key is None:
        key_budget = jax.random.PRNGKey(0)
    else:
        key_budget, key = jax.random.split(key)
    max_size = estimate_pad_budget(graph_list, batch_size, key_budget)
    logging.info(f"Estimated padding budget for batch_size={batch_size}.\n\tn_edge={max_size.n_edge}\n\tn_node={max_size.n_node}")
    effective_sample = len(graph_list) - lagtime
    idxs = np.arange(effective_sample)
    if shuffle:
        if key is None:
            logging.warning("Shuffling is enabled but no key is provided. Shuffling will be disabled.")
            pass
        else:
            idxs = jax.random.permutation(key, idxs)
    batch_iterator = (jraph.batch_np([graph_list[i], graph_list[i+lagtime]]) for i in idxs) #This is a 'list-comprehension' kind of syntax to create a generator.
    return jraph.dynamically_batch(batch_iterator, max_size.n_node, max_size.n_edge, batch_size)
    
def graph_size(graph: jraph.GraphsTuple):
  """Returns the number of nodes, edges and graphs in a GraphsTuple."""
  #Adapted from https://github.com/google/flax/blob/main/examples/ogbg_molpcba/input_pipeline.py
  return GraphSize(
      n_node=np.sum(graph.n_node),
      n_edge=np.sum(graph.n_edge),
      n_graph=np.shape(graph.n_node)[0])

def estimate_pad_budget(graph_list: list[jraph.GraphsTuple], batch_size: int, key: PRNGKeyArray) -> GraphSize:
    #Inspired from https://github.com/google/flax/blob/main/examples/ogbg_molpcba/input_pipeline.py
    def next_multiple_of_64(val: float):
        """Returns the next multiple of 64 after val."""
        return 64 * (1 + int(val // 64))

    n_graphs = len(graph_list)
    n_graph_samples = int(n_graphs*0.1)
    sample_idxs = jax.random.choice(key, n_graphs, shape=(n_graph_samples,))
    total_num_edges = 0
    total_num_nodes = 0

    for idx in sample_idxs:
        _s = graph_size(graph_list[idx])
        assert _s.n_graph == 1, "GraphsTuple must contain only one graph."
        total_num_edges += _s.n_edge
        total_num_nodes += _s.n_node
    avg_num_edges = total_num_edges / n_graph_samples
    avg_num_nodes = total_num_nodes / n_graph_samples
    return GraphSize(
        n_node = next_multiple_of_64(avg_num_nodes * batch_size),
        n_edge = next_multiple_of_64(avg_num_edges * batch_size),
        n_graph = batch_size
    )

def unbatch_in_out(graphs_batch: jraph.GraphsTuple) -> tuple[jraph.GraphsTuple, jraph.GraphsTuple]:
    """Unbatch a GraphsTuple into a tuple of GraphsTuple."""
    unpadded_graphs = jraph.unpad_with_graphs(graphs_batch)
    graph_list = jraph.unbatch_np(unpadded_graphs)
    in_graphs = jraph.batch_np([g for (i, g) in enumerate(graph_list) if i % 2 == 0])
    out_graphs = jraph.batch_np([g for (i, g) in enumerate(graph_list) if i % 2 == 1])
    return in_graphs, out_graphs

def unbatch_nodes(graphs_batch: jraph.GraphsTuple, weights: Optional[Float[Array, "n_node"]] = None) -> tuple[SegmentedArray, SegmentedArray]:
    """Unbatch a GraphsTuple into a tuple of Segmented Arrays corresponding to even and odd-indexed graphs (input-output pairs)."""
    gr = jraph.unpad_with_graphs(graphs_batch)
    n_graphs = graph_size(gr).n_graph
    node_segments = jnp.repeat(jnp.arange(n_graphs), gr.n_node, axis=0)
    if weights is None:
        weights = jnp.repeat(gr.n_node**-1.0, gr.n_node, axis=0)
    even_mask = (node_segments % 2 == 0)
    odd_mask = (node_segments % 2 == 1)
    even_idxs = SegmentedArray(gr.nodes[even_mask], node_segments[even_mask]//2, weights[even_mask])
    odd_idxs = SegmentedArray(gr.nodes[odd_mask], (node_segments[odd_mask] - 1)//2, weights[odd_mask])
    return even_idxs, odd_idxs