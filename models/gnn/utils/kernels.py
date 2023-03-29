from typing import Optional
import jax.numpy as jnp
import jax
from jaxtyping import Float, Array
from einops import einsum
from functools import partial
import jraph

@jax.jit
def balanced_1D_wasserstein(
    centers_1: Float[Array, "n"],
    centers_2: Float[Array, "n"],  
    p:int = 2
) -> float:
    """
    Computes the balanced 1D Wasserstein distance between two distributions.
    This is the same as the Lp norm between the two distributions.
    """
    sorted_1 = jnp.sort(centers_1)
    sorted_2 = jnp.sort(centers_2)
    num_centers = sorted_1.shape[0]
    C = float(num_centers)**(-1.0/p)
    return C*jnp.linalg.norm(sorted_1 - sorted_2, ord=p)

@jax.jit
def general_1D_wasserstein(
    centers_1: Float[Array, "n"],
    centers_2: Float[Array, "m"],
    weights_1: Float[Array, "n"],
    weights_2: Float[Array, "m"],
    p:int = 2
) -> float:
    sort_perm_1 = jnp.argsort(centers_1)
    sort_perm_2 = jnp.argsort(centers_2)
    sorted_1 = centers_1[sort_perm_1]
    sorted_2 = centers_2[sort_perm_2]
    sorted_weights_1 = weights_1[sort_perm_1]
    sorted_weights_2 = weights_2[sort_perm_2]
    cumsum_1 = jnp.cumsum(sorted_weights_1)
    cumsum_2 = jnp.cumsum(sorted_weights_2)
    cum_weights = jnp.union1d(cumsum_1, cumsum_2)
    bin_idxs_1 = jnp.digitize(cum_weights, cumsum_1, right=True)
    bin_idxs_2 = jnp.digitize(cum_weights, cumsum_2, right=True)
    norms = jnp.diff(cum_weights, prepend=0.0)
    return jnp.sum(norms*jnp.abs(sorted_1[bin_idxs_1] - sorted_2[bin_idxs_2])**p)**(1.0/p)

@jax.jit
def gaussian_MMD(
    centers_1: Float[Array, "n d"],
    centers_2: Float[Array, "m d"],
    weights_1: Float[Array, "n"],
    weights_2: Float[Array, "m"],
    lengthscale: float = 1.0,
) -> float:
    """
    Computes the Gaussian MMD between two distributions.
    """
    
    gram_matrix = gaussian_gram_matrix(lengthscale, centers_1, centers_2)
    return einsum(weights_1, weights_2, gram_matrix, "n, m, nm ->")

def gaussian_kernel_fn(lengthscale: float, x: Float[Array, "1 d"], y: Float[Array, "1 d"]) -> float:
    return jnp.exp(-jnp.linalg.norm(x - y)**2/(2*lengthscale**2))

def weighted_gaussian_kernel_fn(lengthscale: float, x: Float[Array, "1 d"], y: Float[Array, "1 d"], w_x: float, w_y) -> float:
    return w_x*w_y*gaussian_kernel_fn(lengthscale, x, y)

@jax.jit
def gaussian_gram_matrix(lengthscale: float, x: Float[Array, "n d"], y: Float[Array, "m d"]) -> Float[Array, "n m"]:
    """
    Computes the Gaussian kernel between two sets of points.
    """
    k_y = jax.vmap(gaussian_kernel_fn, in_axes=(None, None, 0))
    k_xy = jax.vmap(k_y, in_axes=(None, 0, None))
    return k_xy(lengthscale, x, y)

@partial(jax.jit, static_argnums=(7,8))
def gaussian_gram_matrix_segmented(
        lengthscale: float, 
        x: Float[Array, "tn d"], 
        y: Float[Array, "qm d"],
        w_x: Float[Array, "tn"],
        w_y: Float[Array, "qm"], 
        segments_x: Float[Array, "tn"],
        segments_y: Float[Array, "qm"],
        num_segments_x: Optional[int] = None,
        num_segments_y: Optional[int] = None
    ) -> Float[Array, "t q"]:
    k_y = jax.vmap(weighted_gaussian_kernel_fn, in_axes=(None, None, 0, None, 0))
    def k_y_segmented (lengthscale, x, y, w_x, w_y): 
        return jax.ops.segment_sum(k_y(lengthscale, x, y, w_x, w_y), segments_y, num_segments=num_segments_x)
    k_xy = jax.vmap(k_y_segmented, in_axes=(None, 0, None, 0, None))
    result = jax.ops.segment_sum(k_xy(lengthscale, x, y, w_x, w_y), segments_x, num_segments=num_segments_y)
    return result

def linear_MMD(graphs: jraph.GraphsTuple) -> Float[Array, "n_graphs d"]:
    nodes_mask = jraph.get_node_padding_mask(graphs).astype(jnp.float32)
    weights = jnp.repeat(graphs.n_node**-1.0, graphs.n_node, axis=0)
    nodes = graphs.nodes*nodes_mask[:, None]*weights[:, None]
    n_graphs = graphs.n_node.shape[0]
    n_padding_graphs = jraph.get_number_of_padding_with_graphs_graphs(graphs)
    node_segments = jnp.repeat(jnp.arange(n_graphs), graphs.n_node, axis=0)
    summed_features = jax.ops.segment_sum(nodes, node_segments, num_segments=n_graphs)
    summed_features = summed_features[:-n_padding_graphs]
    return summed_features[::2], summed_features[1::2]