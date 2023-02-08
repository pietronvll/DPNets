from jaxtyping import Array, Float
import jax.numpy as jnp
import jax


@jax.jit
def eval_chebyt(x: float, order: int) -> float:
    return jnp.cos(order*jnp.arccos(x))

def feature_map(x: Float[Array, "1"], max_order:int) -> Float[Array, "max_order"]:
    featurized_inputs = jnp.zeros((max_order,))
    for idx in range(max_order):
        featurized_inputs = featurized_inputs.at[idx].set(eval_chebyt(x[0]*2.0 - 1.0, idx)) #mapping [0, 1] -> [-1, 1]
    return featurized_inputs
