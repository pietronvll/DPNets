import optax
from typing import Optional
from jaxtyping import Float, Array
from genlearn.typing import RealLinalgDecomposition
from einops import einsum

def koop_adj(cross_covariance: Float[Array, "d d"], fitted_estimator: RealLinalgDecomposition, rank: Optional[int] = None) -> Float[Array, "d d"]:
    if rank is not None:
        _, idxs = jax.lax.top_k(fitted_estimator.values, rank)
        U = (fitted_estimator.vectors)[:, idxs]
    else:
        U = fitted_estimator.vectors

    return einsum(
        cross_covariance,
        U,
        U.T,
        "dx dy, dx r, r d -> dy d"
    )

@jax.jit
def RKHS_L2norm(x: Float[Array, "dim"], target: Float[Array, "d"]) -> float:
  return jax.lax.square(jnp.linalg.norm((target - feature_map(x))))
grad_loss = jax.jit(jax.value_and_grad(RKHS_L2norm))

targets_rrr = einsum(koop_adj(cross_covariance, fit_rrr, rank=rank), phi_test, "dy dx, n dx -> n dy")
targets_trsvd = einsum(koop_adj(cross_covariance, fit_tikhonov, rank=rank), phi_test, "dy dx, n dx -> n dy")

def fit(params: optax.Params, target: Float[Array, "d"], optimizer: optax.GradientTransformation, steps: int) -> optax.Params:
  opt_state = optimizer.init(params)
  
  def step(params, opt_state):
    loss_value, grads = grad_loss(params, target)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss_value
  for i in range(steps):
    params, opt_state, loss_value = step(params, opt_state) 
  return params


if __name__ == '__main__':
    optimizer = optax.sgd(learning_rate=1e-3)
    steps = 500

    Y_rrr_preimage = jnp.zeros_like(Y_rrr_naive)
    Y_trsvd_preimage = jnp.zeros_like(Y_trsvd_naive)

    for idx in range(Y_rrr_preimage.shape[0]):
        Y_rrr_preimage = Y_rrr_preimage.at[idx].set(fit(Y_rrr_naive[idx], targets_rrr[idx], optimizer, steps))
        Y_trsvd_preimage = Y_trsvd_preimage.at[idx].set(fit(Y_trsvd_naive[idx], targets_trsvd[idx], optimizer, steps))