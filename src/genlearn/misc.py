#Imports
import jax.numpy as jnp
import sympy.abc
from sympy import fps, ln

def ln_series_coefficients(order: int) -> jnp.array:
    return jnp.flip(jnp.asarray(fps(ln(1 + sympy.abc.z), x0=0).polynomial(n=order + 1).as_poly().all_coeffs(), dtype=float))