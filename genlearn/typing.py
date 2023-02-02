from typing import NamedTuple
from jaxtyping import Float, Complex, Array

class LinalgDecomposition(NamedTuple):
    values: Complex[Array, "values"]
    vectors: Complex[Array, "values vectors"]

class RealLinalgDecomposition(NamedTuple):
    values: Float[Array, "values"]
    vectors: Float[Array, "values vectors"]
