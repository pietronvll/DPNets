from typing import NamedTuple
from jaxtyping import Float, Int, Array

class GraphSize(NamedTuple):
    n_node: int
    n_edge: int
    n_graph: int

class SegmentedArray(NamedTuple):
    features: Float[Array, "n_node d"]
    segments: Int[Array, "n_node"]
    weights: Float[Array, "n_node"]