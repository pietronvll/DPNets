from typing import Sequence
import flax.linen as nn
import jraph


class LinearNodeEmbedding(nn.module):
    embedding_dim: int
    @nn.compact
    def __call__(self, graph: jraph.GraphsTuple) -> jraph.GraphsTuple:
        embedder = jraph.GraphMapFeatures(
            embed_node_fn = nn.Dense(self.embedding_dim),
        )
        return embedder(graph)

class MessagePassingBlock(nn.module):
    @nn.compact:
    def __call__(self, graph: jraph.GraphsTuple) -> jraph.GraphsTuple:
        #Message passing block
        graph = jraph.GraphNetwork(
            node_model_fn = nn.Dense(self.embedding_dim),
        )(graph)
        return graph

def message_passing(node_features, edge_features,)

class GraphNet(nn.Module):
    embedding_dim: int

    @nn.compact
    def __call__(self, graph: jraph.GraphsTuple) -> jraph.GraphsTuple:
        #Embedder block
        graph = LinearNodeEmbedding(embedding_dim=self.embedding_dim)(graph)

