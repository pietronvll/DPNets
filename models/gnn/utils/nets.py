from typing import Sequence
import flax.linen as nn
import jraph
import jax
import jax.numpy as jnp

class LinearNodeEmbedding(nn.Module):
    embedding_dim: int
    @nn.compact
    def __call__(self, graph: jraph.GraphsTuple) -> jraph.GraphsTuple:
        embedder = jraph.GraphMapFeatures(
            embed_node_fn = nn.Dense(self.embedding_dim),
        )
        return embedder(graph)

class MessagePassingBlock(nn.Module):
    node_latent_dim: int
    edge_latent_dim: int
    
    def setup(self):
        self.node_lin = nn.Dense(self.node_latent_dim, name='node_lin')
        self.edge_lin = nn.Dense(self.edge_latent_dim, name='edge_lin')

    def __call__(self, graph: jraph.GraphsTuple) -> jraph.GraphsTuple:
        
        def aggregate_edges(edges, idxs, num_nodes):
            edges = self.edge_lin(edges)
            edges = nn.activation.softmax(edges, axis=-1)
            return jax.ops.segment_sum(edges, idxs, num_nodes)
        
        def node_transform(node_features, out_edge_features, in_edge_features, globals):
            features = jnp.concatenate([node_features, out_edge_features, in_edge_features], axis=-1)
            features = self.node_lin(features)
            return nn.activation.relu(features)

        #Message passing block
        graph = jraph.GraphNetwork(
            update_edge_fn = None,
            update_node_fn = node_transform,
            aggregate_edges_for_nodes_fn=aggregate_edges
        )(graph)
        return graph

class GraphNet(nn.Module):
    embedding_dim: int
    latent_dims: Sequence[tuple[int, int]]

    @nn.compact
    def __call__(self, graph: jraph.GraphsTuple) -> jraph.GraphsTuple:
        #Embedder block
        graph = LinearNodeEmbedding(embedding_dim=self.embedding_dim)(graph)
        #Message passing blocks
        for num_block, i in enumerate(self.latent_dims):
            node_latent_dim, edge_latent_dim = i
            graph = MessagePassingBlock(node_latent_dim=node_latent_dim, edge_latent_dim=edge_latent_dim, name = f"MP_block{num_block + 1}")(graph)
        return graph

