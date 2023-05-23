import jax.numpy as jnp
import flax.linen as nn

class PositionalEmbedding(nn.Module):
    sequence_length: int
    min_scale: float = 1.0
    max_scale: float = 10000.0
    @nn.compact
    def __call__(self, x):
        num_features = x.shape[-1]
        pe = jnp.zeros((self.sequence_length, num_features))
        positions = jnp.arange(0, self.sequence_length)[:, None]
        scale_factor = -jnp.log(self.max_scale / self.min_scale) / (num_features // 2 - 1)
        div_term = self.min_scale * jnp.exp(jnp.arange(0, num_features // 2) * scale_factor)
        pe = pe.at[:, :num_features // 2].set(jnp.sin(positions * div_term))
        pe = pe.at[:, num_features // 2: 2 * (num_features // 2)].set(jnp.cos(positions * div_term))
        return pe[None, :, :] + x

class Block(nn.module):
    num_heads: int
    qkv_dim: int
    dropout_rate: float
    @nn.compact
    def __call__(self, inputs, train: bool = True):
        out_features = inputs.shape[-1]
        x = nn.LayerNorm()(inputs)
        x = nn.SelfAttention(self.num_heads, self.qkv_dim, deterministic=True)(x)
        x = x + inputs
        x = nn.LayerNorm()(x)
        x = nn.Dense(4*out_features)(x)
        x = nn.gelu(x)
        x = nn.Dense(out_features)(x)
        x = nn.Dropout(self.dropout_rate, deterministic=not train)(x)
        return x + inputs

class Transformer(nn.Module):
    num_heads: int
    qkv_dim: int
    dropuot_rate: float
    num_blocks: int
    output_dim: int
    @nn.compact
    def __call__(self, x, train: bool = True):
        x = PositionalEmbedding(sequence_length=x.shape[1])(x)
        for _ in range(self.num_transformer_blocks):
            x = Block(self.num_heads, self.qkv_dim, self.train, self.dropout_rate)(x, train=train)
        x = nn.Dense(self.output_dim)(x)
        return jnp.sum(x, axis=-2)