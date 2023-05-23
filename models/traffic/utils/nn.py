import jax
import jax.numpy as jnp
import flax.linen as nn


class TransformerBlock(nn.Module):
    latent_dim: int
    num_heads: int
    @nn.compact
    def __call__(self, x):
        x = nn.LayerNorm()(x)
        x = nn.SelfAttention(num_heads=self.num_heads)(x)
        x = nn.Dropout(0.1)(x)
        x = nn.LayerNorm()(x)
        x = nn.Dense(self.latent_dim)(x)
        x = nn.Dropout(0.1)(x)
        return x

class PositionalEncoding(nn.Module):
    @nn.compact
    def __call__(self, x):
        pos = jnp.arange(x.shape[1])
        d_model = x.shape[-1]
        angle_rates = 1 / jnp.power(10000, (2 * (pos//2)) / jnp.float32(d_model))
        angle_rads = pos * angle_rates
        sines = jnp.sin(angle_rads[:, 0::2])
        cosines = jnp.cos(angle_rads[:, 1::2])
        pos_encoding = jnp.concatenate([sines, cosines], axis=-1)
        pos_encoding = pos_encoding[jnp.newaxis, ...]
        return x + pos_encoding

class Transformer(nn.Module):
    latent_dim: int
    num_heads: int
    num_transformer_blocks: int
    @nn.compact
    def __call__(self, x):
        x = PositionalEncoding()(x)
        for _ in range(self.num_transformer_blocks):
            x = TransformerBlock(self.latent_dim, self.num_heads)(x)
        return x
    