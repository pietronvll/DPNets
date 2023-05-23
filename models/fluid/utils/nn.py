from typing import Sequence, Any
import jax.numpy as jnp
import flax.linen as nn

class MLP(nn.Module):
    layer_widths: Sequence[int]
    @nn.compact
    def __call__(self, x):
        for i, width in enumerate(self.layer_widths):
            x = nn.Dense(width, name=f'lin_{i}')(x)
            if i != len(self.layer_widths) - 1:
                x = nn.celu(x)
        return x

class CNN(nn.Module):
  """A simple CNN model."""
  num_features: int
  dtype: Any = jnp.float32

  @nn.compact
  def __call__(self, x):
    x = nn.Conv(features=32, kernel_size=(3, 3), use_bias=False, dtype= self.dtype)(x)
    x = nn.relu(x)
    x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
    x = nn.Conv(features=64, kernel_size=(3, 3), use_bias=False, dtype= self.dtype)(x)
    x = nn.relu(x)
    x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
    x = nn.Conv(features=64, kernel_size=(3, 3), use_bias=False, dtype= self.dtype)(x)
    x = nn.relu(x)
    x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2))
    x = x.reshape((x.shape[0], -1))  # flatten
    x = nn.Dense(features=256, dtype=self.dtype)(x)
    x = nn.relu(x)
    x = nn.Dense(features=self.num_features, dtype = self.dtype)(x)
    return jnp.float32(x)