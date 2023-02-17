import haiku as hk

def net(x, configs):
    mlp = hk.nets.MLP(output_sizes=configs.network.layer_widths, name=configs.network.name)
    #net = hk.Sequential([mlp, jax.nn.softmax, jnp.sqrt])
    return mlp(x)