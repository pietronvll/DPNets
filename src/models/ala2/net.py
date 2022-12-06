import haiku as hk
import json

with open('config.json') as f:
    CONFIG = json.load(f)
#Defining the feature map architecture
def _net(x):
    net = hk.nets.MLP(output_sizes=CONFIG['network']['layer_widths'], name=CONFIG['network']['name'])
    return net(x)
feature_map = hk.without_apply_rng(hk.transform(_net))