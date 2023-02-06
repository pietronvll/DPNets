import os.path
import json
from types import SimpleNamespace
import haiku as hk

MAIN_DIR = os.path.dirname(__file__)
CONFIGS_FILE = os.path.join(MAIN_DIR, 'configs.json')

with open(CONFIGS_FILE, "r") as config_file:
    configs = json.load(config_file, object_hook=lambda x: SimpleNamespace(**x))

#Defining the feature map architecture
def _net(x):
    net = hk.nets.MLP(output_sizes=configs.network.layer_widths, name=configs.network.name)
    return net(x)
feature_map = hk.without_apply_rng(hk.transform(_net))