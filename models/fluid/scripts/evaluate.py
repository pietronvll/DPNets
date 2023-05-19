import os
import wandb
from pathlib import Path
from typing import Union
import logging
import jax
import json
import jax.numpy as jnp
import argparse
import pickle
from jaxtyping import Float, Array
from kooplearn.jax.estimators import tikhonov_regression, predict, eig
from models.utils.io import load_json
from models.utils.typing import JSONNamespace
from models.fluid.utils.io import load_data, merge_channels
from models.fluid.utils.nn import CNN
from orbax.checkpoint import CheckpointManager, Checkpointer, PyTreeCheckpointHandler, CheckpointManagerOptions

precision = jax.lax.Precision.HIGHEST
model_dir = Path(__file__).parent.parent

def evaluate(eval_configs: JSONNamespace, run_name:str, channel: int = -1):
    ckpt_dir = model_dir / 'checkpoints' / run_name
    #Check if the checkpoint directory exists otherwise throw an error
    configs = get_wandb_run(run_name)
    if not ckpt_dir.exists():
        raise ValueError(f'Checkpoint directory {ckpt_dir} does not exist')
    #restore the checkpoint
    options = CheckpointManagerOptions(best_fn= lambda metrics : metrics['P'], best_mode='max')
    mngr = CheckpointManager(ckpt_dir, Checkpointer(PyTreeCheckpointHandler()), options=options)
    ckpt = mngr.restore(mngr.latest_step())
    net = CNN(configs['num_features'])
    if 'state' in ckpt.keys():
        params = ckpt['state']['params']['params_1'] #Loading only the parameters associated to the t = 0 steps
    else:
        params = ckpt['params']['params_1']
    results_dir = mk_results_dir(run_name)
    dump_json(configs, results_dir / 'train_configs.json')
    dump_json(eval_configs, results_dir / 'eval_configs.json')
    #Load the data
    full_data = load_data(model_dir)
    test_data, (mean, std) = merge_channels(full_data, split='test', subsample=configs['subsample'])
    train_data, _ = merge_channels(full_data, split='train', subsample=configs['subsample'])
    W, H = train_data.shape[1:3]
    train_Y = jnp.reshape(train_data[1:, ..., channel], (-1, W*H)) #Loading the last channel, corresponding to concentration
    test_Y = jnp.reshape(test_data[..., channel], (-1, W*H))
    #Evaluate the model
    train_features = net.apply({'params': params}, train_data)
    test_features = net.apply({'params': params}, test_data)
    train_covs = compute_covs(train_features)
    koopman = tikhonov_regression(train_covs[0], eval_configs.tikhonov_reg)
    koop_vals = eig(koopman, train_covs[1]).values
    mse = []
    true = []
    pred = []
    forecasting_steps = jnp.arange(1, eval_configs.max_forecast_steps + 1)
    for steps in forecasting_steps:
        test_features_X = test_features[:-steps]
        Y_pred = predict(test_features_X, koopman, train_features[1:], train_features[:-1], train_Y, num_steps=steps)
        Y_true = test_Y[steps:]
        true.append(Y_true)
        pred.append(Y_pred)
        #Compute the error
        mse.append(jnp.mean(jnp.square(Y_pred - Y_true)))
    mse = jnp.asarray(mse)
    results = {
        'mse': mse,
        'steps': forecasting_steps,
        'Y_true': true,
        'Y_pred': pred,
        'configs': configs,
        'evals': koop_vals
    }
    with open(results_dir / 'results.pkl', 'wb') as f:
        pickle.dump(results, f)
    return results

def get_wandb_run(run_name:str):
    api = wandb.Api()
    runs = [run for run in api.runs('csml/fluid-dynamics')]
    for run in runs:
        if run.name == run_name:
            return run.config
    else:
        raise ValueError(f'Run {run_name} not found')

def compute_covs(features: Float[Array, 'n d'], lagtime: int = 1) -> tuple:
    X = features[:-lagtime]
    Y = features[lagtime:]
    cov_normalization = jax.lax.rsqrt(float(X.shape[0]))
    X *= cov_normalization
    Y *= cov_normalization
    cov = jnp.matmul(X.T, X, precision=precision)
    cross_cov = jnp.matmul(X.T, Y, precision=precision)
    return cov, cross_cov

def dump_json(obj: Union[JSONNamespace, dict], path: os.PathLike):
    with open(path, 'w') as f:
        if type(obj) == JSONNamespace:
            obj = obj.to_dict()
        json.dump(obj, f, indent=4)
    logging.info(f'Dumped json to {path}')

def mk_results_dir(run_name:str) -> os.PathLike:
    #Check if the checkpoint directory exists
    results_dir = model_dir / 'results' / run_name
    if not results_dir.exists():
        results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_name", help="Wandb run name")
    args = parser.parse_args()
    eval_configs = load_json(model_dir / 'configs.json')
    evaluate(eval_configs, args.run_name) 
