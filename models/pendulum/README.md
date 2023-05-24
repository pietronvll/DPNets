# DPNets and CAE implementations for the Pendulum Experiments

This folder is self contained and does not use code outside of it.

## Intstall
On this directory, first run `pip install -r requirements.txt`

Then run `pip install -e .`

## Reproduce the experiments For Pendulum
To reproduce the Pendulum experiments you can run the bash scripts in [dpnetstorch/pendulum](dpnetstorch/pendulum).
Note that to reproduce the results in the paper the experiments should be run on the GPU (default if available),
where `torch.linalg.eigh` is less accurate.

