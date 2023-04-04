.ONESHELL:
train:
	@cd ~/koopnet
	@python -m models.torch_gnn.scripts.train

data:
	@cd ~/koopnet
	@python -m models.torch_gnn.scripts.DCD_to_asedb

cuda_ext:
	@cd ~/koopnet/models/torch_gnn/cuda
	@export CUDA_HOME=$(CONDA_PREFIX)
	@python setup.py install