.ONESHELL:
train:
	@cd ~/DPNets
	@python -m models.torch_gnn.scripts.train

cache:
	@cd ~/DPNets
	@python -m models.torch_gnn.scripts.build_neighbour_cache

data:
	@cd ~/DPNets
	@python -m models.torch_gnn.scripts.DCD_to_asedb

cuda_ext:
	@cd ~/DPNets/models/torch_gnn/cuda
	@export CUDA_HOME=$(CONDA_PREFIX)
	@TORCH_CUDA_ARCH_LIST="7.5+PTX" python setup.py install