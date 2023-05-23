.ONESHELL:
train:
	@cd ~/DPNets
	@python -m models.chignolin.scripts.train

cache:
	@cd ~/DPNets
	@python -m models.chignolin.scripts.build_neighbour_cache

data:
	@cd ~/DPNets
	@python -m models.chignolin.scripts.DCD_to_asedb

cuda_ext:
	@cd ~/DPNets/models/chignolin/cuda
	@export CUDA_HOME=$(CONDA_PREFIX)
	@TORCH_CUDA_ARCH_LIST="7.5+PTX" python setup.py install