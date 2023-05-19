.ONESHELL:
remesh:
	@cd ~/DPNets
	@python -m models.fluid.scripts.remesh_data
train:
	@cd ~/DPNets
	@python -m models.fluid.scripts.train
sync:
	@cd ~/DPNets
	@python -m models.fluid.scripts.sync
eval:
	@cd ~/DPNets
	@python -m models.fluid.scripts.evaluate $(run)
hp:
	@cd ~/DPNets
	@python -m models.fluid.scripts.hp