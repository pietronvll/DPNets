.ONESHELL:
remesh:
	@cd ~/koopnet
	@python -m models.fluid.scripts.remesh_data
train:
	@cd ~/koopnet
	@python -m models.fluid.scripts.train
sync:
	@cd ~/koopnet
	@python -m models.fluid.scripts.sync_wandb
eval:
	@cd ~/koopnet
	@python -m models.fluid.scripts.evaluate $(run)