from koopnet.typing import JsonObj
from koopnet.io import load_json
from models.torch_gnn.utils.io import TimeLaggedSampler
from models.torch_gnn.utils.nn import DeepGraphKernel, ContinuousTimeDeepGraphKernel
import pytorch_lightning as pl
import os
import logging
import schnetpack
import torch

def loop(configs: JsonObj, db_path: os.PathLike, ckpt_path: os.PathLike):
    #Data loading
    data_path = os.path.split(db_path)[0]
    cache_path = os.path.join(data_path, 'cache')
    nb_list_transform = schnetpack.transform.CachedNeighborList(cache_path, schnetpack.transform.MatScipyNeighborList(cutoff=configs.data.cutoff), keep_cache=True)
    in_transforms = [schnetpack.transform.CastTo32(), nb_list_transform]
    dataset = schnetpack.data.ASEAtomsData(str(db_path), transforms=in_transforms)
    logging.info(f"Loaded {len(dataset)} frames from {db_path}.")
    batch_sampler = TimeLaggedSampler(dataset, batch_size = configs.training.batch_size, lagtime = configs.data.lagtime, shuffle = configs.training.shuffle)
    dataloader = schnetpack.data.AtomsLoader(dataset, batch_sampler=batch_sampler, num_workers=20, persistent_workers=True)
    #Optimizer
    optimizer = torch.optim.Adam
    optim_kwargs = {'lr': configs.opt.learning_rate}
    #Model
    n_atoms = dataset[0][schnetpack.properties.n_atoms].item()
    model = ContinuousTimeDeepGraphKernel(configs, n_atoms, optimizer, optim_kargs=optim_kwargs, dt = configs.data.dt)
    logger = pl.loggers.WandbLogger(project=configs.wandb.project_name, config=configs.to_dict(), entity=configs.wandb.entity)
    ckpt_path = os.path.join(ckpt_path, str(logger.experiment.name))
    ckpt_callback = pl.callbacks.ModelCheckpoint(
        monitor='val/vamp2',
        dirpath = ckpt_path,
        mode = 'max', 
        save_top_k = 5, 
        save_last = True
    )

    trainer = pl.Trainer(
        accelerator='gpu', 
        devices=[1],
        logger=logger, 
        max_epochs=configs.training.epochs, 
        log_every_n_steps=configs.training.log_every,
        callbacks=[ckpt_callback],
        limit_val_batches = 10,
        val_check_interval = configs.training.log_every
        )
    trainer.fit(model, dataloader, val_dataloaders=dataloader) #Using the same data for tranining and validation is not kosher, but it's a hack for now.

def check_data_exists(configs: JsonObj, model_path: os.PathLike): 
    trajectory = configs.data.trajectory
    traj_name = os.path.split(trajectory)[-1].split('.')[0]
    data_path = os.path.join(model_path, 'data/'+traj_name+'.db')
    if not os.path.exists(data_path):  
        raise FileExistsError(f"Data file {data_path} does not exist. Please run `make data` first.")
    else:
        return data_path
    
if __name__ == "__main__":
    model_path, _ = os.path.split(os.path.dirname(__file__))  
    configs = load_json(os.path.join(model_path, 'configs.json'))
    numeric_level = getattr(logging, configs.misc.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError('Invalid log level: %s' % configs.misc.logging_level.upper())
    logging.basicConfig(level=numeric_level)
    db_path = check_data_exists(configs, model_path)
    ckpt_path = os.path.join(model_path, 'checkpoints/')
    loop(configs, db_path, ckpt_path)
