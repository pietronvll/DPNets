from models.utils.io import load_json
import os
import logging

import torch
import pytorch_lightning as pl
from models.traffic.utils.io import METR_LA, tensorsize
from models.traffic.utils.nn import KoopmanDiffConv, KoopmanLin

def loop(configs, db_path, ckpt_path):
    #Data loading
    device_idx = 1
    device = torch.device(f'cuda:{device_idx}' if torch.cuda.is_available() else 'cpu')

    train_dataset = METR_LA(db_path, device, window=configs.net.window, memory=configs.net.memory, split='train', sliding_window=configs.net.sliding_window)
    val_dataset = METR_LA(db_path, device, window=configs.net.window, memory=configs.net.memory, split='val', sliding_window=configs.net.sliding_window)
    logging.info(f"The size of the training dataset is {tensorsize(train_dataset.node_features):.1f} MB")
    
    dataloader = torch.utils.data.DataLoader(train_dataset, batch_size = configs.training.batch_size, shuffle = True)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size = 1024, shuffle = True)

    #Optimizer
    optimizer = torch.optim.AdamW
    optim_kwargs = {'lr': configs.opt.learning_rate}
    #Model
    #model = KoopmanDiffConv(configs, train_dataset.adj_mat, train_dataset.n_sensors, train_dataset.n_features, optimizer, optim_kargs=optim_kwargs)
    model = KoopmanLin(configs, train_dataset.n_sensors, train_dataset.n_features, optimizer, optim_kargs=optim_kwargs)
    logger = pl.loggers.WandbLogger(project=configs.wandb.project_name, config=configs.to_dict(), entity=configs.wandb.entity)
    profiler = pl.profilers.AdvancedProfiler(dirpath=os.path.join(ckpt_path, 'prof.txt'))
    ckpt_path = os.path.join(ckpt_path, str(logger.experiment.name))
    ckpt_callback = pl.callbacks.ModelCheckpoint(
        monitor='train/avg_cca',
        dirpath = ckpt_path,
        mode = 'max', 
        save_top_k = 5, 
        save_last = True
    )

    trainer = pl.Trainer(
        accelerator='gpu', 
        devices=[device_idx],
        logger=logger, 
        max_epochs=configs.training.epochs, 
        log_every_n_steps=configs.training.log_train_every,
        callbacks=[ckpt_callback],
        limit_val_batches = 1,
        val_check_interval = configs.training.log_val_every,
        profiler=profiler
        )
    trainer.fit(model, dataloader, val_dataloaders=val_dataloader)

if __name__ == "__main__":
    model_path, _ = os.path.split(os.path.dirname(__file__))  
    configs = load_json(os.path.join(model_path, 'configs.json'))
    numeric_level = getattr(logging, configs.misc.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError('Invalid log level: %s' % configs.misc.logging_level.upper())
    logging.basicConfig(level=numeric_level)
    db_path = os.path.join(model_path, 'data/')
    ckpt_path = os.path.join(model_path, 'checkpoints/')
    loop(configs, db_path, ckpt_path)