from koopnet.io import load_json
import os
import logging

import torch
import pytorch_lightning as pl
from models.traffic.utils.io import METR_LA
from models.traffic.utils.nn import KoopmanDiffConv

def loop(configs, db_path, ckpt_path):
    #Data loading
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    train_dataset = METR_LA(db_path, device, window=configs.net.window, split='train')
    val_dataset = METR_LA(db_path, device, window=configs.net.window, split='val')
    logging.info(f"The size of the training dataset is {train_dataset.node_features.element_size() * train_dataset.node_features.nelement()/1e6} MB")
    
    dataloader = torch.utils.data.DataLoader(train_dataset, batch_size = configs.training.batch_size, shuffle = False)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size = 48, shuffle = False)

    #Optimizer
    optimizer = torch.optim.Adam
    optim_kwargs = {'lr': configs.opt.learning_rate}
    #Model
    model = KoopmanDiffConv(configs, train_dataset.adj_mat, train_dataset.n_sensors, train_dataset.n_features, optimizer, optim_kargs=optim_kwargs)

    logger = pl.loggers.WandbLogger(project=configs.wandb.project_name, config=configs.to_dict(), entity=configs.wandb.entity)
    ckpt_path = os.path.join(ckpt_path, str(logger.experiment.name))
    # ckpt_callback = pl.callbacks.ModelCheckpoint(
    #     monitor='val/avg_vamp2',
    #     dirpath = ckpt_path,
    #     mode = 'max', 
    #     save_top_k = 5, 
    #     save_last = True
    # )

    trainer = pl.Trainer(
        accelerator='gpu', 
        devices=[0],
        logger=logger, 
        max_epochs=configs.training.epochs, 
        log_every_n_steps=configs.training.log_every,
        #callbacks=[ckpt_callback],
        val_check_interval = configs.training.log_every
        )
    trainer.fit(model, dataloader, val_dataloaders=val_dataloader)

def check_data_exists(model_path: os.PathLike): 
    data_path = os.path.join(model_path, 'data/metr_LA.npz')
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
    db_path = check_data_exists(model_path)
    ckpt_path = os.path.join(model_path, 'checkpoints/')
    loop(configs, db_path, ckpt_path)