import os
from koopnet.typing import JSONNamespace
from models.utils.io import load_json
import logging
import torch
from typing import Optional
from torch.utils.data import DataLoader, random_split
from deeptime.data import sqrt_model
from deeptime.util.data import TrajectoryDataset
from models.sqrt.utils.nn import KoopNet
import pytorch_lightning as pl


def make_dataset(num_samples: int, seed: Optional[int] = None):
    reference_data, trajectory = sqrt_model(num_samples, seed=seed)
    trajectory = torch.from_numpy(trajectory).float()
    dataset = TrajectoryDataset(1, trajectory)
    return dataset, torch.from_numpy(reference_data)

def loop(configs: JSONNamespace, ckpt_path: os.PathLike):
    #Data
    dataset, ref_data = make_dataset(configs.data.num_samples, seed=configs.data.seed)
    n_train = int(configs.data.train_split*len(dataset))
    n_val = len(dataset) - n_train
    train_dataset, val_dataset = random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(train_dataset, batch_size=configs.training.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=n_val, shuffle=False)
    #Net
    optimizer = torch.optim.Adam
    optim_kwargs = {'lr': configs.training.learning_rate}
    #Model
    data_dim = dataset._data.shape[1]
    model = KoopNet(configs, data_dim, optimizer, optim_kargs=optim_kwargs, loss_fn=configs.training.loss_fn)
    logger = pl.loggers.WandbLogger(project=configs.wandb.project_name, config=configs.to_dict(), entity=configs.wandb.entity, tags=[configs.training.loss_fn])
    ckpt_path = os.path.join(ckpt_path, str(logger.experiment.name))
    
    ckpt_callback = pl.callbacks.ModelCheckpoint(
        monitor='val/vamp2',
        dirpath = ckpt_path,
        save_top_k = 0,
        every_n_epochs = 50, 
        save_last = True
    )

    trainer = pl.Trainer(
        accelerator='gpu', 
        devices=1,
        logger=logger, 
        max_epochs=configs.training.epochs, 
        log_every_n_steps=configs.training.log_every,
        callbacks=[ckpt_callback],
        val_check_interval = configs.training.log_every
        )
    
    trainer.fit(model, train_loader, val_dataloaders=val_loader)

if __name__ == "__main__":
    model_path, _ = os.path.split(os.path.dirname(__file__))  
    configs = load_json(os.path.join(model_path, 'configs.json'))
    numeric_level = getattr(logging, configs.misc.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError('Invalid log level: %s' % configs.misc.logging_level.upper())
    logging.basicConfig(level=numeric_level)
    ckpt_path = os.path.join(model_path, 'checkpoints/')
    loop(configs, ckpt_path)