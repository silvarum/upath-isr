import os

import time
import torch
import yaml
import sys
from torch import nn
from torch import Tensor
from torch.utils.data import Dataset, DataLoader
import numpy as np
import lightning as L
from lightning.pytorch.utilities.types import STEP_OUTPUT
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from typing import Any
from pathlib import Path
from lightning.pytorch.callbacks import LearningRateMonitor
from planners.model import UPathModel

def maskedMSELoss(prediction, target, mask):
    N = torch.sum(mask)
    if N == 0:
        return torch.sum((prediction - target) ** 2) * 0.0
    loss = torch.sum((prediction - target) ** 2) / N
    return loss

# Training Module
class TransPathLit(L.LightningModule):
    def __init__(self, model: nn.Module, learning_rate: float=8e-3, weight_decay: float=0.0, flag_OneCycle = True) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.model = model
        self.loss = maskedMSELoss

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.flag_OneCycle = flag_OneCycle

    def training_step(
        self, batch: tuple[Tensor, Tensor, Tensor, Tensor], batch_idx: int
    ) -> STEP_OUTPUT:
        map_design, _, goal, gt_hmap = batch
        inputs = torch.cat([map_design, goal], dim=1)
        predictions = self.model(inputs)
        loss = self.loss((predictions + 1) / 2 * (1 - map_design - goal) + goal, gt_hmap, 1 - map_design - goal)
        self.log(f'train_loss', loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(
        self, batch: tuple[Tensor, Tensor, Tensor, Tensor], batch_idx: int
    ) -> STEP_OUTPUT | None:
        map_design, _, goal, gt_hmap = batch
        inputs = torch.cat([map_design, goal], dim=1)
        predictions = self.model(inputs)
        loss = self.loss((predictions + 1) / 2 * (1 - map_design - goal) + goal, gt_hmap, 1 - map_design - goal)
        self.log(f'val_loss', loss, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad], lr=self.learning_rate, weight_decay=self.weight_decay)
        if self.flag_OneCycle:
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=self.learning_rate, total_steps=self.trainer.estimated_stepping_batches
            )
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                factor=0.5,
                patience=2,
                min_lr=1e-10
                )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "step" if self.flag_OneCycle else "epoch",
            }
        }


class PathLogger(L.Callback):
    def __init__(self, val_batch, num_samples=10):
        super().__init__()
        map_design, start, goal, gt_hmap = val_batch[:num_samples]
        inputs = torch.cat([map_design, goal], dim=1)
        self.val_samples = inputs[:num_samples]
        self.hm = gt_hmap[:num_samples]

    def on_validation_epoch_end(self, trainer, lightning_module):
        import wandb

        val_samples = self.val_samples.to(device=lightning_module.device)
        prediction = (lightning_module.model(val_samples) + 1) / 2

        trainer.logger.experiment.log({
            'data': [wandb.Image(x) for x in torch.cat([self.val_samples, self.hm], dim=1)],
            'predictions': [wandb.Image(x) for x in torch.cat([val_samples, prediction], dim=1)]
        })


# Dataset
class GridData(Dataset):
    def __init__(self, path, mode='f', clip_value=0.95, img_size=64):
        self.img_size = img_size
        self.clip_v = clip_value
        self.mode = mode

        self.maps   = np.load(os.path.join(path,    'maps.npy'),    mmap_mode='c')
        self.goals  = np.load(os.path.join(path,    'goals.npy'),   mmap_mode='c')
        self.starts = np.load(os.path.join(path,    'starts.npy'),  mmap_mode='c')

        file_gt = 'cf.npy'
        self.gt_values = np.load(os.path.join(path, file_gt), mmap_mode='c')

    def __len__(self):
        return len(self.gt_values)

    def __getitem__(self, idx):
        return (torch.from_numpy(self.maps[idx].astype('float32')),
                torch.from_numpy(self.starts[idx].astype('float32')),
                torch.from_numpy(self.goals[idx].astype('float32')),
                torch.from_numpy(self.gt_values[idx].astype('float32')))


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


# Configuration
if __name__ == "__main__":
    config = load_config(sys.argv[1])
    model_name          = config["model_name"]
    dataset             = config["dataset"]
    batch_size          = config["batch_size"]
    max_epochs          = config["max_epochs"]
    learning_rate       = config["learning_rate"]
    weight_decay        = config["weight_decay"]
    limit_train_batches = config["limit_train_batches"]
    limit_val_batches   = config["limit_val_batches"]
    proj_name           = config["proj_name"]
    flag                = config["flag"]
    accelerator         = config["accelerator"]
    devices             = config["devices"]
    checkpoints_dir     = config.get("checkpoints_dir")
    weights_dir         = config["weights_dir"]
    checkpoint          = config["checkpoint"]
    continue_learning: bool   = config["continue_learning"]
    img_size: int         = config["img_size"]
    skip: bool              = config["skip"]
    downsample_steps: bool  = config["downsample_steps"]
    report_to           = config["report_to"]
    num_workers         = config.get("num_workers", 5)
    run_name            = f"model_name={model_name}, ds={dataset}, bs={batch_size}, ep={max_epochs}, lr={learning_rate}, OneCycle={flag}, skip={skip}, downsample_steps={downsample_steps}"

    # Load datasets
    dataset_dir = f'{dataset}'
    train_data = GridData(path=f"{dataset_dir}/train", img_size=img_size)
    val_data = GridData(path=f"{dataset_dir}/val", img_size=img_size)
    resolution = (train_data.img_size, train_data.img_size)

    # Create dataloaders
    L.seed_everything(42)
    train_dataloader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=accelerator == "cuda",
        generator=torch.Generator().manual_seed(42),
    )
    val_dataloader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=accelerator == "cuda"
    )

    # Initialize model and trainer
    date = time.strftime("%d%m%Y_%H%M%S")
    checkpoints = ModelCheckpoint(dirpath=checkpoints_dir,
                                  filename=f"{model_name}-epoch{{epoch:02d}}-val{{val_loss:.5f}}-{date}",
                                  every_n_epochs=1,
                                  auto_insert_metric_name=False,
                                  monitor="val_loss",
                                  mode="min",
                                  save_top_k=5,
                                  save_weights_only=False,
                                  verbose=True,
                                  )
    # Initialize model
    model = UPathModel(resolution=resolution, skip=skip, downsample_steps=downsample_steps)

    lit_module = TransPathLit(
        model=model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        flag_OneCycle=flag
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    callbacks = [checkpoints, lr_monitor]
    if report_to == "wandb":
        logger = WandbLogger(project=proj_name, name=run_name, log_model="all")
        callbacks.append(PathLogger(next(iter(val_dataloader))))
    else:
        logger = CSVLogger("runs", name=model_name)
    trainer = L.Trainer(
        logger=logger,
        accelerator=accelerator,
        devices=devices,
        max_epochs=max_epochs,
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        callbacks=callbacks,
    )

    if continue_learning:
        trainer.fit(lit_module, train_dataloader, val_dataloader, ckpt_path=checkpoint)
    else:
        trainer.fit(lit_module, train_dataloader, val_dataloader)

    # Save model weights
    weights_path = os.path.join(weights_dir, model_name)
    Path(weights_dir).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)
    print(f"Model saved as {os.path.join(weights_dir, model_name)}")
