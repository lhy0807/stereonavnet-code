"""
Training script for StereoNavNet (SNN).

Supports three training stages (modular learning):
  1. --stereo_only    : Train perception module (SVN) only
  2. --planner_only   : Train policy module (Planner) only (with GT occupancy)
  3. Default (SNN)    : Joint end-to-end fine-tuning of both modules
"""

import os
from pathlib import Path

from network import Planner, LitPlanner
from network import LitSVN, SVN, LitSNN, SNN

from args import get_args
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
import yaml
from lightning.fabric import seed_everything

seed_everything(42)


def get_log_name(args):
    name = "SNN"
    if args.planner_only:
        name = "Planner"
    elif args.stereo_only:
        name = "SVN"
    if args.alpha != 0.1:
        name += f"_alpha{args.alpha}"
    return name


if __name__ == "__main__":
    args = get_args()

    config = None
    config_path = os.path.join(Path(os.path.abspath(__file__)).parent.parent.parent, "config/main.yaml")
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    if args.planner_only:
        # Stage 2: Train policy module with ground-truth occupancy
        model = LitPlanner(Planner, config, args, args.lr, args.batch_size, args.workers)
    elif args.stereo_only:
        # Stage 1: Train perception module (StereoVoxelNet)
        model = LitSVN(SVN, config, args, args.lr, args.batch_size, args.workers)
    else:
        # Stage 3: End-to-end fine-tuning of SNN
        svn_ckpt = os.path.join(Path(os.path.abspath(__file__)).parent, "logs/SVN/version_0/checkpoints/best.ckpt")
        planner_ckpt = os.path.join(Path(os.path.abspath(__file__)).parent, "logs/Planner/version_0/checkpoints/best.ckpt")
        model = LitSNN(SNN, config, args, args.lr, args.batch_size, args.workers, svn_ckpt, planner_ckpt)

    checkpoint_callback = ModelCheckpoint(monitor="val_loss", mode="min", save_last=True, filename="best")
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    logger = TensorBoardLogger("logs", name=get_log_name(args))

    trainer = pl.Trainer(
        logger=[logger],
        accelerator="gpu",
        devices=args.gpus,
        max_epochs=args.epochs,
        callbacks=[checkpoint_callback, lr_monitor],
        check_val_every_n_epoch=args.val_frequency,
        accumulate_grad_batches=8,
        gradient_clip_val=0.5,
    )

    if not args.test:
        trainer.fit(model=model, train_dataloaders=model.train_dataloader(),
                    val_dataloaders=model.val_dataloader())
    else:
        ckpt = os.path.join(Path(os.path.abspath(__file__)).parent, f"logs/{get_log_name(args)}/version_0/checkpoints/best.ckpt")
        trainer.test(model=model, ckpt_path=ckpt, dataloaders=model.test_dataloader())