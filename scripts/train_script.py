"""Train πDIA-CLIP on a validated Parquet cache."""
import argparse
import logging
import os

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from Args import Args
from Dataset import ParquetDataset
from DIAModel import build_model
from Loss import LossFactory
from Operator import ModelTrainer
from Utils import set_seed
from Utils.config_snapshot import save_training_config


def make_loader(dataset, args):
    workers = int(args.get_config("Database", "num_workers", 0))
    options = {}
    if workers > 0:
        # Worker processes must observe each epoch's new rank/worker plan.
        options["prefetch_factor"] = args.get_config("Database", "prefetch_factor", 2)
    return DataLoader(
        dataset.batch_view(), batch_size=None, num_workers=workers,
        pin_memory=args.get_config("Database", "pin_memory", True), **options,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = Args(parser.parse_args().config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - process=%(process)d - %(levelname)s - %(message)s")
    try:
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            dist.init_process_group(backend="nccl", init_method="env://")
        rank = dist.get_rank() if dist.is_initialized() else 0
        set_seed(args.get_config("General", "seed", 2025) + rank)
        train = make_loader(ParquetDataset(args, "train"), args)
        val = make_loader(ParquetDataset(args, "val"), args)
        model = build_model(args)
        if args.get_config("General", "dtype") != "float":
            model.half()
        if args.get_config("Model", "model_init", False):
            model.parameter_init()
        if args.get_config("Model", "parameter_path"):
            model.load(args.get_config("Model", "parameter_path"))
        if rank == 0:
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logging.info("Parameters: %d total, %d trainable", total, trainable)

        trainer = ModelTrainer(model=model, criterion=LossFactory.create_loss(args), args=args)
        try:
            save_training_config(args, rank=rank)
            mode = args.get_config("Train", "mode", "train_eva")
            if mode == "train":
                trainer.train(train)
                trainer.validate(val)
            elif mode == "train_eva":
                trainer.train_and_validation(train, val)
            else:
                raise ValueError(f"Invalid training mode: {mode}")
        finally:
            trainer.close_tensorboard()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
