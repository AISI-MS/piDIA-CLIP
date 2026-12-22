import logging
import os

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from .ExperimentLogging import ExperimentLogger
from .UpdateScheduler import WarmupCosineScheduler
from tqdm import tqdm

from .FDR import FDRUtils
from Utils.bce_groups import GROUP_NAMES


def _loss_settings(settings):
    """Normalize only the inactive fields from earlier v3.3 checkpoints."""
    if not isinstance(settings, dict):
        raise ValueError("Missing loss settings in training checkpoint")
    normalized = dict(settings)
    if normalized.get("function") == "PairwiseInfoNCEBCELoss":
        normalized.pop("function")
    for key in ("ms2_weight", "rank_weight", "triplet_ratio"):
        if normalized.get(key) == 0:
            normalized.pop(key)
    return normalized


class ModelTrainer:
    def __init__(self, model, criterion, args):
        self.args = args
        self.distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        self.is_main_process = self.rank == 0

        if torch.cuda.is_available() and args.get_config('General', 'device', default='cuda') == 'cuda':
            self.device = torch.device('cuda', self.local_rank if self.distributed else 0)
        else:
            self.device = torch.device('cpu')

        # AMP keeps parameters/optimizer state in FP32; only model compute uses BF16.
        self.precision = str(args.get_config('Train', 'precision', default='fp32')).lower()
        if self.precision not in ('fp32', 'bf16'):
            raise ValueError("Train.precision must be fp32 or bf16")
        self.use_bf16 = self.precision == 'bf16'
        if self.use_bf16:
            if args.get_config('General', 'dtype') != 'float':
                raise ValueError("BF16 AMP requires General.dtype: float for FP32 master weights")
            if self.device.type != 'cuda':
                raise ValueError("BF16 training requires a CUDA device")
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("The selected CUDA device does not support BF16")
        if self.is_main_process:
            logging.info("Training precision: %s%s", self.precision,
                         " AMP (FP32 parameters and loss, no GradScaler)" if self.use_bf16 else "")

        self.model = model.to(self.device)
        if self.distributed:
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[self.local_rank] if self.device.type == 'cuda' else None,
                output_device=self.local_rank if self.device.type == 'cuda' else None,
                find_unused_parameters=args.get_config('Train', 'find_unused_parameters', default=False),
            )
        self.criterion = criterion.to(self.device) if isinstance(criterion, nn.Module) else criterion

        self.global_step = 0
        self.num_epochs = args.get_config('Train', 'epoch')
        self.lr = args.get_config('Train', 'lr')
        self.weight_decay = args.get_config('Train', 'weight_decay')
        self.begin_epoch = args.get_config('Train', 'begin_epoch', default=0)
        self.scheduler_type = args.get_config('Train', 'scheduler', default='cosine')
        self.min_lr = args.get_config('Train', 'min_lr', default=1e-6)
        self.warmup_steps = int(args.get_config('Train', 'warmup_steps', default=0))
        self.max_grad_norm = float(args.get_config('Train', 'max_grad_norm', default=1.0))
        if self.warmup_steps < 0 or self.max_grad_norm < 0:
            raise ValueError("warmup_steps and max_grad_norm must be nonnegative")
        if self.warmup_steps > 0 and self.scheduler_type != 'cosine':
            raise ValueError("Positive warmup_steps currently requires scheduler: cosine")
        self._pending_scheduler_state = None
        self._scheduler_configured = False
        self.total_training_steps = None
        self.is_save_model = args.get_config('Train', 'is_save_model') and self.is_main_process
        self.save_model_path = args.get_config('Train', 'save_model_path')
        self.is_save_result = args.get_config('Train', 'is_save_result') and self.is_main_process
        self.save_result_path = args.get_config('Train', 'save_result_path')

        if self.is_main_process:
            if self.is_save_model:
                os.makedirs(self.save_model_path, exist_ok=True)
            if self.is_save_result:
                os.makedirs(self.save_result_path, exist_ok=True)
            self.tensorboard_writer = ExperimentLogger(args)
            self.vis = None
            if "tensorboard" in args.get_config("Logging", "backends", []):
                from .Visualizer import Visualizer
                self.vis = Visualizer()
        else:
            self.tensorboard_writer = None
            self.vis = None

        optimizer_name = args.get_config('Train', 'optimizer')
        if optimizer_name == 'adam':
            self.optimizer = Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        elif optimizer_name == 'sgd':
            self.optimizer = SGD(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        elif optimizer_name == 'adamw':
            no_decay = ('bias', 'LayerNorm.weight', 'layer_norm.weight', 'norm_layer.weight', 'logit_scale')
            named_parameters = list(self.model.named_parameters())
            groups = [
                {'params': [p for n, p in named_parameters if p.requires_grad and not any(x in n for x in no_decay)],
                 'weight_decay': self.weight_decay},
                {'params': [p for n, p in named_parameters if p.requires_grad and any(x in n for x in no_decay)],
                 'weight_decay': 0.0},
            ]
            self.optimizer = AdamW(groups, lr=self.lr)
        else:
            raise ValueError(f'Invalid optimizer: {optimizer_name}')

        self.scheduler = (
            CosineAnnealingLR(self.optimizer, T_max=self.num_epochs, eta_min=self.min_lr)
            if self.scheduler_type == 'cosine' and self.warmup_steps == 0 else None
        )

        resume_path = args.get_config("Train", "resume_path")
        if resume_path:
            checkpoint = torch.load(resume_path, map_location=self.device, weights_only=False)
            raw_model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model
            if checkpoint.get("architecture") != raw_model.ARCHITECTURE:
                raise ValueError("Cannot resume a different model architecture")
            saved_loss = checkpoint.get("config", {}).get("Loss")
            if _loss_settings(saved_loss) != _loss_settings(args.config.get("Loss")):
                raise ValueError("Loss config differs from the resumed training checkpoint")
            raw_model.load_state_dict(checkpoint["model"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self._pending_scheduler_state = checkpoint.get("scheduler")
            if self.warmup_steps == 0 and self._pending_scheduler_state is not None:
                if self._pending_scheduler_state.get("kind") == WarmupCosineScheduler.KIND:
                    raise ValueError("Cannot disable warmup when resuming a warmup checkpoint")
                if self.scheduler is not None:
                    self.scheduler.load_state_dict(self._pending_scheduler_state)
            self.begin_epoch = checkpoint["epoch"] + 1
            self.global_step = checkpoint["global_step"]
            logging.info("Resumed epoch=%d global_step=%d", self.begin_epoch, self.global_step)

    def _configure_update_scheduler(self, loader):
        self.total_training_steps = self.num_epochs * len(loader)
        if self._scheduler_configured:
            return
        if self.warmup_steps > 0:
            if self.begin_epoch and self.global_step == 0:
                raise ValueError("Warmup with begin_epoch > 0 requires a training checkpoint")
            self.scheduler = WarmupCosineScheduler(
                self.optimizer, total_steps=self.num_epochs * len(loader),
                warmup_steps=self.warmup_steps, min_lr=self.min_lr,
                completed_steps=self.global_step,
            )
            if self._pending_scheduler_state is not None:
                if self._pending_scheduler_state.get("kind") == WarmupCosineScheduler.KIND:
                    self.scheduler.load_state_dict(self._pending_scheduler_state)
                else:
                    logging.warning("Migrating legacy epoch cosine checkpoint to update-based warmup/cosine at global_step=%d", self.global_step)
            logging.info("Update scheduler: total_steps=%d warmup_steps=%d completed_steps=%d next_lr=%.8g",
                         self.scheduler.total_steps, self.warmup_steps, self.global_step,
                         self.optimizer.param_groups[0]["lr"])
        self._scheduler_configured = True

    def _move_to_device(self, data):
        return {
            key: value.to(self.device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in data.items()
        }

    def _global_average(self, total, count):
        values = torch.tensor([total, count], dtype=torch.float64, device=self.device)
        if self.distributed:
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
        return (values[0] / values[1].clamp_min(1)).item()

    def _forward_and_loss(self, data):
        group = data.get('bce_group')
        if self.total_training_steps is not None:
            self.criterion.set_progress(self.global_step, self.total_training_steps)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=self.use_bf16):
            output = self.model(data)
        if self.use_bf16:
            # Distance/contrastive reductions and BCE run in FP32, preserving gradients.
            output = {key: value.float() if torch.is_tensor(value) and value.is_floating_point()
                      else value for key, value in output.items()}
        peptide_valid = (data["peptide_ids"] != self.args.get_config("Database", "padding_token", 28)).any(-1)
        spectrum_valid = (data["precursor_mz"] > 0).any(-1) | (data["fragment_mz"] > 0).any(-1)
        valid = peptide_valid & spectrum_valid
        # Keep all negatives, including entrapment records without a q value.
        eligible = (data["label"] == 0) | data["contrastive_eligible"]
        output = dict(output, psm_eligible=eligible, contrastive_id=data["contrastive_id"],
                      contrastive_valid=valid & output.get("contrastive_valid", valid))
        return output, self.criterion(output, data["label"], bce_group=group)

    def _set_sampler_epoch(self, loader, epoch):
        loader.dataset.set_epoch(epoch)

    def _update_scheduler(self, epoch):
        if isinstance(self.scheduler, WarmupCosineScheduler):
            return
        if self.scheduler is not None:
            self.scheduler.step()
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_scalar(
                'Learning_rate', self.optimizer.param_groups[0]['lr'], self.global_step
            )

    def train(self, train_loader):
        for epoch in range(self.begin_epoch, self.num_epochs):
            self._set_sampler_epoch(train_loader, epoch)
            self.train_one_epoch(train_loader, epoch)
            self._update_scheduler(epoch)
            self.save_model(epoch)

    def train_and_validation(self, train_loader, val_loader):
        for epoch in range(self.begin_epoch, self.num_epochs):
            self._set_sampler_epoch(train_loader, epoch)
            self._set_sampler_epoch(val_loader, epoch)
            self.train_one_epoch(train_loader, epoch)
            self.validate(val_loader, epoch)
            self._update_scheduler(epoch)
            self.save_model(epoch)

    def train_one_epoch(self, train_loader, epoch):
        self._configure_update_scheduler(train_loader)
        self.model.train()
        loss_sum = 0.0
        step_count = 0
        pbar = tqdm(
            train_loader,
            desc=f'Epoch: {epoch + 1}/{self.num_epochs}',
            disable=not self.is_main_process,
        )
        for n_step, data in enumerate(pbar):
            data = self._move_to_device(data)
            self.optimizer.zero_grad(set_to_none=True)
            _, (loss, loss_dict, loss_describe) = self._forward_and_loss(data)
            loss.backward()
            # DDP has already averaged gradients when backward returns.
            # clip_grad_norm_ returns the total norm BEFORE scaling the gradients.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.max_grad_norm if self.max_grad_norm > 0 else float("inf"),
                error_if_nonfinite=True,
            )
            update_lr = self.optimizer.param_groups[0]["lr"]
            self.optimizer.step()
            self.global_step += 1
            if isinstance(self.scheduler, WarmupCosineScheduler):
                self.scheduler.step()
            loss_sum += loss.detach().item()
            step_count += 1

            if self.tensorboard_writer is not None:
                global_step = self.global_step
                self.tensorboard_writer.add_scalar('Learning_rate', update_lr, global_step)
                self.tensorboard_writer.add_scalar('Gradient/pre_clip_norm', grad_norm, global_step)
                self.tensorboard_writer.add_scalar('Loss/train_total_loss', loss.detach().item(), global_step)
                self.tensorboard_writer.add_scalar('Epoch', epoch + 1, global_step)
                for key, value in loss_dict.items():
                    self.tensorboard_writer.add_scalar(f'Loss/train_{key}', value, global_step)
                if n_step % max(len(train_loader) // 100, 1) == 0:
                    pbar.set_postfix(n_step=n_step, describe=loss_describe)

        expected = len(train_loader)
        if step_count != expected:
            raise RuntimeError(f"Train rank={self.rank} observed batches={step_count}, planned={expected}")
        logging.info("train rank=%d observed_batches=%d planned_batches=%d", self.rank, step_count, expected)
        avg_loss = self._global_average(loss_sum, step_count)
        if self.is_main_process:
            logging.info('Epoch [%d], global average loss: %.4f', epoch + 1, avg_loss)
            self.tensorboard_writer.add_scalar('Loss/train_epoch_loss', avg_loss, self.global_step)

    def save_model(self, epoch):
        if not self.is_save_model:
            return
        raw_model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model
        path = os.path.join(self.save_model_path, f'epoch_{epoch}_model.pt')
        torch.save(raw_model.state_dict(), path)
        training_path = os.path.join(self.save_model_path, f"epoch_{epoch}_training.pt")
        torch.save({"model": raw_model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict() if self.scheduler else None,
                    "epoch": epoch, "global_step": self.global_step, "config": self.args.config,
                    "architecture": raw_model.ARCHITECTURE},
                   training_path)

    def validate(self, val_loader, epoch=0):
        if val_loader is None:
            raise ValueError('No validation data')
        self.model.eval()
        loss_sum = 0.0
        step_count = 0
        labels, scores = [], []
        group_sums = {name: 0.0 for name in GROUP_NAMES}
        group_counts = {name: 0 for name in GROUP_NAMES}
        pbar = tqdm(
            val_loader,
            desc=f'Validation: {epoch + 1}/{self.num_epochs}',
            disable=not self.is_main_process,
        )
        with torch.no_grad():
            for data in pbar:
                data = self._move_to_device(data)
                output, (loss, metrics, _) = self._forward_and_loss(data)
                if self.is_main_process:
                    for name in GROUP_NAMES:
                        count = metrics.get(f'bce_{name}_count', 0)
                        if count:
                            group_sums[name] += metrics[f'bce_{name}'] * count
                            group_counts[name] += count
                loss_sum += loss.item()
                step_count += 1
                labels.extend(data['label'].detach().cpu().tolist())
                if 'score' in output:
                    scores.extend(output['score'].detach().cpu().reshape(-1).tolist())

        expected = len(val_loader)
        if step_count != expected:
            raise RuntimeError(f"Validation rank={self.rank} observed batches={step_count}, planned={expected}")
        logging.info("val rank=%d observed_batches=%d planned_batches=%d", self.rank, step_count, expected)
        avg_loss = self._global_average(loss_sum, step_count)
        if self.distributed:
            gathered_labels = [None] * self.world_size
            gathered_scores = [None] * self.world_size
            dist.all_gather_object(gathered_labels, labels)
            dist.all_gather_object(gathered_scores, scores)
            labels = [item for part in gathered_labels for item in part]
            scores = [item for part in gathered_scores for item in part]

        if self.is_main_process:
            self.tensorboard_writer.add_scalar('Loss/validation_epoch_loss', avg_loss, self.global_step)
            if self.args.get_config('Loss', 'bce_group_weights') is not None:
                for name, count in group_counts.items():
                    self.tensorboard_writer.add_scalar(f'Loss/validation_bce_{name}_count', count, self.global_step)
                    if count:
                        self.tensorboard_writer.add_scalar(f'Loss/validation_bce_{name}', group_sums[name] / count, self.global_step)
            if scores and len(labels) == len(scores) and any(label == 1 for label in labels):
                recall_count, threshold = FDRUtils().calculate_fdr(scores, labels, 0.01)
                positive_count = sum(label == 1 for label in labels)
                self.tensorboard_writer.add_scalar('Metric/FDR_count', recall_count, self.global_step)
                self.tensorboard_writer.add_scalar('Metric/FDR_ratio', recall_count / positive_count, self.global_step)
                if self.vis is not None:
                    figure = self.vis.plotScoreDistribution(scores, labels, threshold)
                    self.tensorboard_writer.add_figure('Metric/Score_distribution', figure, self.global_step)
            logging.info('Validation global average loss: %.4f', avg_loss)

    def close_tensorboard(self):
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.close()
