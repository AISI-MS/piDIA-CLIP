"""Rank-zero experiment logging; optional imports only when selected."""
from pathlib import Path
import torch

class ExperimentLogger:
    def __init__(self, args):
        backends = args.get_config("Logging", "backends", ["tensorboard"])
        if isinstance(backends, str):
            backends = [backends]
        if set(backends) - {"none", "tensorboard", "swanlab"}:
            raise ValueError(f"Unknown logging backend: {backends}")
        self.writer = self.swanlab = None
        self.last_step = 0
        if "tensorboard" in backends:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(Path(args.get_config("Train", "save_result_path")) / "tensorboard"))
        if "swanlab" in backends:
            import swanlab
            swanlab.init(project=args.get_config("Logging", "project", "DIA-CLIP"),
                         experiment_name=args.get_config("Logging", "experiment_name"),
                         config=args.config, mode=args.get_config("Logging", "mode", "offline"),
                         logdir=args.get_config("Logging", "logdir"))
            self.swanlab = swanlab

    def add_scalar(self, key, value, step):
        value = value.detach().item() if torch.is_tensor(value) else float(value)
        self.last_step = max(self.last_step, int(step))
        if self.writer:
            self.writer.add_scalar(key, value, step)
        if self.swanlab:
            self.swanlab.log({key: value}, step=self.last_step)

    def add_figure(self, key, figure, step):
        if self.writer:
            self.writer.add_figure(key, figure, step)
        import matplotlib.pyplot as plt
        plt.close(figure)

    def close(self):
        try:
            if self.writer:
                self.writer.close()
        finally:
            if self.swanlab:
                self.swanlab.finish()
