"""Learning rates are defined by optimizer updates, including the next update."""
import math

class WarmupCosineScheduler:
    KIND = "linear_warmup_cosine_updates_v1"

    def __init__(self, optimizer, total_steps, warmup_steps, min_lr, completed_steps=0):
        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_lr = float(min_lr)
        self.base_lrs = [float(group.get("initial_lr", group["lr"])) for group in optimizer.param_groups]
        if not 0 < self.warmup_steps < self.total_steps:
            raise ValueError(f"warmup_steps must be between 1 and total_steps-1; got {self.warmup_steps}/{self.total_steps}")
        if self.min_lr < 0 or any(self.min_lr > lr for lr in self.base_lrs):
            raise ValueError("min_lr must be between zero and every base learning rate")
        self.completed_steps = int(completed_steps)
        if not 0 <= self.completed_steps <= self.total_steps:
            raise ValueError("completed_steps is outside the training plan")
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["initial_lr"] = base
        self._apply()

    def learning_rate(self, base_lr, update):
        update = min(max(int(update), 1), self.total_steps)
        if update <= self.warmup_steps:
            return base_lr * update / self.warmup_steps
        progress = (update - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        return self.min_lr + (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2

    def _apply(self):
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = self.learning_rate(base, self.completed_steps + 1)

    def step(self):
        self.completed_steps += 1
        if self.completed_steps > self.total_steps:
            raise ValueError("Optimizer updates exceed configured total_steps")
        self._apply()

    def state_dict(self):
        return {"kind": self.KIND, "total_steps": self.total_steps,
                "warmup_steps": self.warmup_steps, "min_lr": self.min_lr,
                "base_lrs": self.base_lrs, "completed_steps": self.completed_steps}

    def load_state_dict(self, state):
        for key in ("kind", "total_steps", "warmup_steps", "min_lr", "base_lrs"):
            expected = self.KIND if key == "kind" else getattr(self, key)
            if state.get(key) != expected:
                raise ValueError(f"Resume scheduler plan mismatch for {key}: {state.get(key)} != {expected}")
        if state["completed_steps"] != self.completed_steps:
            raise ValueError("Scheduler update count differs from checkpoint global_step")
        self._apply()
