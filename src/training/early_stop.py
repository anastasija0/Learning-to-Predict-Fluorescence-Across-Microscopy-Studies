"""Early stopping on the validation best_metric (Prechelt, 1998).

After each validation the metric (smoothed by an EMA if early_stop_smooth > 0) is compared with the best so far:
an improvement of more than early_stop_min_delta resets the wait; training stops when it has waited
early_stop_patience epochs. The wait only counts after early_stop_start epochs (auto: `epochs` with the linear
policy, i.e. from the start of the decay: a GAN's validation scores oscillate on the constant-lr plateau and often
only rise once the lr decays, so stopping there would skip the phase that helps most).

It only decides when to stop: checkpoints/best.pt is still the generator of the best raw validation score.
"""
from __future__ import annotations

from validation.metrics import HIGHER_IS_BETTER


def start_epoch(cfg):
    if cfg.early_stop_start >= 0:
        return cfg.early_stop_start
    return cfg.epochs if cfg.lr_policy == "linear" else 0


class EarlyStopping:
    def __init__(self, cfg, higher=None):
        """higher: whether the metric given to step() is better when higher (default: that of best_metric; the
        refocus pretraining validates an L1 instead)."""
        self.patience, self.min_delta, self.smooth = cfg.early_stop_patience, cfg.early_stop_min_delta, cfg.early_stop_smooth
        self.higher = HIGHER_IS_BETTER[cfg.best_metric] if higher is None else bool(higher)
        self.start = start_epoch(cfg)
        self.ema = self.best = None
        self.best_epoch, self.stopped = 0, None

    @property
    def enabled(self):
        return self.patience > 0

    def step(self, epoch, value):
        """Record the validation `value` of `epoch` (1-based); True: stop now."""
        self.ema = value if self.ema is None or not self.smooth else self.smooth * self.ema + (1 - self.smooth) * value
        gain = None if self.best is None else (self.ema - self.best if self.higher else self.best - self.ema)
        if gain is None or gain > self.min_delta:
            self.best, self.best_epoch = self.ema, epoch
        if self.enabled and epoch - max(self.best_epoch, self.start) >= self.patience:
            self.stopped = epoch
            return True
        return False

    def describe(self):
        if not self.enabled:
            return "off"
        return (f"patience {self.patience} epochs, min_delta {self.min_delta:g}, counting after epoch {self.start}"
                + (f", EMA {self.smooth:g}" if self.smooth else ""))

    def state_dict(self):
        return {"ema": self.ema, "best": self.best, "best_epoch": self.best_epoch, "stopped": self.stopped}

    def load_state_dict(self, state):
        for k, v in (state or {}).items():
            setattr(self, k, v)
