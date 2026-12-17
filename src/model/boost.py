"""Boosting: a chain of generators, each trained to correct the frozen sum of the ones before it.

Stagewise additive modelling (Friedman 2001, "gradient boosting"; for networks: residual / cascaded refinement):

    F_1(x) = G_1(x)                                   stage 1: the usual model
    F_k(x) = F_{k-1}(x) + 2ν · G_k(x, F_{k-1}(x))     stage k: a new generator G_k, F_{k-1} frozen

G_k is trained on the run's usual losses (GAN + reconstruction, or the reconstruction alone) of F_k, so it fits
what F_{k-1} still gets wrong: for L2 the residual y - F_{k-1}, for L1 / SSIM / PCC their negative gradient.
ν (boost.shrinkage) is the boosting learning rate; G_k's tanh output in [-1, 1] times 2ν spans the whole range
at ν = 1. With boost.prev_input G_k also sees F_{k-1}(x) as a second input channel (stacked refinement); without,
only x (classical gradient boosting: every base learner sees the features alone). G_k's last layer starts at zero,
so F_k starts as F_{k-1} and a stage can only help on the validation metric that picks its best.pt.

Each stage is a run of its own (training.train with boost.prev = the previous stage's run folder; training.cv
--boost-stages N chains them per fold). Its checkpoints hold the whole chain (the previous stages frozen), its
evaluation scores F_k: compare eval_best of consecutive stages to see what each adds. The previous stages' run
folders must stay where they are (the chain is rebuilt from their config.yaml).

The chain stays D4-equivariant when its generators are (a sum of equivariant maps, F_{k-1} a trivial field).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def has_escnn(module):
    """Whether a network has escnn layers (then it is exported to plain PyTorch for prediction)."""
    return any(type(m).__module__.startswith("escnn") for m in module.modules())


def _export(module):
    return module.export() if hasattr(module, "export") and has_escnn(module) else module


class BoostedGenerator(nn.Module):
    """F_k = F_{k-1} + 2ν · new(x [, F_{k-1}]): prev frozen (eval mode, no gradients), new trained."""

    def __init__(self, prev, new, shrinkage=1.0, prev_input=True):
        super().__init__()
        self.prev, self.new = prev, new
        self.shrinkage, self.prev_input = float(shrinkage), bool(prev_input)
        for p in self.prev.parameters():
            p.requires_grad_(False)
        self.prev.eval()
        self.depth = getattr(new, "depth", None)
        self.stages = getattr(prev, "stages", 1) + 1

    def train(self, mode=True):
        super().train(mode)
        self.prev.eval()                                  # frozen: batch norm statistics, no dropout
        return self

    def forward(self, x, cond=None):
        with torch.no_grad():
            base = self.prev(x, cond).clamp(-1, 1)
        inp = torch.cat([x, base.to(x.dtype)], 1) if self.prev_input else x
        return base + 2 * self.shrinkage * self.new(inp, cond)

    def export(self):
        """The chain with every equivariant generator exported to plain PyTorch, for prediction."""
        return BoostedGenerator(_export(self.prev), _export(self.new), self.shrinkage, self.prev_input)


def zero_last_layer(G):
    """The generator's output layer at zero (tanh(0) = 0): a new boosting stage starts as the identity."""
    last = G.final["conv"] if isinstance(G.final, nn.ModuleDict) else G.final[1]
    with torch.no_grad():
        for p in last.parameters():
            p.zero_()


def stage_config(run):
    """The config of a run folder (a previous boosting stage)."""
    from training import config as config_mod
    run = Path(run)
    if not (run / "config.yaml").exists():
        raise SystemExit(f"boost.prev {run}: not a run folder (no config.yaml)")
    return config_mod.load(run / "config.yaml")


def stage_of(cfg):
    """The position of a config's run in its boosting chain: 1 without boost.prev."""
    n, prev = 1, cfg.boost_prev
    while prev:
        n += 1
        prev = stage_config(prev).boost_prev
        if n > 100:
            raise SystemExit("boost.prev: a chain of more than 100 stages (a loop?)")
    return n


def load_stage(run, cfg, device):
    """The generator of a previous stage's run (its best.pt, else latest.pt), checked against this stage's cfg."""
    from model.base import load_module, make_networks
    run = Path(run)
    prev = stage_config(run)
    if list(prev.organelles) != list(cfg.organelles):
        raise SystemExit(f"boost.prev {run.name} predicts {prev.organelles}, this stage {cfg.organelles}")
    if list(prev.meta_features) != list(cfg.meta_features):
        raise SystemExit(f"boost.prev {run.name} has meta_features {prev.meta_features}, this stage "
                         f"{cfg.meta_features}: every stage of a chain conditions on the same metadata")
    if prev.refocus_enabled:
        raise SystemExit(f"boost.prev {run.name} is a refocusing run: boosting stacks plain or equivariant U-Nets")
    path = run / "checkpoints" / "best.pt"
    path = path if path.exists() else run / "checkpoints" / "latest.pt"
    if not path.exists():
        raise SystemExit(f"boost.prev {run}: no checkpoints/best.pt or latest.pt (is the stage trained?)")
    G, _, _ = make_networks(prev, len(prev.organelles), 2, device)
    state = torch.load(path, map_location=device, weights_only=False)
    load_module(G, state["model"]["G"] if "model" in state else state["G"])
    return G
