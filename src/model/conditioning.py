"""Conditioning the generator on the input's metadata (model.meta_features, preprocessing/metadata.py): FiLM.

FiLM (Perez et al. 2018): an MLP maps the metadata vector m to a scale and a bias for every feature map of the
U-Net, h -> (1 + γ(m)) h + β(m), after each encoder level and each decoder block. The last layer of the MLP starts
at zero, so a new network is the unconditioned one and learns how much the metadata matter.

In the equivariant U-Net a feature is a regular field (|G| channels that the group permutes): γ and β are one
number per field, the same for its channels, so the conditioned network stays equivariant (the metadata are
invariant: a rotated image has the same microscope). The same as refocus.ModalityFiLM, with any metadata.
"""
from __future__ import annotations

import torch
from torch import nn


class MetaFiLM(nn.Module):
    """γ, β for every level listed in `units` (channels, or fields of group_size channels) from a cond vector."""

    def __init__(self, cond_dim, units, hidden=64, group_size=1):
        super().__init__()
        self.units, self.g = list(units), int(group_size)
        self.offsets = [0]
        for n in self.units:
            self.offsets.append(self.offsets[-1] + n)
        self.mlp = nn.Sequential(nn.Linear(cond_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2 * self.offsets[-1]))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, cond):
        """(B, cond_dim) -> (B, 2 * all units): the γ and β of every level."""
        if cond is None:
            raise ValueError("model.meta_features: the input's metadata are needed (model.using_meta, or meta=)")
        return self.mlp(cond.to(self.mlp[0].weight.device, self.mlp[0].weight.dtype))

    def apply(self, h, level, params):
        """h (B, C, H, W) of `level` scaled and shifted with that level's γ, β of params (forward's output)."""
        B, C, H, W = h.shape
        lo, hi, n = self.offsets[level], self.offsets[level + 1], self.offsets[-1]
        gamma, beta = params[:, lo:hi].to(h.dtype), params[:, n + lo:n + hi].to(h.dtype)
        if gamma.shape[0] != B:
            raise ValueError(f"metadata for {gamma.shape[0]} images, features of {B}")
        if self.g == 1:
            return (1 + gamma)[:, :, None, None] * h + beta[:, :, None, None]
        f = h.reshape(B, C // self.g, self.g, H, W)
        return ((1 + gamma)[:, :, None, None, None] * f + beta[:, :, None, None, None]).reshape(B, C, H, W)
