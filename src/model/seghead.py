"""Segmentation head (model.seg_head): the generator also predicts where each organelle is.

Why. The pixel losses (L1, SSIM, PCC) are satisfied to a large extent by the background: on a sparse target
(mitochondria, tubulin, a few nuclei) a prediction that is the background alone already has a small L1 and an SSIM
near that of the model (a constant image scores SSIM 0.454 against the reference model's 0.404 on the archived LMC2
validation crops, branch feat/vqgan, notebooks/lmc2_hypothesis_testing.ipynb). Where the input is ambiguous, the
conditional median the network learns is then "no organelle", and objects it is unsure of are not drawn. A mask
target turns "is there an organelle here" into a classification of its own, which BCE and Dice weigh by objects,
not by intensity: a dim nucleus costs as much as a bright one, and a missed object costs its share of the
foreground (Spotlight, Kalinin et al. 2025, use the same Otsu foreground for a Dice term; multi-task segmentation +
regression: e.g. Ounkomol et al. 2018's label-free models are judged by segmentations of their predictions).

What. The network has 2C output channels instead of C: C intensities, as before, and C masks (tanh in [-1, 1],
probability (m + 1) / 2). The target masks are the targets' Otsu foregrounds (losses.otsu, per target patch, on the
GPU), all-background for a target patch without structure (losses.informative). Loss: model.loss_seg x (BCE + soft
Dice), Dice over the patches with structure, added to the reconstruction loss (pix2pix: inside lambda_l1), over the
real target channels only. Everything downstream (prediction, stitching, evaluation, the discriminator, ensembles)
sees the C intensities alone; with model.seg_gate = g > 0 those are multiplied by the mask probability^g in eval mode
(background haze suppressed: "detection" of the organelles gates the regression), 0 = the masks only train the
shared features. predict_masks() gives the masks themselves (the organelles' segmentation, an output of its own).

Not with boosting or refocusing (config check). The weights of the wrapped network are under "net." in checkpoints.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.losses import informative, otsu, present_pairs, soft_dice


class MaskedGenerator(nn.Module):
    """net (2C outputs in [-1, 1]) as a generator of C intensities; the C mask channels of the last forward are kept
    in .mask (for the loss). gate > 0: in eval mode the intensities are multiplied (in [0, 1]) by p^gate."""

    def __init__(self, net, n_out, gate=0.0):
        super().__init__()
        self.net, self.n_out, self.gate = net, int(n_out), float(gate)
        self.mask = None

    def __getattr__(self, name):
        """What the wrapped network has (depth, fields, ... that training logs and the equivariant code read)."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("net"), name)

    def forward(self, x, cond=None):
        y = self.net(x) if cond is None else self.net(x, cond)
        out, m = y[:, :self.n_out], y[:, self.n_out:]
        self.mask = m
        if self.gate > 0 and not self.training:
            p = ((m.float() + 1) / 2).clamp(0, 1)
            out = (((out.float() + 1) / 2) * p ** self.gate * 2 - 1).to(y.dtype)
        return out

    def export(self):
        """The plain-PyTorch copy (equivariant networks, model.eq_export)."""
        return MaskedGenerator(self.net.export(), self.n_out, self.gate)


def find(G):
    """The MaskedGenerator in a generator (itself, or None)."""
    return next((m for m in G.modules() if isinstance(m, MaskedGenerator)), None)


def mask_targets(B, mask):
    """(target masks (M, P, P) float, informative (M,) bool, present indices) of the real target channels of B
    (N, C, P, P) in [-1, 1]: Otsu foreground, zeros where the target patch has no structure."""
    _, r, idx = present_pairs(B, B, mask)
    r01 = (r.float() + 1) / 2
    fg, _ = otsu(r01)
    keep = informative(r01, fg)
    return fg.float() * keep[:, None, None].float(), keep, idx


def seg_loss(mask_out, B, mask, tau=None):
    """(BCE + soft Dice, {'seg_bce', 'seg_dice'}) of the mask channels mask_out (N, C, P, P) in [-1, 1] against the
    targets' masks, over the real target channels (mask (N, C) or None)."""
    target, keep, idx = mask_targets(B, mask)
    m = mask_out.float()
    m = m.flatten(0, 1) if idx is None else m[idx[0], idx[1]]
    p = ((m + 1) / 2).clamp(1e-4, 1 - 1e-4)
    bce = F.binary_cross_entropy(p, target)
    dice = soft_dice(p[keep], target[keep]).mean() if bool(keep.any()) else p.sum() * 0.0
    return bce + dice, {"seg_bce": bce, "seg_dice": dice}


@torch.no_grad()
def predict_masks(model, x01, batch=16):
    """Mask probabilities (N, C, P, P) in [0, 1] of a model with seg_head for patches x01 (N, 1, P, P) in [0, 1]."""
    G = model.inference_generator()
    head = find(G)
    if head is None:
        raise ValueError("this model has no segmentation head (model.seg_head)")
    out = []
    for i in range(0, len(x01), batch):
        xb = x01[i:i + batch].to(model.device)
        cond = model._cond_batch(len(xb))
        with model._autocast():
            G(xb * 2 - 1) if cond is None else G(xb * 2 - 1, cond)
        out.append(((head.mask.float() + 1) / 2).clamp(0, 1).cpu())
    return torch.cat(out)
