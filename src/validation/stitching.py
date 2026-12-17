"""Whole-image prediction: overlapping patch_size tiles blended with a window (no seams).

Near a tile's edge the generator sees only part of the cells, so each tile is weighted by a window, high in its
centre, low at its edges: every pixel's value comes mostly from a tile where it was near the middle. The window
(Hann by default) and its parameters are chosen in the config (evaluation: eval_window); see windows.py.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from preprocessing.tiles import pad_to
from validation.windows import window2d


def padded_size(n, patch, stride):
    return patch if n <= patch else patch + math.ceil((n - patch) / stride) * stride


def tile_origins(H, W, patch, stride):
    """Padded size and top-left corners of the tiles covering the whole (reflect-padded) image."""
    Hp, Wp = padded_size(H, patch, stride), padded_size(W, patch, stride)
    return Hp, Wp, [(y, x) for y in range(0, Hp - patch + 1, stride) for x in range(0, Wp - patch + 1, stride)]


def hann2d(n):
    """The default window (earlier name)."""
    return window2d(n, "hann")


class Stitcher:
    """Weighted blending of overlapping tile predictions (C channels) with a window (windows.py): a tile's centre
    counts more than its edge."""

    def __init__(self, H, W, patch, stride, channels=1, window=None):
        self.H, self.W, self.patch = H, W, patch
        self.Hp, self.Wp, self.origins = tile_origins(H, W, patch, stride)
        self.acc = np.zeros((channels, self.Hp, self.Wp), np.float32)
        self.wsum = np.zeros((self.Hp, self.Wp), np.float32)
        self.win = np.maximum(window2d(patch, window), np.finfo(np.float32).eps ** 2)

    def add(self, y, x, tile):
        """tile: (C, P, P)."""
        p = self.patch
        self.acc[:, y:y + p, x:x + p] += tile * self.win
        self.wsum[y:y + p, x:x + p] += self.win

    def result(self):
        if np.any(self.wsum[:self.H, :self.W] <= 0):
            raise ValueError("tile grid left pixels uncovered")
        return self.acc[:, :self.H, :self.W] / self.wsum[:self.H, :self.W]


def input_channels(model, x01):
    """[the network's input channels] of a whole input image x01 (H, W): itself, and with
    preprocessing.segmentation_mask its foreground mask (variance.foreground_mask); for a model or an Ensemble of
    them (their first model's setting)."""
    first = getattr(model, "models", [model])[0]
    cfg = getattr(first, "cfg", None)
    if not getattr(cfg, "segmentation_mask", False):
        return [x01]
    from preprocessing.variance import foreground_mask
    return [x01, foreground_mask(x01, cfg.mask_radius)]


def clip_prediction(pred):
    if not np.isfinite(pred).all():
        raise FloatingPointError("nonfinite whole-image prediction")
    return np.clip(pred, 0, 1)


def predict_image(model, x01, patch, stride=None, batch=16, window=None):
    """Whole image (H, W) in [0, 1] -> prediction (C, H, W) of `model` (anything with .predict(patches, batch)
    giving (N, C, P, P)): overlapping tiles blended with `window` (a spec of windows.py; None = Hann).
    stride defaults to patch // 2."""
    stride = stride or patch // 2
    Hp, Wp, origins = tile_origins(*x01.shape, patch, stride)
    xp = np.stack([pad_to(c, Hp, Wp) for c in input_channels(model, x01)])
    st = None
    for start in range(0, len(origins), batch):
        positions = origins[start:start + batch]
        tiles = torch.from_numpy(np.stack([xp[:, y:y + patch, x:x + patch] for y, x in positions]))
        preds = model.predict(tiles, batch).numpy()
        if st is None:
            st = Stitcher(*x01.shape, patch, stride, preds.shape[1], window)
        for (y, x), tile in zip(positions, preds):
            st.add(y, x, tile)
    return clip_prediction(st.result())


def predict_padded(model, x01, depth, batch=1):
    """Whole image (H, W) in [0, 1] -> prediction (C, H, W) in one pass: reflect-padded, centred, to the next size
    size divisible by 2^depth (plain) or one greater (equivariant), predicted and cropped back. For the equivariant
    generator this keeps 90° rotations exact when H and W are odd (the padding is then centred); for even sizes
    the padding is one pixel off-centre. Needs memory for the whole image at once."""
    from model.equivariant import next_valid_size
    H, W = x01.shape
    first = getattr(model, "models", [model])[0]
    if getattr(getattr(first, "cfg", None), "equivariant", True):
        Hp, Wp = next_valid_size(H, depth), next_valid_size(W, depth)
    else:
        step = 2 ** depth
        Hp, Wp = math.ceil(H / step) * step, math.ceil(W / step) * step
    top, left = (Hp - H) // 2, (Wp - W) // 2
    xp = np.stack([np.pad(c, ((top, Hp - H - top), (left, Wp - W - left)), mode="reflect")
                   for c in input_channels(model, x01)])
    pred = model.predict(torch.from_numpy(np.ascontiguousarray(xp, dtype=np.float32))[None], batch)[0].numpy()
    if pred.shape[-2:] != (Hp, Wp):
        raise ValueError(f"padded prediction has shape {pred.shape[-2:]}, expected {(Hp, Wp)}")
    return clip_prediction(pred[:, top:top + H, left:left + W])
