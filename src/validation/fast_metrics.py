"""The official metrics (metrics.compute_official) in torch, on the GPU when there is one: what the whole-image
validation during training (validation.val_whole) computes many times over.

Same formulas as metrics.py, in float64: the organisers' normalisation (percentiles 2 / 99.8 of each image, numpy's
linear interpolation, unclipped, the image unchanged if they are equal), and skimage's SSIM with its defaults
(7 x 7 uniform window, sample covariance, the 3 px border left out of the mean: exactly the windows avg_pool2d
computes without padding) and the organisers' data range in compute_official (the larger range of the two images;
1 elsewhere). They agree with metrics.py to about 1e-9 (tests/test_fast_metrics.py, tests/test_leaderboard.py).
The final evaluation keeps metrics.py.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from validation.metrics import LMC_PMAX, LMC_PMIN

WIN, K1, K2 = 7, 0.01, 0.03


def percentiles(t, qs):
    """numpy.percentile(t, qs) (linear interpolation) of a tensor, as 0-d tensors of its dtype."""
    s = t.flatten().sort().values
    n = s.numel()
    out = []
    for q in qs:
        pos = (n - 1) * (q / 100.0)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        out.append(s[lo] + (s[hi] - s[lo]) * (pos - lo))
    return out


def lmc_normalize(t):
    """metrics.lmc_normalize in float64."""
    t = t.double()
    lo, hi = percentiles(t, (LMC_PMIN, LMC_PMAX))
    return t if bool(lo == hi) else (t - lo) / (hi - lo)


def ssim(a, b, data_range=1.0):
    """skimage.metrics.structural_similarity(a, b, data_range=data_range) with its defaults, for 2D tensors."""
    a, b = a.double()[None, None], b.double()[None, None]
    pool = lambda x: F.avg_pool2d(x, WIN, stride=1)
    ux, uy = pool(a), pool(b)
    uxx, uyy, uxy = pool(a * a), pool(b * b), pool(a * b)
    norm = WIN * WIN / (WIN * WIN - 1)                    # sample covariance
    vx, vy, vxy = norm * (uxx - ux * ux), norm * (uyy - uy * uy), norm * (uxy - ux * uy)
    c1, c2 = (K1 * data_range) ** 2, (K2 * data_range) ** 2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    return s.mean()


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = torch.sqrt((a * a).sum() * (b * b).sum())
    return (a * b).sum() / d if bool(d > 0) else torch.zeros((), dtype=torch.float64, device=a.device)


NAMES = ("ssim", "pcc", "mae", "mse", "psnr", "ed", "cd")


def official_range(a, b):
    """metrics.official_range: the larger of the two images' ranges, 1 if both are flat."""
    r = max(float(a.max() - a.min()), float(b.max() - b.min()))
    return r if r > 0 else 1.0


def cosine_distance(a, b):
    """metrics.cosine_distance: |1 - cos| of the flattened images, 1 where one is all zeros."""
    a, b = a.double().flatten(), b.double().flatten()
    d = float(torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b))
    return abs(1.0 - min(1.0, max(-1.0, float((a * b).sum()) / d))) if d > 0 else 1.0


def compute(pred, target, names=NAMES, data_range=1.0):
    """{metric: float} of a 2D prediction against its target, both as given (already normalised). data_range: SSIM's
    (None = the organisers' range of the two images)."""
    p, t = pred.double(), target.double()
    if not (p.isfinite().all() and t.isfinite().all()):
        raise FloatingPointError("nonfinite pixels in metric input")
    if p.shape != t.shape:
        raise ValueError(f"shapes differ: {tuple(p.shape)} vs {tuple(t.shape)}")
    out, d = {}, p - t
    mse = None
    for n in names:
        if n == "ssim":
            out[n] = float(ssim(p, t, official_range(p, t) if data_range is None else data_range))
        elif n == "pcc":
            out[n] = float(pcc(p, t))
        elif n == "mae":
            out[n] = float(d.abs().mean())
        elif n in ("mse", "psnr"):
            mse = float((d * d).mean()) if mse is None else mse
            out[n] = mse if n == "mse" else (float("inf") if mse == 0 else -10 * math.log10(mse))
        elif n == "ed":
            out[n] = float(torch.linalg.vector_norm(d.flatten()))
        elif n == "cd":
            out[n] = cosine_distance(p, t)
        else:
            raise ValueError(f"unknown metric {n}")
    return out


def compute_official(pred, target_raw, names=NAMES):
    """metrics.compute_official on tensors: the prediction and the raw target each normalised the organisers' way,
    SSIM with their data range."""
    return compute(lmc_normalize(pred), lmc_normalize(target_raw), names, data_range=None)
