"""The reconstruction loss of all models: a weighted sum of the terms below (model.loss_<term>: their weights).

    loss_l1     L1 / MAE: the median of p(y | x); robust to bright outliers. pix2pix and CARE use it.
    loss_l2     L2 / MSE: the mean of p(y | x); blurs most where the input is ambiguous (fnet, Ounkomol 2018).
    loss_ssim   1 - SSIM (Gaussian window 11, sigma 1.5, on [0, 1] images): local structure; Zhao et al. (2017)
                found 0.84 (1 - MS-SSIM) + 0.16 L1 best for image restoration.
    loss_pcc    1 - Pearson correlation of each patch: blind to intensity scale and offset, as the PCC metric and the
                organisers' per-image 2 / 99.8 normalisation are.
    loss_msssim 1 - MS-SSIM (Wang, Simoncelli & Bovik 2003; five scales, as many as the patch holds): structure from
                fine texture up to the size of a nucleus, where single-scale SSIM sees only a ~3 px window.
    loss_grad   gradient difference: L1 between the finite differences of prediction and target (Mathieu et al.
                2016): edges and boundaries, against the soft ramps regression draws at uncertain borders.
    loss_dice   1 - soft Dice between the prediction soft-thresholded, sigmoid((pred - c) / (dice_tau x s)), and
                the target's mask (target > c): a shape term ("Spotlight", Kalinin et al. 2025). c is the midpoint
                of the means of the target's two Otsu classes and s their difference (dice_threshold()), so the
                softness follows each target's contrast. A missed nucleus or a haze painted over the background costs as much as the
                object's share of the foreground, whatever its brightness, where L1 on a sparse target is nearly
                satisfied by the background alone. Only patches whose target has structure count (informative()).
    loss_spectral, loss_complex_fourier  Fourier terms of branch feat/vqgan (model/spectral.py).

    loss_fg_weight  k >= 0: the L1 and L2 terms weigh the target's foreground pixels 1 + k and the background 1
                (a weighted mean): the organelles count more than the background they sit on, the background still
                counts (l1_mode foreground gives it 0: the network may then paint haze there for free).
    l1_mode     foreground: L1 over each target patch's foreground only (above its Otsu threshold, otsu_foreground):
                the dim background doesn't outweigh the cells (feat/elastic-foreground).
    pixel weights  preprocessing.target_variance: L1 weighted per pixel (1 + alpha x the target's local variance).
    The weights of L1 multiply: pixel weights x (l1_mode foreground: the foreground only) x (1 + loss_fg_weight on
    the foreground); each alone is what it was.

The target's foreground is its Otsu threshold's (otsu(), per target patch, on the GPU), the classical segmentation
of a fluorescence image; model.seg_head (model/seghead.py) learns the same masks as extra outputs.

Only the target channels that are real (mask) count: a patch without, say, a mitochondria target adds nothing.
Everything is computed in float32 on the networks' [-1, 1] images (SSIM, MS-SSIM and Dice on them mapped to [0, 1]).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from model.spectral import complex_fourier_loss, spectral_loss

TERMS = ("l1", "l2", "ssim", "pcc", "msssim", "grad", "dice", "spectral", "complex_fourier")
SSIM_C1, SSIM_C2 = 0.01 ** 2, 0.03 ** 2                  # constants of Wang et al. (2004) for data range 1
MS_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)    # MS-SSIM's scale weights (Wang et al. 2003)
MIN_CONTRAST = 0.15                                      # informative(): p99.5 - p0.5 of a [0, 1] target patch
                                                         # (= preprocessing.fg_thresh's default)


def gaussian_window(size=11, sigma=1.5):
    x = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]          # (1, 1, size, size)


def _ssim_parts(a, b, w):
    """(SSIM map, contrast-structure map) of image pairs a, b (M, 1, H, W) in [0, 1]; valid convolution."""
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    var_a = F.conv2d(a * a, w) - mu_a ** 2
    var_b = F.conv2d(b * b, w) - mu_b ** 2
    cov = F.conv2d(a * b, w) - mu_a * mu_b
    cs = (2 * cov + SSIM_C2) / (var_a + var_b + SSIM_C2)
    return ((2 * mu_a * mu_b + SSIM_C1) / (mu_a ** 2 + mu_b ** 2 + SSIM_C1)) * cs, cs


def ssim(a, b, window=None):
    """Mean SSIM of each image pair: a, b (M, P, P) in [0, 1] -> (M,). Valid convolution (no padding)."""
    w = (gaussian_window() if window is None else window).to(a.device)
    s, _ = _ssim_parts(a[:, None], b[:, None], w)
    return s.flatten(1).mean(1)


def ms_ssim(a, b, window=None):
    """MS-SSIM of each image pair: a, b (M, P, P) in [0, 1] -> (M,): the contrast-structure terms of the finer
    scales and the SSIM of the coarsest, each to the power of its weight (Wang et al. 2003), over as many of the
    five scales as the patch holds (each at least the window's size; weights renormalised). Negative terms are
    clamped to 0 (as pytorch_msssim's), so that fractional powers stay defined."""
    w = (gaussian_window() if window is None else window).to(a.device)
    a, b = a[:, None], b[:, None]
    levels = 1
    while levels < len(MS_WEIGHTS) and min(a.shape[-2:]) // 2 ** levels >= w.shape[-1]:
        levels += 1
    weights = torch.tensor(MS_WEIGHTS[:levels], device=a.device)
    weights = weights / weights.sum()
    out = torch.ones(a.shape[0], device=a.device)
    for i in range(levels):
        s, cs = _ssim_parts(a, b, w)
        if i < levels - 1:
            out = out * cs.flatten(1).mean(1).clamp_min(1e-6) ** weights[i]
            a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
        else:
            out = out * s.flatten(1).mean(1).clamp_min(1e-6) ** weights[i]
    return out


def pcc(a, b, eps=1e-8):
    """Pearson correlation of each image pair: a, b (M, P, P) -> (M,)."""
    a = a.flatten(1) - a.flatten(1).mean(1, keepdim=True)
    b = b.flatten(1) - b.flatten(1).mean(1, keepdim=True)
    return (a * b).sum(1) / torch.sqrt((a * a).sum(1) * (b * b).sum(1) + eps)


def otsu(r, bins=256):
    """Otsu's threshold of each image, r (M, P, P) -> (foreground bool (M, P, P), threshold (M,)): as skimage's
    threshold_otsu (a 256-bin histogram over each image's range, the threshold at a bin centre), on the device for
    the whole batch. A constant image has no foreground (threshold: its value)."""
    x = r.detach().float().flatten(1)                                  # (M, P*P)
    lo, hi = x.min(1, keepdim=True).values, x.max(1, keepdim=True).values
    span = (hi - lo).clamp_min(1e-12)
    idx = ((x - lo) / span * bins).long().clamp_(0, bins - 1)
    hist = torch.zeros(x.shape[0], bins, device=x.device).scatter_add_(1, idx, torch.ones_like(x))
    centers = lo + (torch.arange(bins, device=x.device, dtype=torch.float32) + 0.5) * span / bins   # (M, bins)
    w1, w2 = hist.cumsum(1), hist.flip(1).cumsum(1).flip(1)
    m1 = (hist * centers).cumsum(1) / w1.clamp_min(1e-12)
    m2 = (hist * centers).flip(1).cumsum(1).flip(1) / w2.clamp_min(1e-12)
    between = w1[:, :-1] * w2[:, 1:] * (m1[:, :-1] - m2[:, 1:]) ** 2
    t = centers.gather(1, between.argmax(1, keepdim=True))           # (M, 1)
    t = torch.where(hi - lo > 0, t, hi)
    return (x > t).view_as(r), t[:, 0]


def otsu_foreground(r, bins=256):
    """Pixels above the Otsu threshold of each image (otsu()), r (M, P, P) -> bool (M, P, P); a constant image, or
    one with nothing above it, is all foreground (l1_mode foreground: such a patch keeps its plain L1)."""
    fg, _ = otsu(r, bins)
    x = r.detach().float().flatten(1)
    flat = (x.max(1).values - x.min(1).values) <= 0
    empty = ~fg.flatten(1).any(1)
    return fg | (flat | empty)[:, None, None]


def informative(r01, fg, min_contrast=MIN_CONTRAST):
    """(M,) bool: the target patches (in [0, 1]) with structure to segment: p99.5 - p0.5 above min_contrast and a
    foreground that is neither empty nor everything. An empty or flat patch's Otsu "foreground" is noise."""
    x = r01.detach().float().flatten(1)
    k = x.shape[1]
    lo = x.kthvalue(max(1, int(0.005 * k)), dim=1).values
    hi = x.kthvalue(max(1, int(0.995 * k)), dim=1).values
    share = fg.flatten(1).float().mean(1)
    return (hi - lo > min_contrast) & (share > 0.001) & (share < 0.95)


def dice_threshold(r01, fg):
    """(centre (M,), contrast (M,)) of the target patches' soft threshold for loss_dice: the midpoint between the
    means of Otsu's two classes (one isodata step from Otsu's threshold) and their difference. On a sparse target
    Otsu's threshold sits just above the background (a few noise std: 0.08 for a 0.05 background and 0.8 objects),
    so a sigmoid around it would give the background itself p ~ 0.3; the midpoint is as far from both classes."""
    x, f = r01.detach().float(), fg.float()
    n_fg, n_bg = f.sum((1, 2)).clamp_min(1), (1 - f).sum((1, 2)).clamp_min(1)
    mu_fg, mu_bg = (x * f).sum((1, 2)) / n_fg, (x * (1 - f)).sum((1, 2)) / n_bg
    return (mu_fg + mu_bg) / 2, (mu_fg - mu_bg).clamp_min(1e-3)


def soft_dice(p, m, eps=1.0):
    """1 - soft Dice of each pair: p, m (M, P, P) in [0, 1] -> (M,)."""
    p, m = p.flatten(1), m.flatten(1)
    return 1 - (2 * (p * m).sum(1) + eps) / (p.sum(1) + m.sum(1) + eps)


def gradient_difference(f, r):
    """Mean |d f - d r| over the horizontal and vertical finite differences of image pairs (M, P, P)."""
    dx = (f[:, :, 1:] - f[:, :, :-1]) - (r[:, :, 1:] - r[:, :, :-1])
    dy = (f[:, 1:, :] - f[:, :-1, :]) - (r[:, 1:, :] - r[:, :-1, :])
    return 0.5 * (dx.abs().mean() + dy.abs().mean())


def present_pairs(fake, real, mask):
    """(fake, real) of the real target channels only, flattened to (M, P, P), and (n, c) indices (None: all)."""
    if mask is None or bool(mask.all()):
        return fake.flatten(0, 1), real.flatten(0, 1), None
    n, c = mask.to(fake.device).bool().nonzero(as_tuple=True)
    return fake[n, c], real[n, c], (n, c)


class ReconstructionLoss:
    """loss(fake, real, mask) -> (total, {term: value}) for images (N, C, P, P) in [-1, 1]; mask (N, C) of the real
    target channels (None = all)."""

    def __init__(self, cfg):
        self.weights = {t: float(getattr(cfg, f"loss_{t}", 0) or 0) for t in TERMS}
        self.weights = {t: w for t, w in self.weights.items() if w}
        self.fg_weight = float(getattr(cfg, "loss_fg_weight", 0) or 0)
        self.tau = float(getattr(cfg, "dice_tau", 0.125) or 0.125)
        self.foreground = getattr(cfg, "l1_mode", "standard") == "foreground"
        self.window = gaussian_window()

    @property
    def needs_foreground(self):
        return bool(self.fg_weight) or "dice" in self.weights

    def __call__(self, fake, real, mask=None, pixel_weights=None):
        fake, real = fake.float(), real.float()
        f, r, idx = present_pairs(fake, real, mask)
        w_pix = None                                      # preprocessing.target_variance: (N, C, P, P)
        if pixel_weights is not None:
            pixel_weights = pixel_weights.to(device=fake.device, dtype=torch.float32)
            w_pix = pixel_weights.flatten(0, 1) if idx is None else pixel_weights[idx]
        f01, r01 = (f + 1) / 2, (r + 1) / 2
        fg = None
        if self.needs_foreground:
            fg, _ = otsu(r01)
        parts = {}
        for term in self.weights:
            if term in ("l1", "l2"):
                err = (f - r).abs() if term == "l1" else (f - r) ** 2
                w = None
                if term == "l1":
                    w = w_pix
                    if self.foreground:                   # l1_mode foreground: the targets' foreground only
                        only = otsu_foreground(r).float()
                        w = only if w is None else w * only
                if self.fg_weight:
                    k = 1 + self.fg_weight * fg.float()
                    w = k if w is None else w * k
                parts[term] = err.mean() if w is None else (w * err).sum() / w.sum().clamp_min(1e-8)
            elif term == "ssim":
                parts[term] = 1 - ssim(f01, r01, self.window).mean()
            elif term == "msssim":
                parts[term] = 1 - ms_ssim(f01, r01, self.window).mean()
            elif term == "pcc":
                parts[term] = 1 - pcc(f, r).mean()
            elif term == "grad":
                parts[term] = gradient_difference(f, r)
            elif term == "dice":
                keep = informative(r01, fg)
                if bool(keep.any()):
                    c, spread = dice_threshold(r01[keep], fg[keep])
                    c, spread = c[:, None, None], spread[:, None, None]
                    p = torch.sigmoid((f01[keep] - c) / (self.tau * spread))
                    parts[term] = soft_dice(p, (r01[keep] > c).float()).mean()
                else:
                    parts[term] = f.sum() * 0.0
            elif term == "spectral":
                parts[term] = spectral_loss(f, r)
            elif term == "complex_fourier":
                parts[term] = complex_fourier_loss(f, r)
        total = sum(self.weights[t] * v for t, v in parts.items())
        return total, parts
