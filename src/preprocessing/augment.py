"""Augmentation for microscopes the model hasn't seen (preprocessing.aug_*), on top of the flips and 90° rotations of
`augment`. All of it is off by default (every magnitude 0) and applies only where `augment` is on (rules can switch
it off for some pairs).

  zoom        aug_scale: the patch is cut from a window of round(patch_size x s) px and resized to patch_size
              (input and targets alike, bilinear, antialiased when shrinking), log s ~ U(-aug_scale, aug_scale):
              structures at other pixel sizes than the training studies' (LMC1: 0.05-0.33 µm). The window stays
              inside its training tile and the image, so s is capped at train_tile / patch_size.
  input only  what differs between microscopes and cameras, the targets untouched, in this order:
              aug_blur        Gaussian blur, sigma ~ U(0, aug_blur) px (defocus, a lower NA)
              aug_contrast    around the patch mean: x e^u, u ~ U(-aug_contrast, aug_contrast)
              aug_brightness  + u, u ~ U(-aug_brightness, aug_brightness)
              aug_gamma       x^(e^u), u ~ U(-aug_gamma, aug_gamma), on the input clipped to [0, 1]
              aug_noise       + Gaussian noise, std ~ U(0, aug_noise)
              then clipped to [0, 1], the range of the normalised input.

  elastic     elastic_prob: a smooth random displacement field (white noise smoothed by a Gaussian of elastic_sigma
              px, scaled to an RMS of elastic_alpha px) warps input and targets alike (bilinear, reflected at the
              border), with probability elastic_prob, after the flips and rotations: cells of other shapes.
  Fourier     aug_fourier: the low frequencies of the input's Fourier amplitude mixed with another patch's
              (fourier_mix), applied to the batch on the GPU by the model's training step (model/base.py), not here.

Each of them is applied to a patch with probability aug_p, independently. The random numbers come from the
generator of the item (dataset.TrainPatches) or from the sampler's record (patches.PatchSampler: the window size
and a seed for the rest), so that the number of DataLoader workers doesn't change them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, map_coordinates

INPUT_ONLY = ("blur", "contrast", "brightness", "gamma", "noise")


@dataclass(frozen=True)
class Augment:
    p: float = 0.5
    scale: float = 0.0
    blur: float = 0.0
    contrast: float = 0.0
    brightness: float = 0.0
    gamma: float = 0.0
    noise: float = 0.0
    elastic_p: float = 0.0
    elastic_alpha: float = 3.0
    elastic_sigma: float = 10.0

    @classmethod
    def of(cls, cfg):
        return cls(p=float(cfg.aug_p), scale=float(cfg.aug_scale), blur=float(cfg.aug_blur),
                   contrast=float(cfg.aug_contrast), brightness=float(cfg.aug_brightness),
                   gamma=float(cfg.aug_gamma), noise=float(cfg.aug_noise),
                   elastic_p=float(getattr(cfg, "elastic_prob", 0.0)),
                   elastic_alpha=float(getattr(cfg, "elastic_alpha", 3.0)),
                   elastic_sigma=float(getattr(cfg, "elastic_sigma", 10.0)))

    @property
    def zoom(self):
        return self.p > 0 and self.scale > 0

    @property
    def photometric(self):
        return self.p > 0 and any(getattr(self, k) > 0 for k in INPUT_ONLY)

    @property
    def elastic(self):
        return self.elastic_p > 0 and self.elastic_alpha > 0

    def __bool__(self):
        return self.zoom or self.photometric or self.elastic

    def describe(self):
        if not self:
            return "none"
        parts = []
        if self.zoom:
            parts.append(f"zoom {math.exp(-self.scale):.2f}x-{math.exp(self.scale):.2f}x")
        for k in INPUT_ONLY:
            v = getattr(self, k)
            if v > 0:
                parts.append(f"{k} {v:g}")
        out = f"each with probability {self.p:g}: " + ", ".join(parts) if parts else ""
        if self.elastic:
            out += ("; " if out else "") + (f"elastic with probability {self.elastic_p:g}: RMS {self.elastic_alpha:g} "
                                            f"px, smoothed over {self.elastic_sigma:g} px")
        return out

    def size(self, rng, P, limit):
        """Side of the window a P px patch is cut from: P, or with probability p round(P e^u), u ~ U(+-scale),
        capped to limit (the training tile and the image)."""
        u, hit = rng.uniform(-self.scale, self.scale), rng.random() < self.p
        if not hit:
            return P
        return int(min(limit, max(2, round(P * math.exp(u)))))

    def params(self, rng):
        """The input-only augmentation of one patch: {name: value} of those drawn (each with probability p)."""
        out = {}
        for name in INPUT_ONLY:
            mag = getattr(self, name)
            if mag <= 0:
                continue
            u, hit = rng.random(), rng.random() < self.p
            if hit:
                out[name] = u * mag if name in ("blur", "noise") else (2 * u - 1) * mag
        if "noise" in out:
            out["noise_seed"] = int(rng.integers(2 ** 62))
        if self.elastic and rng.random() < self.elastic_p:  # drawn last: the draws above are those without it
            out["elastic_seed"] = int(rng.integers(2 ** 62))
        return out


def apply(a, params):
    """The input patch a (H, W) float32 in [0, 1] with the augmentation `params` (Augment.params), in [0, 1]."""
    if not params or not any(k in params for k in INPUT_ONLY):   # none drawn (elastic_seed: done before this)
        return a
    a = np.array(a, np.float32)
    if params.get("blur", 0) > 0:
        a = gaussian_filter(a, params["blur"], mode="reflect")
    if "contrast" in params:
        m = a.mean()
        a = (a - m) * math.exp(params["contrast"]) + m
    if "brightness" in params:
        a = a + params["brightness"]
    if "gamma" in params:
        a = np.clip(a, 0, 1) ** math.exp(params["gamma"])
    if "noise" in params:
        a = a + np.random.default_rng(params["noise_seed"]).normal(0, params["noise"], a.shape).astype(np.float32)
    return np.clip(a, 0, 1).astype(np.float32)


def elastic(planes, seed, aug, nearest=None):
    """[planes, each (H, W) or (C, H, W), or None] warped by one smooth random displacement field (elastic_prob):
    white noise smoothed by a Gaussian of aug.elastic_sigma px, scaled to an RMS displacement of aug.elastic_alpha px;
    bilinear (nearest[i]: nearest neighbour, for masks), reflected at the border. None stays None."""
    shape = next(p.shape[-2:] for p in planes if p is not None)
    rng = np.random.default_rng(seed)
    dy = gaussian_filter(rng.standard_normal(shape), aug.elastic_sigma)
    dx = gaussian_filter(rng.standard_normal(shape), aug.elastic_sigma)
    k = aug.elastic_alpha / max(float(np.sqrt(np.mean(dx ** 2 + dy ** 2))), 1e-8)
    yy, xx = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    coords = np.stack([yy + k * dy, xx + k * dx])
    out = []
    for i, p in enumerate(planes):
        if p is None:
            out.append(None)
            continue
        order = 0 if nearest is not None and nearest[i] else 1
        warp = lambda c: map_coordinates(np.asarray(c, np.float32), coords, order=order, mode="reflect")
        out.append((warp(p) if p.ndim == 2 else np.stack([warp(c) for c in p])).astype(np.float32))
    return out


def resize(a, P):
    """A normalised patch (Q, Q) or (C, Q, Q) float32 in [0, 1] -> (P, P) or (C, P, P): bilinear, antialiased when
    shrinking (a zoomed window), still in [0, 1] (the filter's rounding can pass 1 by 1e-7)."""
    if a.shape[-1] == P and a.shape[-2] == P:
        return a
    t = torch.from_numpy(np.ascontiguousarray(a, np.float32))
    t = t[None, None] if t.ndim == 2 else t[None]
    out = F.interpolate(t, size=(P, P), mode="bilinear", align_corners=False, antialias=True)[0]
    return np.clip((out[0] if a.ndim == 2 else out).numpy(), 0, 1)


# ============================================================================ Fourier amplitude mixing (GPU)
def fourier_mix(x, strength, beta=0.1, p=0.5, generator=None):
    """Input patches x (N, 1, P, P) in [0, 1] (a torch tensor, on any device) with the low frequencies of their
    Fourier AMPLITUDE mixed with those of another patch of the batch, the phase kept (preprocessing.aug_fourier):

        A' = A + lam * m * (A_other - A),  x' = Re F^-1(A' e^(i phase)),  clipped to [0, 1]

    lam ~ U(0, strength) per patch, applied with probability p (else lam = 0); m selects |f| <= beta cycles/px in
    both axes (FDA's window, Yang & Soatto 2020: beta = L); the other patch is the batch rolled by a random shift,
    so never the patch itself. The amplitude carries what differs between microscopes and studies (illumination,
    contrast, background, the blur of the optics); the phase carries where the structures are (FACT, Xu et al.
    2021; FedDG, Liu et al. 2021). The targets are untouched: the cells don't move."""
    import torch
    n = x.shape[0]
    if n < 2 or strength <= 0 or p <= 0:
        return x
    dev = x.device
    lam = torch.rand(n, device=dev, generator=generator) * strength
    lam = lam * (torch.rand(n, device=dev, generator=generator) < p)
    if not bool((lam > 0).any()):
        return x
    shift = int(torch.randint(1, n, (1,), device=dev, generator=generator).item())
    X = torch.fft.fft2(x.float())
    amp, phase = X.abs(), torch.angle(X)
    H, W = x.shape[-2:]
    fy = torch.fft.fftfreq(H, device=dev).abs() <= beta
    fx = torch.fft.fftfreq(W, device=dev).abs() <= beta
    m = (fy[:, None] & fx[None, :]).to(amp.dtype)
    other = torch.roll(amp, shifts=shift, dims=0)
    amp = amp + lam.view(n, 1, 1, 1) * m * (other - amp)
    out = torch.fft.ifft2(torch.polar(amp, phase)).real
    return out.clamp(0, 1).to(x.dtype)
