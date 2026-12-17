"""The quantizers of the VQGAN (vqgan.py): a feature map (N, d, h, w) -> its nearest codes, the same shape.

    VectorQuantizer  a learned codebook of K vectors (VQ-VAE, van den Oord et al. 2017; VQGAN, Esser et al. 2021).
                     Each feature vector is replaced by its nearest code. Loss: ||sg[z] - e||² (moves the codes to the
                     features) + beta ||z - sg[e]||² (the "commitment": keeps the features near their codes).
        l2_norm      ViT-VQGAN (Yu et al. 2021, sec. 3.2): features and codes l2-normalised, so the nearest code is
                     the one of the highest cosine similarity; with factorised codes (a low code_dim: vqgan.py's 1x1
                     projections to and from it) more of the codebook is used.
        ema          VQ-VAE appendix A.1: the codes are exponential moving averages of the features assigned to them
                     (decay gamma, 0.99 in the paper) instead of being learned from the codebook loss; the commitment
                     term stays. Laplace smoothing of the counts keeps unused codes finite.
        estimator    how the decoder's gradient reaches the encoder through the (non-differentiable) lookup:
                     ste = straight-through, the gradient at the code copied to the feature (Bengio et al. 2013, as in
                     VQ-VAE and VQGAN) | rotation = the rotation trick (Fifty et al. 2024, Algorithm 1): the code as a
                     rotation and rescaling of the feature, both treated as constants, so the gradient is rotated
                     with them; better codebook use and a lower quantization error in their VQGAN experiments.
    FSQ              finite scalar quantization (Mentzer et al. 2023): each of d = len(levels) channels is bounded
                     (tanh) and rounded to one of L_i values, an implicit codebook of prod(L_i) codes that can't
                     collapse; no codebook, no auxiliary loss (the loss is 0), straight-through rounding.

Both return (codes, loss, stats): stats = indices (N, h, w) of the codes used, and the batch's usage (share of the
codebook used) and perplexity (exp of the entropy of the code histogram: K when every code is used alike). In eval
mode the forward is the plain lookup, so a traced generator (torch.jit.trace, inference/bundle.py) needs nothing of
this module.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

CHUNK = 1024                                              # codes per distance matrix (memory: rows x CHUNK)


def usage_stats(indices, k):
    """(share of the k codes used, perplexity) of a batch's code indices."""
    counts = torch.bincount(indices.flatten(), minlength=k).float()
    p = counts / counts.sum().clamp_min(1)
    entropy = -(p * torch.log(p.clamp_min(1e-12))).sum()
    return (counts > 0).float().mean(), torch.exp(entropy)


def rotate_to(e, q, eps=1e-6):
    """The rotation trick: q as lambda R e, R the rotation of e onto q in the plane of both (two Householder
    reflections) and lambda = |q| / |e|, with R and lambda detached: the forward gives q, the gradient reaching e is
    lambda R (the gradient at q). e, q (M, d). Fifty et al. 2024, sec. 4.2:
        lambda R e = lambda (e - 2 r (r . e) + 2 q^ (e^ . e)),  e^ = e / |e|, q^ = q / |q|, r = (e^ + q^) / |e^ + q^|.
    The difference to q left by rounding is added back as a constant, so the forward is exactly q."""
    with torch.no_grad():
        ne, nq = e.norm(dim=1, keepdim=True).clamp_min(eps), q.norm(dim=1, keepdim=True)
        eh, qh = e / ne, q / nq.clamp_min(eps)
        r = eh + qh
        r = r / r.norm(dim=1, keepdim=True).clamp_min(eps)    # e = -q: r = 0, and the formula still gives q
        lam = nq / ne
    rotated = lam * (e - 2 * r * (r * e).sum(1, keepdim=True) + 2 * qh * (eh * e).sum(1, keepdim=True))
    return rotated + (q - rotated).detach()


@torch.no_grad()
def nearest(z, codes):
    """Index of the nearest code of each row of z (M, dim) among codes (K, dim): argmin_k |c_k|² - 2 z.c_k, over
    chunks of the codebook (memory M x CHUNK). The loop runs over the codebook, whose size is fixed, so a traced
    generator takes any number of rows; a tie goes to the lower index, as argmin."""
    best_d = best_i = None
    for s in range(0, codes.shape[0], CHUNK):
        c = codes[s:s + CHUNK]
        d_min, i_min = ((c * c).sum(1) - 2 * z @ c.t()).min(1)
        if best_d is None:
            best_d, best_i = d_min, i_min
        else:
            better = d_min < best_d
            best_d, best_i = torch.where(better, d_min, best_d), torch.where(better, i_min + s, best_i)
    return best_i


class VectorQuantizer(nn.Module):
    """A learned codebook of `k` codes of `dim` dimensions (see the module docstring)."""

    def __init__(self, k, dim, beta=0.25, l2_norm=False, ema=0.0, estimator="ste", eps=1e-5):
        super().__init__()
        if estimator not in ("ste", "rotation"):
            raise ValueError(f"estimator: ste or rotation, got {estimator!r}")
        self.k, self.dim, self.beta, self.l2_norm, self.decay, self.estimator = k, dim, beta, l2_norm, ema, estimator
        self.eps = eps
        weight = torch.randn(k, dim) if l2_norm else torch.empty(k, dim).uniform_(-1 / k, 1 / k)
        self.embedding = nn.Embedding(k, dim, _weight=weight)    # VQGAN: U(-1/K, 1/K); ViT-VQGAN: normal
        if ema:
            self.embedding.weight.requires_grad_(False)          # updated by the moving averages, not the optimiser
            self.register_buffer("ema_count", torch.ones(k))
            self.register_buffer("ema_sum", self.embedding.weight.detach().clone())

    def codebook(self):
        w = self.embedding.weight
        return F.normalize(w, dim=1) if self.l2_norm else w

    def nearest(self, z, codes):
        return nearest(z, codes)

    @torch.no_grad()
    def _ema_update(self, z, idx):
        onehot_sum = torch.zeros_like(self.ema_sum).index_add_(0, idx, z)
        count = torch.bincount(idx, minlength=self.k).to(z.dtype)
        self.ema_count.mul_(self.decay).add_(count, alpha=1 - self.decay)
        self.ema_sum.mul_(self.decay).add_(onehot_sum, alpha=1 - self.decay)
        n = self.ema_count.sum()
        smoothed = (self.ema_count + self.eps) / (n + self.k * self.eps) * n    # Laplace smoothing
        self.embedding.weight.copy_(self.ema_sum / smoothed[:, None])

    def forward(self, z):
        with torch.autocast(device_type=z.device.type, enabled=False):     # distances and losses in float32
            return self._quantize(z)

    def _quantize(self, z):
        n, d, h, w = z.shape
        flat = z.float().permute(0, 2, 3, 1).reshape(-1, d)
        if self.l2_norm:
            flat = F.normalize(flat, dim=1)
        codes = self.codebook().float()
        idx = self.nearest(flat, codes)
        q = codes[idx]
        if not self.training:                                     # prediction: the lookup alone
            return q.view(n, h, w, d).permute(0, 3, 1, 2).to(z.dtype), z.new_zeros(()), {"indices": idx.view(n, h, w)}
        if self.decay:
            self._ema_update(flat.detach(), idx)
            q = self.codebook().float()[idx]
            loss = self.beta * F.mse_loss(flat, q.detach())
        else:
            loss = F.mse_loss(q, flat.detach()) + self.beta * F.mse_loss(flat, q.detach())
        out = rotate_to(flat, q.detach()) if self.estimator == "rotation" else flat + (q - flat).detach()
        used, perplexity = usage_stats(idx, self.k)
        stats = {"indices": idx.view(n, h, w), "usage": used, "perplexity": perplexity}
        return out.view(n, h, w, d).permute(0, 3, 1, 2).to(z.dtype), loss, stats


class FSQ(nn.Module):
    """Finite scalar quantization over d = len(levels) channels (Mentzer et al. 2023, appendix A.1): channel i is
    bounded to L_i values by tanh and rounded (straight-through), then rescaled to [-1, 1]."""

    def __init__(self, levels):
        super().__init__()
        if len(levels) < 1 or min(levels) < 2:
            raise ValueError(f"fsq levels: each >= 2, got {levels}")
        self.levels = list(levels)
        self.k = math.prod(levels)
        self.dim = len(levels)
        lv = torch.tensor(levels, dtype=torch.float32)
        eps = 1e-3
        half_l = (lv - 1) * (1 - eps) / 2
        offset = torch.where(lv % 2 == 1, 0.0, 0.5)
        self.register_buffer("half_l", half_l, persistent=False)
        self.register_buffer("offset", offset, persistent=False)
        self.register_buffer("shift", torch.tan(offset / half_l), persistent=False)   # as their listing
        self.register_buffer("half_width", torch.floor(lv / 2), persistent=False)
        basis = torch.cumprod(torch.cat([torch.ones(1), lv[:-1]]), 0)
        self.register_buffer("basis", basis, persistent=False)

    def _view(self, t):
        return t.view(1, -1, 1, 1)

    def bound(self, z):
        return torch.tanh(z + self._view(self.shift)) * self._view(self.half_l) - self._view(self.offset)

    def indices(self, q):
        """Code index of each position of q (N, d, h, w) in [-1, 1] -> (N, h, w)."""
        digits = torch.round(q * self._view(self.half_width) + self._view(self.half_width))
        return (digits * self._view(self.basis)).sum(1).long()

    def forward(self, z):
        with torch.autocast(device_type=z.device.type, enabled=False):
            return self._quantize(z)

    def _quantize(self, z):
        b = self.bound(z.float())
        q = (b + (torch.round(b) - b).detach()) / self._view(self.half_width)
        if not self.training:
            return q.to(z.dtype), z.new_zeros(()), {"indices": self.indices(q.detach())}
        idx = self.indices(q.detach())
        used, perplexity = usage_stats(idx, self.k)
        return q.to(z.dtype), z.new_zeros(()), {"indices": idx, "usage": used, "perplexity": perplexity}
