"""Radial Fourier operations on image patches: an augmentation that swaps the microscope's transfer function
between studies (preprocessing.aug_otf), a loss on the shape of the power spectrum (model.loss_spectral) and one on
the complex spectrum (model.loss_complex_fourier, from branch feat/vqgan).

aug_otf and loss_spectral act through |f| alone, like the spectral refocus operator (model/refocus.py): a radial Fourier multiplier
commutes with 90° rotations and flips on a square grid, so neither breaks the D4 equivariance of the network.

aug_otf: optical transfer function swap (input only, applied to the batch on the device)
    A transmitted-light image is the specimen seen through the microscope: the condenser, the objective's aperture,
    the defocus and the camera act, to first order, as one isotropic transfer function that multiplies the image's
    Fourier amplitudes by a radial curve T(|f|). Where things are (the edges of cells, nuclei, organelles) is mostly
    in the Fourier phase. Unseen studies are mainly other microscopes, so the augmentation keeps every patch's phase
    and its own direction-dependent amplitudes, and moves its radial amplitude profile toward that of another patch
    of the batch (usually another study, under study balancing):

        log T(r) = λ (log Ā_other(r) − log Ā_self(r)),   λ ~ U(0, aug_otf) with probability aug_p, else 0

    where Ā(r) is the mean amplitude over the ring of radius r (cycles/px), interpolated between rings, clipped to
    [1/4, 4], with T(0) = 1 (the mean brightness stays). The result is real (T is even in f) and clipped to [0, 1].
    Unlike Fourier amplitude mixing (Xu et al. 2021, a domain-generalisation augmentation for natural images), only
    the radial profile moves: the transfer of another microscope, not another image's content.

loss_spectral: radial power-spectrum loss
    Regression blurs where the input is ambiguous, and SSIM drops when a prediction is smoother than its target
    even where PCC is high (LMC2 study 78). The loss compares where each image keeps its energy across scales:
    both are standardised (zero mean, unit variance: contrast and offset left to the other terms), windowed (Hann)
    and Fourier-transformed, and the log of the mean power per ring is compared, L1 over the rings, for
    0 < |f| <= spectral_fmax cycles/px (0.25: periods of 4 px and more; above that the targets are mostly
    photon noise, which the network shouldn't copy). Phase-free: it says nothing of where structures are, only how
    sharp they are.

loss_complex_fourier: normalised complex Fourier error per ring (an FRC-like term)
    |F(pred) - F(target)|^2 / (|F(pred)|^2 + |F(target)|^2) per ring of 0 < |f| <= 0.25 cycles/px (6 rings), on
    the standardised, Hann-windowed images; only the rings where the target has signal above twice its noise power
    (estimated in 0.35 <= |f| <= 0.5) count, and only target patches with variance. Unlike loss_spectral it compares
    the complex coefficients, so phase (where structures are) and amplitude (how much contrast) both count, and each
    ring weighs the same whatever its power: a prediction that is flat at a frequency where the target has structure
    costs 1 for that ring, the most it can. A blank prediction (the background alone) therefore costs the maximum on
    every informative ring, where L1 on a sparse target hardly sees it.
"""
from __future__ import annotations

import torch

_GRIDS = {}


def radius(h, w, device):
    """|f| in cycles/px on the full fft2 grid (h, w)."""
    key = (h, w, str(device))
    if key not in _GRIDS:
        fy = torch.fft.fftfreq(h, device=device)[:, None]
        fx = torch.fft.fftfreq(w, device=device)[None, :]
        _GRIDS[key] = torch.sqrt(fy ** 2 + fx ** 2)
    return _GRIDS[key]


def ring_means(values, ring, n):
    """Mean of values (M, K) over each of n rings: ring (K,) long, -1 for points left out -> (M, n)."""
    keep = ring >= 0
    v, i = values[:, keep], ring[keep]
    sums = torch.zeros(values.shape[0], n, device=values.device, dtype=values.dtype).index_add_(1, i, v)
    counts = torch.bincount(i, minlength=n).clamp(min=1).to(values.dtype)
    return sums / counts


def otf_swap(x, strength, p=0.5, rings=24, clip=4.0):
    """x (N, 1, P, P) in [0, 1] -> x with the radial amplitude profile of a share p of the patches moved toward
    another patch's of the batch (module docstring). strength: the largest λ."""
    n = x.shape[0]
    if n < 2 or strength <= 0 or p <= 0:
        return x
    dev = x.device
    xf = x.float()
    h, w = xf.shape[-2:]
    r = radius(h, w, dev)
    rmax = float(r.max())
    pos = (r / rmax * rings).flatten()
    ring = pos.long().clamp(max=rings - 1)
    spec = torch.fft.fft2(xf)
    amp = spec.abs().flatten(-2).flatten(0, 1)                                  # (N, K)
    log_ring = torch.log(ring_means(amp, ring, rings) + 1e-6)                  # (N, rings)
    shift = int(torch.randint(1, n, (1,)))
    other = torch.roll(torch.arange(n, device=dev), shift)                      # each patch's partner
    lam = torch.rand(n, device=dev) * strength
    lam = torch.where(torch.rand(n, device=dev) < p, lam, torch.zeros_like(lam))
    bound = float(torch.log(torch.tensor(clip)))
    log_t = (lam[:, None] * (log_ring[other] - log_ring)).clamp(-bound, bound)
    c = (pos - 0.5).clamp(0, rings - 1)                                         # between ring centres
    lo = c.floor().long()
    hi = (lo + 1).clamp(max=rings - 1)
    frac = c - lo
    t = torch.exp(log_t[:, lo] * (1 - frac) + log_t[:, hi] * frac)              # (N, K)
    t[:, r.flatten() == 0] = 1.0                                                # the mean stays
    out = torch.fft.ifft2(spec * t.view(n, 1, h, w)).real
    return out.clamp(0, 1).to(x.dtype)


def hann2d(h, w, device):
    return torch.hann_window(h, periodic=False, device=device)[:, None] * torch.hann_window(w, periodic=False,
                                                                                            device=device)[None, :]


def log_power_rings(a, fmax=0.25, rings=16):
    """Log of the mean power per ring, 0 < |f| <= fmax, of standardised and windowed images a (M, P, P) -> (M, rings)."""
    h, w = a.shape[-2:]
    a = a - a.mean((1, 2), keepdim=True)
    a = a / (a.std((1, 2), keepdim=True) + 1e-6)
    spec = torch.fft.fft2(a * hann2d(h, w, a.device))
    power = (spec.real ** 2 + spec.imag ** 2).flatten(1)
    r = radius(h, w, a.device).flatten()
    inside = (r > 0) & (r <= fmax)
    ring = ((r / fmax * rings).ceil().long() - 1).clamp(0, rings - 1).masked_fill(~inside, -1)
    return torch.log(ring_means(power, ring, rings) + 1e-8)


def spectral_loss(fake, real, fmax=0.25, rings=16):
    """Mean over the image pairs (M, P, P) of the L1 distance between their log power rings."""
    return (log_power_rings(fake, fmax, rings) - log_power_rings(real, fmax, rings)).abs().mean()


def complex_fourier_loss(fake, real):
    """Squared complex error / joint energy per ring, averaged over informative target patches.

    Six bands up to 0.25 cycles/pixel cover periods of four pixels and longer. Use the
    target's outer annulus as a local noise-power estimate. All selection is target-only.
    """
    h, w = real.shape[-2:]
    r = radius(h, w, real.device).flatten()
    rings = (r * 24).ceil().long() - 1
    rings = rings.masked_fill((r <= 0) | (r > 0.25), -1)
    window = hann2d(h, w, real.device)

    def spectrum(image):
        centered = image.float() - image.float().mean((-2, -1), keepdim=True)
        scale = centered.square().mean((-2, -1), keepdim=True).clamp_min(1e-4).sqrt()
        return torch.fft.fft2(window * (centered / scale), norm="ortho").flatten(1)

    pred, target = spectrum(fake), spectrum(real)
    target_power = target.abs().square()
    target_energy = ring_means(target_power, rings, 6)
    noise = target_power[:, (r >= 0.35) & (r <= 0.5)].mean(1, keepdim=True)
    valid = (target_energy > (2 * noise).clamp_min(1e-6)) & (real.float().var((-2, -1), unbiased=False)[:, None] > 1e-4)
    error = ring_means((pred - target).abs().square(), rings, 6)
    energy = ring_means(pred.abs().square(), rings, 6) + target_energy
    counts = valid.sum(1)
    per_patch = (valid * (error / energy.clamp_min(1e-6))).sum(1) / counts.clamp_min(1)
    return per_patch.sum() / (counts > 0).sum().clamp_min(1)
