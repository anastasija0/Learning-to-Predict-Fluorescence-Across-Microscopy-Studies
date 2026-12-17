"""Denoising the training TARGETS (preprocessing.target_denoise), on the GPU, before the losses see them.

A fluorescence target is the organelle plus shot and read noise. The generator can't predict the noise (it is not in
the transmitted light), so with L1 / L2 alone the noise only adds variance to the gradients (Noise2Noise: the
optimum is the same). The SSIM and Pearson terms of the loss are not linear in the target, though: against a noisy
target a smooth prediction is penalised, and the SSIM that training costs is lost. In pix2pix, the discriminator
can also tell real pairs from generated ones by their noise alone, and pushes the generator to paint noise.
Training on denoised targets removes both; validation, early stopping and the evaluation still score the RAW
targets, as the organisers do.

  n2v              Noise2Void (Krull, Buchholz & Jug, CVPR 2019): a small U-Net trained self-supervised on the run's
                   own training targets (no clean images needed), at the start of the run, n2v_steps batches of
                   the training loader (blind spots: ~0.2% of the pixels of each present channel replaced by a
                   random neighbour within +-2 px, MSE on those pixels only). Saved as <run>/target_denoiser.pt and
                   reloaded on --resume. One network for the four organelles (C in, C out): another organelle's
                   channel at the same pixel is another image, with noise of its own, so it gives structure, not the
                   masked pixel's noise. Only the channels a patch has are trained on and replaced.
  gaussian:<sigma> a Gaussian blur of sigma px: the cheap control (what N2V should beat).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

N2V_FRACTION = 0.002                                      # share of the pixels masked per channel (N2V: 0.198%)
N2V_RADIUS = 2                                            # the replacing neighbour: within +-2 px (5 x 5), not itself
N2V_CROP = 128                                            # training crops of the patches (side, px)
N2V_CROPS = 2                                             # crops per patch
N2V_LR = 4e-4
N2V_WIDTH = 32
FILE = "target_denoiser.pt"


# ============================================================================ the network
def _block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.1, True),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.1, True))


class SmallUNet(nn.Module):
    """A 3-level U-Net (C in, C out). residual: the output is the input plus a correction (the network of the runs
    so far); False: the output alone, as N2V's own configuration (n2v's N2VConfig: unet_residual False). The weights
    are the same either way. Sizes divisible by 4."""

    def __init__(self, channels, width=N2V_WIDTH, residual=True):
        super().__init__()
        w = width
        self.residual = bool(residual)
        self.e1, self.e2, self.e3 = _block(channels, w), _block(w, 2 * w), _block(2 * w, 4 * w)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2), _block(4 * w, 2 * w)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2), _block(2 * w, w)
        self.out = nn.Conv2d(w, channels, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return x + self.out(d1) if self.residual else self.out(d1)


# ============================================================================ Noise2Void
def blind_spots(y, present, fraction=N2V_FRACTION, radius=N2V_RADIUS, generator=None):
    """(the network's input, the masked pixels) for targets y (N, C, H, W): each present channel's pixel is masked
    with probability `fraction` and replaced by the value of a random other pixel within +-radius (clamped at the
    border; where clamping would land on the pixel itself, the opposite offset); present (N, C) bool."""
    N, C, H, W = y.shape
    dev = y.device
    masked = (torch.rand(y.shape, device=dev, generator=generator) < fraction) & present[:, :, None, None]
    k = 2 * radius + 1
    pick = torch.randint(0, k * k - 1, y.shape, device=dev, generator=generator)
    pick = pick + (pick >= (k * k) // 2).long()            # skip the centre
    dy, dx = pick // k - radius, pick % k - radius
    i = torch.arange(H, device=dev).view(1, 1, H, 1)
    j = torch.arange(W, device=dev).view(1, 1, 1, W)
    rows, cols = (i + dy).clamp(0, H - 1), (j + dx).clamp(0, W - 1)
    itself = (rows == i) & (cols == j)                    # at the border: the other side instead
    rows = torch.where(itself, (i - dy).clamp(0, H - 1), rows)
    cols = torch.where(itself, (j - dx).clamp(0, W - 1), cols)
    neighbour = y.flatten(2).gather(2, (rows * W + cols).flatten(2)).view_as(y)
    return torch.where(masked, neighbour, y), masked


def _crops(y, present, size, n, generator=None):
    """n random size x size crops of every patch of y (N, C, P, P): (N * n, C, size, size) and their present."""
    N, C, P, _ = y.shape
    size = min(size, P - P % 4)
    out = []
    for _ in range(n):
        oy, ox = (int(v) for v in torch.randint(0, P - size + 1, (2,), generator=generator))
        out.append(y[:, :, oy:oy + size, ox:ox + size])
    return torch.cat(out), present.repeat(n, 1)


def fit_n2v(batches, channels, steps, device, log=print, amp=True, fraction=N2V_FRACTION, *, crop=N2V_CROP,
            crops=N2V_CROPS, radius=N2V_RADIUS, residual=True, width=N2V_WIDTH, lr=N2V_LR):
    """A SmallUNet trained by Noise2Void on the targets of `batches` (an iterable of training batches (x, y,
    mask, ...) that is iterated again when it ends), `steps` optimiser steps. The keyword arguments are the
    constants above unless given (model/n2v_check.py varies them)."""
    net = SmallUNet(channels, width, residual).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    net.train()
    t0, step, total, n = time.time(), 0, 0.0, 0
    while step < steps:
        got = False
        for batch in batches:
            got = True
            if isinstance(batch, dict):
                y, m = batch["y"], batch["mask"]
            else:
                _, y, m, *_ = batch
            k = y.shape[1]
            y = y.flatten(0, 1).to(device, non_blocking=True)
            present = m.repeat_interleave(k, 0).to(device).bool()
            y, present = _crops(y, present, crop, crops)
            inp, masked = blind_spots(y, present, fraction, radius)
            if not bool(masked.any()):
                continue
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = net(inp)
            loss = ((out.float() - y) ** 2)[masked].mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            total, n = total + loss.item(), n + 1
            if step % 200 == 0 or step == steps:
                log(f"  n2v step {step}/{steps}  loss {total / n:.5f}  {time.time() - t0:.0f}s")
                total, n = 0.0, 0
            if step >= steps:
                break
        if not got:
            raise SystemExit("target_denoise n2v: the training loader gave no batch")
    net.eval()
    return net


# ============================================================================ what the training step applies
class TargetDenoiser:
    """Callable on targets y01 (N, C, P, P) in [0, 1] on the device and their mask (N, C) (or None: all present):
    the denoised targets, the absent channels left as they are (zeros)."""

    def __init__(self, kind, net=None, sigma=0.0):
        self.kind, self.net, self.sigma = kind, net, float(sigma)

    def describe(self):
        return "Noise2Void" if self.kind == "n2v" else f"Gaussian sigma {self.sigma:g} px"

    @torch.no_grad()
    def __call__(self, y01, mask=None):
        if self.kind == "n2v":
            P = y01.shape[-1]
            pad = (-P) % 4
            y = F.pad(y01.float(), (0, pad, 0, pad), mode="reflect") if pad else y01.float()
            self.net.eval()
            d = self.net(y)[..., :P, :P]
        else:
            d = gaussian_blur(y01.float(), self.sigma)
        d = d.clamp(0, 1).to(y01.dtype)
        if mask is None:
            return d
        keep = mask.to(y01.device).bool()[:, :, None, None]
        return torch.where(keep, d, y01)


def gaussian_blur(y, sigma):
    """Separable Gaussian blur (reflect padding) of every channel of y (N, C, H, W)."""
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, device=y.device, dtype=y.dtype)
    g = torch.exp(-0.5 * (t / sigma) ** 2)
    g = g / g.sum()
    C = y.shape[1]
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)


def build(cfg, run_dir, batches, device, log=print):
    """The TargetDenoiser of a config (None without preprocessing.target_denoise): gaussian at once; n2v loaded
    from <run_dir>/target_denoiser.pt, else trained on `batches` (a callable giving the training batches) and saved
    there."""
    kind = str(getattr(cfg, "target_denoise", "") or "")
    if not kind:
        return None
    if kind.startswith("gaussian:"):
        d = TargetDenoiser("gaussian", sigma=float(kind.split(":", 1)[1]))
        log(f"training targets denoised: {d.describe()} (validation and evaluation: the raw targets)")
        return d
    channels = len(cfg.organelles)
    path = Path(run_dir) / FILE
    resampled = [name for name in ("pixel_size_um", "aug_scale") if float(getattr(cfg, name, 0) or 0) > 0]
    if resampled:   # python -m model.n2v_check --synthetic: on 2x upsampled noise N2V gains 0 dB, a Gaussian +3.9 dB
        log(f"  warning: Noise2Void on patches resampled by {' and '.join(resampled)}: interpolation makes the noise "
            "of neighbouring pixels correlated, which Noise2Void assumes it isn't, so it keeps part of the noise "
            "as signal (target_denoise gaussian:1.0 doesn't depend on it)")
    net = SmallUNet(channels).to(device)
    if path.exists():
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        log(f"training targets denoised: Noise2Void from {path}")
    else:
        log(f"training targets denoised: Noise2Void, trained first on the training targets ({cfg.n2v_steps} steps "
            f"of {N2V_CROPS} x {N2V_CROP} px crops per patch)")
        net = fit_n2v(batches(), channels, int(cfg.n2v_steps), device, log, bool(cfg.amp))
        tmp = path.with_name(f".{path.name}.tmp")
        torch.save(net.state_dict(), tmp)
        tmp.replace(path)
        log(f"  saved {path}")
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return TargetDenoiser("n2v", net=net)
