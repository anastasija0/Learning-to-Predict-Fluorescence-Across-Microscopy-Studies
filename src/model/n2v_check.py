"""Is our Noise2Void (model/denoise.py, preprocessing.target_denoise n2v) right? Checks of the very functions training
uses (blind_spots, fit_n2v, SmallUNet), with and without a ground truth.

    python -m model.n2v_check --synthetic                          # ground truth known: PSNR against the clean image
    python -m model.n2v_check --tiff a.ome.tiff b.ome.tiff ...     # real fluorescence targets (no ground truth)
    python -m model.n2v_check --synthetic --steps 400 --quick      # a fast smoke run

What it measures, for each denoiser (identity, Gaussian blurs, N2V with the residual network the runs use, N2V with
N2V's own non-residual network):

  psnr       synthetic only: PSNR (dB) of the denoised image against the clean one, both in the training
             normalisation (percentiles 1 / 99.8 of the noisy image, clipped to [0, 1]).
  jinv_mse   real images: the self-supervised, J-invariant loss (Batson & Royer 2019, Noise2Self): the mean squared
             difference between the noisy value of a pixel and the denoiser's estimate of it from an input where that
             pixel was hidden (N2V's blind spots; a Gaussian whose centre weight is zeroed, "donut"). For a J-invariant
             estimator f, E[(f(y)_i - y_i)^2] = E[(f(y)_i - s_i)^2] + sigma^2: with pixel-independent zero-mean noise
             it ranks denoisers by their true MSE, without a clean image. Held-out part of each image only.
  center     d out_i / d in_i at inference (autograd, pixels 48 px apart so that they don't interact): how much of a
             pixel's own value, its noise included, the denoiser passes through. A blind-spot network is trained to
             predict a pixel without it; at inference it does see it (N2V's masking approximation). Gaussian sigma 1:
             0.16; identity: 1.
  checker    power at the Nyquist frequencies (checkerboard, the N2V artefact N2V2 addresses; Hoeck et al. 2022) of
             the output relative to the reference image's (clean, or the noisy input): 1 = none added.
  resid_ac   real images: lag-1 autocorrelation of the removed part (noisy - denoised): ~0 if only white noise was
             removed, > 0 if structure was removed with it.

Two noise models in --synthetic: pixel-independent Poisson-Gaussian noise (what N2V assumes and what raw camera
targets have) and the same noise after a 2x bilinear upsampling (what preprocessing.aug_scale's zoom or
pixel_size_um's resampling do to a target BEFORE the denoiser sees it): neighbouring pixels then share noise and a
blind spot no longer hides it.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import denoise as dn


# ============================================================================ synthetic fluorescence images
def synthetic_clean(size, rng):
    """A fluorescence-like clean image (size, size) in about [0, 1]: a dim uneven background, nuclei (smooth-edged
    ellipses with texture), filaments (curves 1-2 px wide) and puncta."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = 0.04 + 0.02 * (xx / size) + 0.02 * (yy / size)
    for _ in range(rng.integers(2, 5)):                                   # nuclei
        cy, cx = rng.uniform(0, size, 2)
        a, b = rng.uniform(size * 0.06, size * 0.14, 2)
        th = rng.uniform(0, np.pi)
        u = ((xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)) / a
        v = (-(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)) / b
        r = np.sqrt(u ** 2 + v ** 2)
        tex = _smooth_noise(size, 3.0, rng)
        img += rng.uniform(0.4, 0.8) * (1 / (1 + np.exp((r - 1) * 12))) * (0.8 + 0.4 * tex)
    for _ in range(rng.integers(15, 30)):                                 # filaments / mitochondria
        p = rng.uniform(0, size, 2)
        ang = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.2, 0.6)
        width = rng.uniform(0.8, 1.6)
        pts = []
        for _ in range(int(rng.integers(20, 80))):
            ang += rng.normal(0, 0.25)
            p = p + np.array([np.sin(ang), np.cos(ang)])
            pts.append(p.copy())
        pts = np.asarray(pts)
        m = np.zeros((size, size), np.float32)
        iy, ix = np.clip(pts[:, 0].astype(int), 0, size - 1), np.clip(pts[:, 1].astype(int), 0, size - 1)
        m[iy, ix] = 1
        img += amp * _gauss(m, width) * (2 * np.pi * width ** 2) ** 0.5 * 0.9
    for _ in range(rng.integers(20, 60)):                                 # puncta
        m = np.zeros((size, size), np.float32)
        m[rng.integers(size), rng.integers(size)] = 1
        s = rng.uniform(0.8, 1.6)
        img += rng.uniform(0.2, 0.7) * _gauss(m, s) * 2 * np.pi * s ** 2
    return img.astype(np.float32)


def _gauss(a, sigma):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, sigma, mode="reflect")


def _smooth_noise(size, sigma, rng):
    n = _gauss(rng.normal(size=(size, size)).astype(np.float32), sigma)
    return (n - n.min()) / (n.max() - n.min() + 1e-8)


def noisy_version(clean, photons, read, rng, upsample=1):
    """(noisy, clean) in the training normalisation (percentiles 1 / 99.8 of the noisy image, clipped): Poisson noise
    of `photons` per unit intensity and Gaussian read noise of std `read`. upsample > 1: the image is made at
    1/upsample of the size and bilinearly upsampled after the noise (as a resampled target)."""
    if upsample > 1:
        c = torch.from_numpy(clean)[None, None]
        small = F.interpolate(c, scale_factor=1 / upsample, mode="area")[0, 0].numpy()
        y = rng.poisson(np.clip(small, 0, None) * photons) / photons + rng.normal(0, read, small.shape)
        up = lambda a: F.interpolate(torch.from_numpy(np.asarray(a, np.float32))[None, None], size=clean.shape,
                                     mode="bilinear", align_corners=False)[0, 0].numpy()
        y, clean = up(y), up(small)
    else:
        y = rng.poisson(np.clip(clean, 0, None) * photons) / photons + rng.normal(0, read, clean.shape)
    lo, hi = np.percentile(y, [1, 99.8])
    norm = lambda a: np.clip((a - lo) / (hi - lo), 0, 1).astype(np.float32)
    return norm(y), norm(clean)


# ============================================================================ training data for fit_n2v
class Crops:
    """An endless iterable of fit_n2v batches (x, y (B, 1, 1, P, P), mask (B, 1)) of random P px crops of images."""

    def __init__(self, images, patch, batch, seed=0, region=None):
        self.images, self.P, self.B = images, patch, batch
        self.rng = np.random.default_rng(seed)
        self.region = region                              # (x0, x1) fraction of the width to draw from

    def __iter__(self):
        while True:
            ys = []
            for _ in range(self.B):
                img = self.images[self.rng.integers(len(self.images))]
                H, W = img.shape
                x0, x1 = (0, W) if self.region is None else (int(self.region[0] * W), int(self.region[1] * W))
                oy = self.rng.integers(0, H - self.P + 1)
                ox = self.rng.integers(x0, max(x0 + 1, x1 - self.P + 1))
                c = img[oy:oy + self.P, ox:ox + self.P]
                k = int(self.rng.integers(4))
                c = np.rot90(c, k)
                if self.rng.random() < 0.5:
                    c = c[:, ::-1]
                ys.append(np.ascontiguousarray(c))
            y = torch.from_numpy(np.stack(ys))[:, None, None]
            yield torch.zeros(1), y, torch.ones(self.B, 1)


# ============================================================================ denoisers and measurements
@torch.no_grad()
def apply_net(net, img):
    P = img.shape
    pad = [(-s) % 4 for s in P]
    t = torch.from_numpy(img)[None, None]
    if any(pad):
        t = F.pad(t, (0, pad[1], 0, pad[0]), mode="reflect")
    net.eval()
    return net(t)[0, 0, :P[0], :P[1]].clamp(0, 1).numpy()


def gaussian(img, sigma, donut=False):
    """Gaussian blur; donut: with the centre weight set to 0 (renormalised), a J-invariant smoother."""
    r = max(1, int(math.ceil(3 * sigma)))
    t = np.arange(-r, r + 1)
    g = np.exp(-0.5 * (t / sigma) ** 2)
    k = np.outer(g, g)
    if donut:
        k[r, r] = 0
    k = k / k.sum()
    from scipy.ndimage import convolve
    return convolve(img, k.astype(np.float32), mode="reflect")


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 10 * math.log10(1.0 / max(mse, 1e-12))


def center_sensitivity(fn, img, spacing=48, crop=256):
    """Mean d out_i / d in_i over pixels `spacing` apart of up to 4 crops of img (fn: a torch function (1, 1, H, W)
    -> same)."""
    H, W = img.shape
    vals = []
    for oy, ox in ((0, 0), (0, max(0, W - crop)), (max(0, H - crop), 0), (max(0, H - crop), max(0, W - crop))):
        c = torch.from_numpy(np.ascontiguousarray(img[oy:oy + crop, ox:ox + crop]))[None, None].clone()
        c.requires_grad_(True)
        out = fn(c)
        ys = torch.arange(spacing // 2, c.shape[-2] - 8, spacing)
        xs = torch.arange(spacing // 2, c.shape[-1] - 8, spacing)
        sel = out[0, 0][ys[:, None], xs[None, :]]
        g, = torch.autograd.grad(sel.sum(), c)
        vals.append(g[0, 0][ys[:, None], xs[None, :]].flatten())
    return float(torch.cat(vals).mean())


def net_fn(net):
    def fn(t):
        pad = [(-s) % 4 for s in t.shape[-2:]]
        h, w = t.shape[-2:]
        u = F.pad(t, (0, pad[1], 0, pad[0]), mode="reflect") if any(pad) else t
        net.eval()
        return net(u)[..., :h, :w]
    return fn


def gauss_fn(sigma):
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (g[:, None] * g[None, :])
    k = (k / k.sum())[None, None]
    return lambda x: F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), k)


def checkerboard(out, ref):
    """Nyquist power of out (the 3 checkerboard frequencies) relative to the mean power of the outer ring, divided by
    the same for ref: > 1 = the denoiser added a checkerboard."""
    def ratio(a):
        a = a - a.mean()
        p = np.abs(np.fft.fft2(a)) ** 2
        H, W = a.shape
        fy, fx = np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None, :]
        r = np.sqrt(fy ** 2 + fx ** 2)
        ring = p[(r > 0.35) & (r < 0.45)].mean()
        ny = [(H // 2, 0), (0, W // 2), (H // 2, W // 2)]
        return np.mean([p[i, j] for i, j in ny]) / max(ring, 1e-12)
    return ratio(out) / max(ratio(ref), 1e-12)


def resid_autocorr(noisy, den):
    r = (noisy - den).astype(np.float64)
    r -= r.mean()
    a = (r[:, 1:] * r[:, :-1]).mean() + (r[1:] * r[:-1]).mean()
    return float(a / 2 / max((r * r).mean(), 1e-12))


def jinv_net(net, img, x0, repeats, rng, fraction=dn.N2V_FRACTION, radius=dn.N2V_RADIUS):
    """J-invariant MSE of the network on columns x0: of img: blind spots in the input (as in training), the squared
    error at the masked pixels against the noisy values."""
    t = torch.from_numpy(np.ascontiguousarray(img[:, x0:]))[None, None]
    H, W = t.shape[-2:]
    t = t[..., :H - H % 4, :W - W % 4]
    g = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
    se, n = 0.0, 0
    net.eval()
    with torch.no_grad():
        for _ in range(repeats):
            inp, masked = dn.blind_spots(t, torch.ones(1, 1, dtype=torch.bool), fraction, radius, generator=g)
            out = net(inp).clamp(0, 1)
            se += float(((out - t) ** 2)[masked].sum())
            n += int(masked.sum())
    return se / max(n, 1)


def jinv_gauss(img, x0, sigma):
    """J-invariant MSE of a donut Gaussian on columns x0: (computed on the whole image, scored on the held-out part)."""
    d = gaussian(img, sigma, donut=True)
    return float(np.mean((d[:, x0:] - img[:, x0:]) ** 2))


# ============================================================================ the checks
def train(images, args, residual, seed, region=None):
    torch.manual_seed(seed)
    batches = Crops(images, args.crop, args.batch, seed, region)
    t0 = time.time()
    net = dn.fit_n2v(batches, 1, args.steps, torch.device(args.device), log=lambda *a: None, amp=False,
                     crop=args.crop, crops=1, residual=residual)
    return net, time.time() - t0


def run_synthetic(args, log):
    rng = np.random.default_rng(args.seed)
    S = args.size
    results = {}
    for noise_name, up in (("independent", 1), ("upsampled_2x", 2)):
        cleans = [synthetic_clean(S, rng) for _ in range(args.images)]
        pairs = [noisy_version(c, args.photons, args.read, rng, up) for c in cleans]
        train_imgs = [p[0] for p in pairs[:-2]]
        test = pairs[-2:]
        rows = {}
        noisy_psnr = np.mean([psnr(n, c) for n, c in test])
        rows["identity"] = dict(psnr=noisy_psnr, center=1.0, checker=float(np.mean([checkerboard(n, c) for n, c in test])))
        best = None
        for s in (0.5, 0.75, 1.0, 1.5, 2.0):
            p = float(np.mean([psnr(gaussian(n, s), c) for n, c in test]))
            rows[f"gaussian_{s:g}"] = dict(psnr=p, center=center_sensitivity(gauss_fn(s), test[0][0]),
                                           checker=float(np.mean([checkerboard(gaussian(n, s), c) for n, c in test])))
            best = max(best or -1, p)
        for name, residual in (("n2v_residual (ours)", True), ("n2v_plain (N2V config)", False)):
            net, secs = train(train_imgs, args, residual, args.seed)
            outs = [apply_net(net, n) for n, _ in test]
            rows[name] = dict(psnr=float(np.mean([psnr(o, c) for o, (_, c) in zip(outs, test)])),
                              center=center_sensitivity(net_fn(net), test[0][0]),
                              checker=float(np.mean([checkerboard(o, c) for o, (_, c) in zip(outs, test)])),
                              seconds=round(secs))
        results[noise_name] = rows
        log(f"\n== synthetic, {noise_name} noise (photons {args.photons:g}, read {args.read:g}; "
            f"{args.images - 2} training images of {S} px, 2 test images)")
        log(f"   {'denoiser':<26}{'PSNR dB':>9}{'gain':>7}{'centre':>9}{'checker':>9}")
        for k, v in rows.items():
            log(f"   {k:<26}{v['psnr']:9.2f}{v['psnr'] - noisy_psnr:7.2f}{v['center']:9.3f}{v['checker']:9.2f}")
    return results


def run_tiff(args, log):
    from preprocessing.images import percentile_norm, read_2d
    imgs = []
    for p in args.tiff:
        a = percentile_norm(read_2d(p))
        imgs.append((p.replace("\\", "/").split("/")[-1], a))
    x0s = [int(a.shape[1] * 0.75) for _, a in imgs]
    rng = np.random.default_rng(args.seed)
    results = {}
    nets = {}
    for name, residual in (("n2v_residual (ours)", True), ("n2v_plain (N2V config)", False)):
        nets[name], secs = train([a for _, a in imgs], args, residual, args.seed, region=(0.0, 0.75))
        log(f"trained {name} on the left 3/4 of {len(imgs)} images: {secs:.0f}s")
    for fname, a in imgs:
        x0 = int(a.shape[1] * 0.75)
        rows = {}
        for s in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            d = gaussian(a, s)
            rows[f"gaussian_{s:g}"] = dict(jinv=jinv_gauss(a, x0, s), center=center_sensitivity(gauss_fn(s), a),
                                           checker=checkerboard(d[:, x0:], a[:, x0:]),
                                           resid_ac=resid_autocorr(a[:, x0:], d[:, x0:]))
        for name, net in nets.items():
            d = apply_net(net, a)
            rows[name] = dict(jinv=jinv_net(net, a, x0, args.repeats, rng), center=center_sensitivity(net_fn(net), a),
                              checker=checkerboard(d[:, x0:], a[:, x0:]), resid_ac=resid_autocorr(a[:, x0:], d[:, x0:]))
        results[fname] = rows
        best_g = min(v["jinv"] for k, v in rows.items() if k.startswith("gaussian"))
        log(f"\n== {fname} {a.shape}: held-out right quarter")
        log(f"   {'denoiser':<26}{'J-inv MSE':>11}{'vs best gauss':>15}{'centre':>9}{'checker':>9}{'resid AC':>10}")
        for k, v in rows.items():
            log(f"   {k:<26}{v['jinv']:11.3e}{100 * (v['jinv'] / best_g - 1):14.1f}%{v['center']:9.3f}"
                f"{v['checker']:9.2f}{v['resid_ac']:10.3f}")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tiff", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=1500, help="N2V training steps (runs: n2v_steps 2000)")
    ap.add_argument("--crop", type=int, default=64, help="training crop side (runs: 128)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=256, help="synthetic image side")
    ap.add_argument("--images", type=int, default=10, help="synthetic images (the last 2 are the test set)")
    ap.add_argument("--photons", type=float, default=30.0, help="synthetic: photons per unit of clean intensity")
    ap.add_argument("--read", type=float, default=0.02, help="synthetic: read noise std (clean intensity units)")
    ap.add_argument("--repeats", type=int, default=20, help="real images: maskings for the J-invariant MSE")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", default="", help="write the results here")
    ap.add_argument("--quick", action="store_true", help="smaller everything (a smoke run)")
    args = ap.parse_args(argv)
    if args.quick:
        args.steps, args.images, args.size, args.repeats = min(args.steps, 200), 4, 128, 3
    if not args.synthetic and not args.tiff:
        ap.error("--synthetic and/or --tiff files")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = {}
    if args.synthetic:
        out["synthetic"] = run_synthetic(args, print)
    if args.tiff:
        out["tiff"] = run_tiff(args, print)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, default=float)        # numpy scalars
    return out


if __name__ == "__main__":
    main()
