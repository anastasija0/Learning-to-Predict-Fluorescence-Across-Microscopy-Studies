"""Which reconstruction loss tells "the organelles are missing" from "the organelles are blurred"? A training-free check
on real fluorescence targets: degraded copies of each target are scored by every loss term of model/losses.py (as
training computes them: [-1, 1] patches of the training normalisation) and by the challenge's metrics.

    python -m model.loss_check --tiff a_Nucleus.ome.tiff b_Mitochondria.ome.tiff ... [--crops 6 --size 256]

Degradations of a target patch t (b = its background level, the median of Otsu's background class):
    denoised      Gaussian sigma 1 px: what a perfect network could predict (the noise isn't predictable)
    blur_4        Gaussian sigma 4 px: in place, fine detail lost
    haze_16       Gaussian sigma 16 px: a cloud where the cell is (our mitochondria predictions)
    dim_50        every object at half its contrast above b
    shift_4       moved by 4 px (the right shapes in the wrong place)
    missing_half  half of the objects (connected components of the Otsu mask, every other one by area) set to b
    background    b everywhere: no organelle at all ("predict the black background")
For each loss, `penalty` = loss(degradation) / loss(background): the share of the "nothing predicted" penalty that a
degradation costs. A loss that pushes the network to draw the organelles rather than the background must give
missing_half a large share and blur_4 / dim_50 a small one: it then prefers drawing an uncertain object (blurred,
dim) to leaving it out. A loss under which blur_4 or haze_16 costs as much as background has no reason to prefer
them. The challenge's SSIM is shown the same way (as 1 - SSIM): what the leaderboard pays for each mistake.

Second check (uncertain()): a network that cannot tell from the transmitted light exactly where, or whether, an
organelle is converges to the prediction minimising the loss's EXPECTED value over the plausible targets. Which of
background / per-pixel median (L1's) / mean (L2's blur) / sharp (draw the organelle) each loss picks there is what it
will draw where the network is unsure: a loss that picks background is the "black background, no organelle" failure.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, label

from model import losses
from model.spectral import complex_fourier_loss, spectral_loss
from validation import metrics

VARIANTS = ("denoised", "blur_4", "haze_16", "dim_50", "shift_4", "missing_half", "background")


def degrade(t, rng):
    """{name: degraded copy} of a target patch t (P, P) in [0, 1]."""
    from skimage.filters import threshold_otsu
    fg = t > threshold_otsu(t)
    b = float(np.median(t[~fg]))
    out = {"denoised": gaussian_filter(t, 1.0), "blur_4": gaussian_filter(t, 4.0), "haze_16": gaussian_filter(t, 16.0),
           "dim_50": np.where(fg, b + 0.5 * (t - b), t), "shift_4": np.roll(t, 4, axis=1)}
    objects, n = label(fg)
    sizes = np.bincount(objects.ravel())[1:]
    drop = np.argsort(sizes)[::-1][::2] + 1                # every other object, by area
    miss = t.copy()
    grow = gaussian_filter(np.isin(objects, drop).astype(np.float32), 2.0) > 0.05   # with their halo
    miss[grow] = b
    out["missing_half"] = miss
    out["background"] = np.full_like(t, b)
    return {k: np.clip(v, 0, 1).astype(np.float32) for k, v in out.items()}


def loss_terms(f01, r01):
    """{term: value} of every candidate term for one pair of [0, 1] patches (P, P), as training computes them."""
    f, r = torch.from_numpy(f01)[None] * 2 - 1, torch.from_numpy(r01)[None] * 2 - 1
    fg, _ = losses.otsu((r + 1) / 2)
    w = 1 + 4 * fg.float()
    out = {"L1": float((f - r).abs().mean()), "L2": float(((f - r) ** 2).mean()),
           "L1 fg x5": float((w * (f - r).abs()).sum() / w.sum()),
           "1-SSIM": float(1 - losses.ssim((f + 1) / 2, (r + 1) / 2)),
           "1-MS-SSIM": float(1 - losses.ms_ssim((f + 1) / 2, (r + 1) / 2)),
           "1-PCC": float(1 - losses.pcc(f, r)), "gradient": float(losses.gradient_difference(f, r)),
           "spectral": float(spectral_loss(f, r)), "complex Fourier": float(complex_fourier_loss(f, r))}
    r01t = (r + 1) / 2
    if bool(losses.informative(r01t, fg).all()):
        c, s = losses.dice_threshold(r01t, fg)
        p = torch.sigmoid(((f + 1) / 2 - c[:, None, None]) / (0.125 * s[:, None, None]))
        out["Dice"] = float(losses.soft_dice(p, (r01t > c[:, None, None]).float()))
    else:
        out["Dice"] = float("nan")
    return out


COMBOS = {   # the reference loss and candidate additions (weights as in the configs of configs/lmc2/)
    "L1+SSIM+PCC (loss.yaml)": {"L1": 1, "1-SSIM": 1, "1-PCC": 1},
    "+ fg x5 on L1": {"L1 fg x5": 1, "1-SSIM": 1, "1-PCC": 1},
    "+ 0.5 Dice": {"L1": 1, "1-SSIM": 1, "1-PCC": 1, "Dice": 0.5},
    "+ fg x5 + 0.5 Dice": {"L1 fg x5": 1, "1-SSIM": 1, "1-PCC": 1, "Dice": 0.5},
    "+ 0.1 complex Fourier": {"L1": 1, "1-SSIM": 1, "1-PCC": 1, "complex Fourier": 0.1},
    "+ 0.5 complex Fourier": {"L1": 1, "1-SSIM": 1, "1-PCC": 1, "complex Fourier": 0.5},
    "MS-SSIM+L1 (0.84/0.16) + PCC": {"L1": 0.16, "1-MS-SSIM": 0.84, "1-PCC": 1},
    "L1+MS-SSIM+PCC (msssim.yaml)": {"L1": 1, "1-MS-SSIM": 1, "1-PCC": 1},
    "+ fg x5 + 0.5 Dice + 0.1 cF": {"L1 fg x5": 1, "1-SSIM": 1, "1-PCC": 1, "Dice": 0.5, "complex Fourier": 0.1},
}


CANDIDATES = ("background", "median", "mean", "sharp")


def uncertain(t, rng, k=9, shift=6, keep=0.4):
    """{scenario: (truths (k, P, P), {candidate: prediction})}: what a network that cannot tell where (position:
    the target moved by up to +-shift px) or whether (presence: each object kept with probability keep) an organelle
    is may predict. The minimiser of a loss's EXPECTED value over the truths is what training converges to:
    median = L1's (per pixel), mean = L2's (blur / dim), sharp = committing to the target itself (all objects, in
    place), background = nothing."""
    from skimage.filters import threshold_otsu
    fg = t > threshold_otsu(t)
    b = float(np.median(t[~fg]))
    pos = np.stack([np.roll(t, tuple(rng.integers(-shift, shift + 1, size=2)), axis=(0, 1)) for _ in range(k)])
    objects, n = label(gaussian_filter(fg.astype(np.float32), 2.0) > 0.05)
    pres = []
    for _ in range(k):
        drop = np.isin(objects, 1 + np.flatnonzero(rng.random(n) >= keep))
        pres.append(np.where(drop, b, t))
    out = {}
    for name, truths in (("position +-6 px", pos), ("presence 40%", np.stack(pres))):
        out[name] = (truths.astype(np.float32),
                     {"background": np.full_like(t, b), "median": np.median(truths, 0).astype(np.float32),
                      "mean": truths.mean(0).astype(np.float32), "sharp": t.astype(np.float32)})
    return out


def expected_choice(crops_, rng):
    """{scenario: {loss: {candidate: share of crops where it minimises the expected loss}}} and the same for the
    challenge's SSIM (maximised) and the shape Dice."""
    wins = {}
    for t in crops_:
        for scen, (truths, cands) in uncertain(t, rng).items():
            exp = {}                                  # {loss: {candidate: expected value}}
            for c, pred in cands.items():
                per = [loss_terms(pred, r) for r in truths]
                for k in per[0]:
                    exp.setdefault(k, {})[c] = float(np.nanmean([p[k] for p in per]))
                for cname, wts in COMBOS.items():
                    exp.setdefault(cname, {})[c] = sum(w * exp[k][c] for k, w in wts.items())
                ms = [metrics.compute_official(pred, r, ["ssim", "pcc"], shape=True) for r in truths]
                exp.setdefault("challenge 1-SSIM", {})[c] = 1 - float(np.mean([m["ssim"] for m in ms]))
                exp.setdefault("challenge 1-PCC", {})[c] = 1 - float(np.nanmean([m["pcc"] for m in ms]))
                exp.setdefault("shape: 1-Dice (Otsu)", {})[c] = 1 - float(np.nanmean([m["dice"] for m in ms]))
            for k, v in exp.items():
                if all(np.isfinite(list(v.values()))):
                    w = wins.setdefault(scen, {}).setdefault(k, dict.fromkeys(CANDIDATES, 0))
                    w[min(v, key=v.get)] += 1
    return {s: {k: {c: n / max(1, sum(w.values())) for c, n in w.items()} for k, w in d.items()}
            for s, d in wins.items()}


def crops(img, size, n, rng):
    """n crops of size px with structure (the training's foreground filter: >= 2% of pixels above 0.15)."""
    H, W = img.shape
    out, tries = [], 0
    while len(out) < n and tries < 200 * n:
        tries += 1
        y, x = rng.integers(0, H - size + 1), rng.integers(0, W - size + 1)
        c = img[y:y + size, x:x + size]
        if (c > 0.15).mean() >= 0.02 and (c > 0.15).mean() <= 0.9:
            out.append(c)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiff", nargs="+", required=True)
    ap.add_argument("--crops", type=int, default=6)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    from preprocessing.images import percentile_norm, read_2d
    rng = np.random.default_rng(args.seed)
    rows = []                                             # (organelle, variant, {term: value}, {metric: value})
    all_crops = []
    for path in args.tiff:
        name = path.replace("\\", "/").split("/")[-1]
        organelle = next((o for o in ("Nucleus", "Mitochondria", "Tubulin", "Actin") if o in name), "?")
        img = percentile_norm(read_2d(path))              # the training normalisation (1 / 99.8, clipped)
        for t in crops(img, args.size, args.crops, rng):
            all_crops.append(t)
            for v, d in degrade(t, rng).items():
                m = metrics.compute_official(d, t, ["ssim", "pcc"], shape=True)
                rows.append((organelle, v, loss_terms(d, t), m))
    terms = list(rows[0][2])
    # penalty share: loss(variant) / loss(background), per crop, then the median over crops
    by = {}
    for i in range(0, len(rows), len(VARIANTS)):
        group = rows[i:i + len(VARIANTS)]
        bg = group[VARIANTS.index("background")]
        for org, v, lt, m in group:
            for k in terms:
                den = bg[2][k]
                by.setdefault((k, v), []).append(lt[k] / den if den and np.isfinite(den) else np.nan)
            for cname, wts in COMBOS.items():
                val = sum(w * lt[k] for k, w in wts.items())
                den = sum(w * bg[2][k] for k, w in wts.items())
                by.setdefault((cname, v), []).append(val / den if den and np.isfinite(den) else np.nan)
            by.setdefault(("challenge 1-SSIM", v), []).append((1 - m["ssim"]) / max(1 - bg[3]["ssim"], 1e-9))
            by.setdefault(("challenge 1-PCC", v), []).append((1 - m["pcc"]) / max(1 - bg[3]["pcc"], 1e-9))
            by.setdefault(("shape: 1-Dice (Otsu)", v), []).append((1 - m["dice"]) / max(1 - bg[3]["dice"], 1e-9)
                                                                    if np.isfinite(m["dice"]) else np.nan)
    names = [*terms, *COMBOS, "challenge 1-SSIM", "challenge 1-PCC", "shape: 1-Dice (Otsu)"]
    print(f"\n{len(rows) // len(VARIANTS)} target crops of {args.size} px from {len(args.tiff)} images. Median share of "
          "the 'background only' penalty each degradation costs (1.00 = as bad as predicting no organelle):\n")
    head = f"{'loss / metric':<32}" + "".join(f"{v:>14}" for v in VARIANTS if v != "background")
    print(head)
    print("-" * len(head))
    table = {}
    for k in names:
        vals = [float(np.nanmedian(by[(k, v)])) if np.isfinite(by[(k, v)]).any() else float("nan")
                for v in VARIANTS if v != "background"]
        table[k] = dict(zip([v for v in VARIANTS if v != "background"], vals))
        if k == terms[0] or k == list(COMBOS)[0] or k == "challenge 1-SSIM":
            print()
        print(f"{k:<32}" + "".join(f"{x:14.2f}" for x in vals))
    print("\nChallenge SSIM itself, median over crops:")
    for v in VARIANTS:
        s = [m["ssim"] for _, vv, _, m in rows if vv == v]
        fgs = [m["ssim_fg"] for _, vv, _, m in rows if vv == v]
        d = [m["dice"] for _, vv, _, m in rows if vv == v]
        print(f"  {v:<14} SSIM {np.median(s):.3f}   SSIM fg {np.nanmedian(fgs):.3f}   Dice {np.nanmedian(d):.3f}")
    choice = expected_choice(all_crops, rng)
    print("\nUnder uncertainty: the share of crops where each prediction minimises the EXPECTED loss over 9 plausible "
          "truths\n(median = what L1 converges to, mean = L2's blur, sharp = draw the organelle, background = nothing)")
    for scen, d in choice.items():
        print(f"\n{scen:<32}" + "".join(f"{c:>12}" for c in CANDIDATES))
        for k in names:
            if k in d:
                print(f"{k:<32}" + "".join(f"{d[k][c]:12.2f}" for c in CANDIDATES))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"table": table, "choice": choice, "n_crops": len(rows) // len(VARIANTS)}, f, indent=1)
    return table


if __name__ == "__main__":
    main()
