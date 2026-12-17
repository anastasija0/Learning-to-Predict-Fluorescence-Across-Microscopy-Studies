"""Image-to-image metrics, and the normalisation the Light My Cells organisers apply before scoring.

Official normalisation (challenge page, "Normalization"; after CSBDeep's percentile normalisation): each image is
mapped with its own percentiles 2 and 99.8, (image - p2) / (p99.8 - p2), NOT clipped, and left as it is when the
two percentiles are equal. The final evaluation applies it to the raw target and to the prediction (each with its
own percentiles; the page says "the images") and computes every metric on the results. Being unclipped, a target
whose p2 and p99.8 are a few counts apart (an almost empty field) blows up to values in the thousands: that is how
the leaderboard's MAE (~4600) and E_dist (~1.8e7) can be so large. Look at the medians as well as the means.

Validation patches during training are scored on the training normalisation ([0, 1], clipped) instead.

The organisers' code (codeberg FranceBioImaging/LightMyCellsChallenge, 01_organisation/evaluation/metrics.py,
get_img_metrics) is what compute_official reproduces: after the normalisation above,
    SSIM    skimage structural_similarity(gt, pred, data_range=max(pred.max() - pred.min(), gt.max() - gt.min()))
            (not data_range 1: the range of the two normalised images, so above 1 where they pass p99.8, and huge
            for an almost empty target, whose SSIM is then ~1 whatever the prediction)
    PCC     scipy pearsonr (NaN -> 0)
    MAE, E_dist, C_dist  sklearn mean_absolute_error, euclidean_distances and |cosine_distances| of the flattened
            images: only for nucleus and mitochondria (validation/leaderboard.py: the 14 columns ranked)

  ssim  structural similarity (skimage defaults; official: the data range above, else 1)   higher is better, max 1
  pcc   Pearson correlation coefficient                             higher is better, max 1
  mae   mean absolute error                                         lower is better
  mse   mean squared error                                          lower is better
  psnr  peak signal-to-noise ratio in dB (peak 1)                   higher is better
  ed    Euclidean distance ||pred - target||_2                      lower is better (grows with the image size)
  cd    cosine distance |1 - <pred, target> / (|pred| |target|)|    lower is better, 0 .. 2 (not centred:
        unlike 1 - PCC it sees the background level)
  ssim_pcc  the mean of SSIM and PCC (in summaries)                 higher is better, max 1

As the EDA notebook showed, SSIM and PCC react differently (PCC stays high when fine structure is blurred away), so
both are reported. A baseline "input as prediction" is computed alongside, to show what the model adds.
"""
from __future__ import annotations

import math

import numpy as np
from skimage.metrics import structural_similarity

HIGHER_IS_BETTER = {"ssim": True, "pcc": True, "psnr": True, "mae": False, "mse": False, "ed": False, "cd": False,
                    "ssim_pcc": True, "ssim_fg": True, "ssim_bg": True, "dice": True}
LMC_PMIN, LMC_PMAX = 2.0, 99.8                            # the organisers' normalisation before scoring


def lmc_normalize(image, pmin=LMC_PMIN, pmax=LMC_PMAX):
    """The organisers' percentile normalisation: (image - p_min) / (p_max - p_min), unclipped, as float64; the
    image unchanged if the two percentiles are equal (they print "image may be empty" and score it as it is)."""
    image = np.asarray(image, dtype=np.float64)
    if not np.isfinite(image).all():
        raise FloatingPointError("nonfinite pixels in metric input")
    lo, hi = np.percentile(image, [pmin, pmax])
    return image if lo == hi else (image - lo) / (hi - lo)


def pcc(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def official_range(a, b):
    """The organisers' SSIM data range: the larger of the two images' ranges (max - min), 1 if both are flat."""
    r = max(float(np.max(a) - np.min(a)), float(np.max(b) - np.min(b)))
    return r if r > 0 else 1.0


def ssim(a, b, data_range=1.0):
    """skimage's SSIM with its defaults; data_range None = the organisers' (official_range)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(structural_similarity(a, b, data_range=official_range(a, b) if data_range is None else data_range))


def mae(a, b):
    return float(np.abs(a.astype(np.float64) - b).mean())


def mse(a, b):
    return float(((a.astype(np.float64) - b) ** 2).mean())


def psnr(a, b):
    m = mse(a, b)
    return float("inf") if m == 0 else float(-10 * math.log10(m))


def euclidean(a, b):
    """||a - b||_2 over all pixels (not divided by their number: that would be the RMSE)."""
    return float(np.linalg.norm((a.astype(np.float64) - b).ravel()))


def cosine_distance(a, b):
    """sklearn's |cosine_distances| of the flattened images (the leaderboard's C_dist): 1 where one is all zeros."""
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return abs(1.0 - min(1.0, max(-1.0, float(a @ b) / d))) if d > 0 else 1.0


ALL = {"ssim": ssim, "pcc": pcc, "mae": mae, "mse": mse, "psnr": psnr, "ed": euclidean, "cd": cosine_distance}


def compute(pred, target, names=None, data_range=1.0):
    """{metric: value} for one 2D prediction against its target, as given (already normalised). data_range: SSIM's
    (None = the organisers' range of the two images)."""
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise FloatingPointError("nonfinite pixels in metric input")
    if pred.shape != target.shape:
        raise ValueError(f"shapes differ: {pred.shape} vs {target.shape}")
    return {n: ssim(pred, target, data_range) if n == "ssim" else ALL[n](pred, target) for n in (names or ALL)}


def compute_official(pred, target_raw, names=None, shape=False):
    """{metric: value} as the organisers score: the prediction (any intensity scale) and the RAW target each
    normalised with lmc_normalize, then compute() with the organisers' SSIM data range. shape: also the shape
    metrics (SHAPE), from the same SSIM map (SSIM itself is its mean, as skimage computes it)."""
    p, t = lmc_normalize(pred), lmc_normalize(target_raw)
    if not shape:
        return compute(p, t, names, data_range=None)
    if p.shape != t.shape:
        raise ValueError(f"shapes differ: {p.shape} vs {t.shape}")
    want = list(names or ALL)
    out = compute(p, t, [n for n in want if n != "ssim"], data_range=None)
    S = ssim_map(p, t)
    if "ssim" in want:
        out["ssim"] = float(S[SSIM_PAD:-SSIM_PAD, SSIM_PAD:-SSIM_PAD].mean(dtype=np.float64))
    out = {n: out[n] for n in want}
    out.update(_shape(p, t, S))
    return out


# ============================================================================ shape metrics (not the challenge's)
# SSIM is dominated by the background on sparse targets: a flat prediction scores well wherever the target is flat,
# and that is most of a nucleus or mitochondria image. These say how the STRUCTURES are predicted, in the
# organisers' normalisation, with the target's Otsu foreground (skimage threshold_otsu) as where the organelles are:
#   ssim_fg   mean of SSIM's map (the challenge's SSIM, same window, range and border) over the target's foreground
#   ssim_bg   ... and over its background: ssim = their mean weighted by area
#   dice      Dice of the prediction's Otsu foreground and the target's: the shapes, whatever the intensities
#   fg_ratio  mean prediction / mean target on the target's foreground: < 1 = the structures are dimmer than the
#             target's relative to each image's own range ("dim relative to its own maximum")
# NaN where the target has no foreground (a flat image).
SHAPE = ("ssim_fg", "ssim_bg", "dice", "fg_ratio")


def _otsu_mask(a):
    from skimage.filters import threshold_otsu
    if float(np.max(a) - np.min(a)) <= 0:
        return np.zeros(a.shape, bool)
    return a > threshold_otsu(a)


SSIM_PAD = (7 - 1) // 2                                  # skimage's default window: the border its mean leaves out


def ssim_map(p, t):
    """skimage's SSIM map of two normalised images with the organisers' data range (its mean over the interior,
    SSIM_PAD px from the border, is the challenge's SSIM)."""
    p, t = p.astype(np.float64), t.astype(np.float64)
    return structural_similarity(p, t, data_range=official_range(p, t), full=True)[1]


def _shape(p, t, S):
    fg = _otsu_mask(t)
    nan = {k: float("nan") for k in SHAPE}
    if not fg.any() or fg.all():
        return nan
    pad = SSIM_PAD
    inner = np.zeros(t.shape, bool)
    inner[pad:-pad, pad:-pad] = True
    out = dict(nan)
    if (fg & inner).any():
        out["ssim_fg"] = float(S[fg & inner].mean())
    if (~fg & inner).any():
        out["ssim_bg"] = float(S[~fg & inner].mean())
    pf = _otsu_mask(p)
    out["dice"] = float(2 * (pf & fg).sum() / max(int(pf.sum() + fg.sum()), 1))
    tm = float(t[fg].mean())
    out["fg_ratio"] = float(p[fg].mean() / tm) if tm != 0 else float("nan")
    return out


def shape_official(pred, target_raw):
    """{ssim_fg, ssim_bg, dice, fg_ratio} of a prediction against its RAW target, both normalised as the organisers
    normalise (lmc_normalize)."""
    p, t = lmc_normalize(pred), lmc_normalize(target_raw)
    if p.shape != t.shape:
        raise ValueError(f"shapes differ: {p.shape} vs {t.shape}")
    return _shape(p, t, ssim_map(p, t))


def compute_batch(preds, targets, names=None):
    """Per-image metrics for arrays (N, H, W) or (N, 1, H, W)."""
    preds = np.asarray(preds).reshape(-1, *np.asarray(preds).shape[-2:])
    targets = np.asarray(targets).reshape(-1, *np.asarray(targets).shape[-2:])
    return [compute(p, t, names) for p, t in zip(preds, targets)]


def with_composite(values):
    """values (a {metric: number} mapping) with ssim_pcc = (ssim + pcc) / 2 added when it has both."""
    if values.get("ssim") is not None and values.get("pcc") is not None:
        values["ssim_pcc"] = (values["ssim"] + values["pcc"]) / 2
    return values


def summarize(rows, names=None):
    """Mean, std and median of each metric over rows of compute() results (finite PSNR where available, +inf for an all-perfect set), and the mean of
    ssim_pcc when both are there."""
    if not rows:
        return {"n": 0}
    names = names or [k for k in rows[0] if k in ALL or k in SHAPE]
    out = {"n": len(rows)}
    for n in names:
        v = np.array([r[n] for r in rows], dtype=np.float64)
        if n == "psnr":
            out["psnr_perfect"] = int(np.isposinf(v).sum())
            if np.isposinf(v).all():
                out[n] = out[f"{n}_median"] = float("inf")
                out[f"{n}_std"] = 0.0
                continue
        v = v[np.isfinite(v)]
        if len(v):
            out[n] = float(v.mean())
            out[f"{n}_std"] = float(v.std())
            out[f"{n}_median"] = float(np.median(v))
    return with_composite(out)


def summarize_by(rows, field, names=None):
    """summarize() for each value of rows[i][field] (e.g. per study or per modality)."""
    groups = {}
    for r in rows:
        groups.setdefault(r[field], []).append(r)
    return {str(k): summarize(v, names) for k, v in sorted(groups.items())}
