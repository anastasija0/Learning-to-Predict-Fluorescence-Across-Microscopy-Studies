"""Reading images, normalising them and bringing them to a common pixel size.

Each WHOLE image is normalised to [0, 1] with percentiles (1 / 99.8), never patch by patch, as in the reference
notebook (02_pix2pix_zerocostdl4mic), without its 8-bit PNG round trip. The scraper already stored those
percentiles in the catalog (norm_from_catalog): with them, normalising is pointwise, so patches can be cut from
the raw image and normalised alone, and only the TIFF strips the patches cover need to be read (read_strips).

Optionally (pixel_size_um > 0) every image is resampled to one pixel size, so that a patch covers the same
physical area in every study (their pixel sizes range from 0.05 to 0.33 µm).

Optionally the input is divided by its own smooth illumination background before it is normalised, with the
percentiles of the divided image (load_input): input_background: poly (a log-polynomial of position, the background
functions below) or preprocessing.flatfield > 0 (a smoothed coarse grid, flatfield.py). They exclude each other.
"""
from __future__ import annotations

import functools
import warnings
from pathlib import Path

import numpy as np
import tifffile

from scraping.extract.ome import parse_ome

_warned = set()


def _warn_once(key, message):
    if key not in _warned:
        warnings.warn(message)
        _warned.add(key)


def file_revision(path):
    """Identity of a file generation, including replacements at the same pathname."""
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def read_2d(path, maxworkers=None):
    """An OME-TIFF as a 2D array. If the file has more planes, the first one is used (with a warning).
    maxworkers: tifffile's decoding threads (None = its default; 1 in processes that already run in parallel)."""
    arr = np.squeeze(tifffile.imread(str(path), maxworkers=maxworkers))
    if arr.ndim > 2:
        _warn_once(path, f"{Path(path).name}: shape {arr.shape}, using the first plane")
        arr = arr.reshape(-1, *arr.shape[-2:])[0]
    if arr.dtype.kind == "f" and not np.isfinite(arr).all():
        raise FloatingPointError(f"{path}: nonfinite image pixels")
    return arr


def read_strips(path, spans):
    """The image with only the rows in `spans` ([(y0, y1), ...]) decoded, other rows left uninitialised, or None
    if the file isn't a single-plane TIFF stored in strips (then read it whole). The dataset's OME-TIFFs are
    deflate-compressed in 16-row strips: a 256-row patch of a 2048-row image decodes 16 of its 128 strips."""
    with tifffile.TiffFile(str(path), is_ome=False) as tif:
        if len(tif.pages) != 1:
            return None
        page = tif.pages[0]
        if page.is_tiled or len(page.shape) != 2 or not page.dataoffsets:
            return None
        H, W = page.shape
        rows = page.rowsperstrip or H
        if len(page.dataoffsets) != -(-H // rows):
            return None
        out = np.empty((H, W), page.dtype)
        strips = sorted({s for y0, y1 in spans for s in range(max(y0, 0) // rows, (min(y1, H) - 1) // rows + 1)})
        fh = tif.filehandle
        for s in strips:
            fh.seek(page.dataoffsets[s])
            segment = page.decode(fh.read(page.databytecounts[s]), s)[0].reshape(-1, W)
            y = s * rows
            out[y:y + segment.shape[0]] = segment[:H - y]
        return out


# ============================================================================ normalisation
def percentiles(a, lo, hi):
    """(p_lo, p_hi) of an image, as python floats (keeps float32 under NumPy 2)."""
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise FloatingPointError("nonfinite pixels in percentile normalization")
    return tuple(float(v) for v in np.percentile(a.astype(np.float32), [lo, hi]))


def normalize(a, p_lo, p_hi):
    """To [0, 1] between two intensities (pointwise, so a crop can be normalised alone)."""
    if (a.dtype.kind == "f" and not np.isfinite(a).all()) or not np.isfinite((p_lo, p_hi)).all():
        raise FloatingPointError("nonfinite pixels or normalization bounds")
    a = a.astype(np.float32)
    return np.clip((a - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0).astype(np.float32, copy=False)


def percentile_norm(a, lo=1.0, hi=99.8):
    """Per-image normalisation to [0, 1] between two percentiles (robust to hot pixels)."""
    return normalize(a, *percentiles(a, lo, hi))


# ============================================================================ input background (input_background)
# The transmitted-light input divided by its own illumination background before it is normalised: uneven lighting
# (vignetting, an off-centre lamp, a tilt) is the microscope's, not the cells'. The background is estimated from
# the WHOLE image alone (the test images come one by one): the median of each block of a grid, then a polynomial of
# the position fitted to their logarithms (lighting is a smooth multiplicative field; exp keeps it positive), blocks
# that don't fit (outside the field stop, a dense clump of cells) left out. A few coefficients over the whole field
# of view can't follow cells or nuclei at any magnification (a grid of medians would at 100x, where a nucleus fills
# a block). Its value at a pixel depends only on the coefficients and the pixel's position, so a crop of the divided
# image is the crop divided by the same window of the background (background_window): the tile store's patches
# (patches.py, with the coefficients cached) are the crops of what evaluation and inference compute from the whole
# image. Inputs only: the targets are scored as they are.
BG_FLOOR = 0.1      # the background is never below this fraction of the median block (dark corners: no blown-up noise)
BG_DARK = 0.5       # blocks darker than this fraction of the median block are left out of the fit (field stop)


def background_cell(H, W, grid):
    """Side of a background block: `grid` square blocks along the longer side."""
    return -(-max(H, W) // int(grid))


def _terms(yn, xn, degree):
    """The monomials yn^i xn^j, i + j <= degree, in a fixed order (yn, xn: arrays that broadcast)."""
    return [yn ** i * xn ** (t - i) for t in range(degree + 1) for i in range(t + 1)]


def degree_of(params):
    """The polynomial degree of background coefficients [floor, c_0, ...]: (d + 1)(d + 2) / 2 of them after floor."""
    k, d = len(params) - 1, 0
    while (d + 1) * (d + 2) // 2 < k:
        d += 1
    if (d + 1) * (d + 2) // 2 != k:
        raise ValueError(f"{len(params)} background coefficients: not a floor and a polynomial's")
    return d


def background_fit(raw, grid=16, degree=2):
    """The background of a whole image (2D) as float64 [floor, c_0, ...]: log background(y, x) = sum c_k m_k(yn, xn)
    over the monomials of _terms, (yn, xn) the position scaled to [-1, 1]; never below floor = BG_FLOOR x the median
    block. Fitted by least squares to the log medians of the blocks (background_cell), three times, each time
    without the blocks more than 3 robust standard deviations off the last fit and those darker than BG_DARK x the
    median block. A constant where too few blocks are left."""
    H, W = raw.shape
    c = background_cell(H, W, grid)
    a = raw.astype(np.float32, copy=False)
    med, ys, xs = [], [], []
    for i in range(0, H, c):
        for j in range(0, W, c):
            block = a[i:i + c, j:j + c]
            med.append(float(np.median(block)))
            ys.append(i + block.shape[0] / 2)
            xs.append(j + block.shape[1] / 2)
    med = np.asarray(med, np.float64)
    m = float(np.median(med))
    floor = max(BG_FLOOR * m, 1e-6)
    A = np.stack(_terms(np.asarray(ys) / H * 2 - 1, np.asarray(xs) / W * 2 - 1, degree), axis=1)
    lit = med > max(BG_DARK * m, 0.0)
    logs = np.log(np.where(lit, med, 1.0))
    coef = np.zeros(A.shape[1])
    coef[0] = np.log(m) if m > 0 else 0.0
    keep = lit
    for _ in range(3):
        if keep.sum() < 2 * A.shape[1]:
            break
        coef = np.linalg.lstsq(A[keep], logs[keep], rcond=None)[0]
        res = np.abs(logs - A @ coef)
        spread = 1.4826 * float(np.median(res[keep])) + 1e-3
        keep = lit & (res <= 3 * spread)
    return np.concatenate([[floor], coef])


def background_window(params, H, W, y, x, h, w):
    """The background of an H x W image under the window [y, y + h) x [x, x + w), float32 (h, w), from its
    background_fit coefficients. Pixel by pixel, so any window is that crop of the whole image's (H, W) one."""
    d = degree_of(params)
    yn = (np.arange(y, y + h, dtype=np.float64) + 0.5) / H * 2 - 1
    xn = (np.arange(x, x + w, dtype=np.float64) + 0.5) / W * 2 - 1
    # sum_i yn^i P_i(xn), P_i(xn) = sum_j c_ij xn^j: the monomials' coefficients grouped by the power of yn, so the
    # whole window costs d + 1 products (float32: the background is smooth, 1e-7 relative is plenty)
    coef = {(i, t - i): ck for ck, (t, i) in zip(params[1:], ((t, i) for t in range(d + 1) for i in range(t + 1)))}
    log_bg = np.zeros((h, w), np.float32)
    for i in range(d + 1):
        row = sum(coef[i, j] * xn ** j for j in range(d + 1 - i)).astype(np.float32)
        log_bg += (yn ** i).astype(np.float32)[:, None] * row[None, :]
    return np.maximum(np.exp(log_bg, out=log_bg), np.float32(params[0]))


def flattened(raw, lo, hi, grid=16, degree=2):
    """(raw / background float32 (H, W), its (p_lo, p_hi) at percentiles lo / hi, the background_fit coefficients):
    a whole input divided by its own background (input_background: poly)."""
    H, W = raw.shape
    params = background_fit(raw, grid, degree)
    a = raw.astype(np.float32) / background_window(params, H, W, 0, 0, H, W)
    return a, percentiles(a, lo, hi), params


def background_of(cfg):
    """(grid, degree) of the config's input background, or None without (input_background: none; a config from
    before the setting)."""
    if getattr(cfg, "input_background", "none") == "none":
        return None
    return int(cfg.input_background_grid), int(cfg.input_background_degree)


# ============================================================================ pixel size
def length_um(value, unit=None):
    factor = {"µm": 1, "μm": 1, "um": 1, "nm": .001, "mm": 1000, "m": 1000000}.get((unit or "µm").lower())
    return float(value) * factor if value is not None and factor is not None else None


@functools.lru_cache(maxsize=32768)
def _pixel_spacing(path, revision):
    try:
        with tifffile.TiffFile(str(path), is_ome=False) as tif:
            xml = tif.pages[0].description or ""
        fields, _ = parse_ome(xml)
    except Exception:
        return {}
    return {axis: length_um(fields.get(f"phys_{axis}"), fields.get(f"phys_{axis}_unit")) for axis in "xyz"}


def pixel_size_of(path, axis="X"):
    """Physical size on one axis in µm from the file's OME-XML header."""
    try:
        revision = tuple(file_revision(path))
    except OSError:
        return None
    return _pixel_spacing(str(path), revision).get(axis.lower())


def setting(pair, cfg, name):
    """A preprocessing setting for this pair: what a preprocessing rule set for it, else the config's."""
    return dict(pair.overrides).get(name, getattr(cfg, name))


# Plausible lateral pixel sizes (µm) of the light microscopes of the challenge (LMC1 / LMC2: 0.05-0.33 µm). Outside
# this range a value is a placeholder, not a measurement (LMC2's catalog has 1.0 µm for study 28, whose LMC1 files
# say 0.106 µm): resampling by it would zoom the images 8x. Such values are treated as unknown.
PIXEL_SIZE_RANGE = (0.02, 0.6)
# Unknown pixel size, known objective: pixel size ~ camera pixel / magnification. 6.5 µm is the usual sCMOS pixel
# (and the dataset's: 0.065 µm at 100x, 0.103 µm at 63x, 0.1625 µm at 40x).
CAMERA_PIXEL_UM = 6.5


def plausible_pixel_size(px):
    """px if it is a plausible lateral pixel size in µm (PIXEL_SIZE_RANGE), else None."""
    try:
        px = float(px)
    except (TypeError, ValueError):
        return None
    return px if PIXEL_SIZE_RANGE[0] <= px <= PIXEL_SIZE_RANGE[1] else None


def native_pixel_size(item):
    """(µm per pixel of a pair's or sample's images, where it comes from): 'metadata' (the catalog, else the
    input's OME-XML) where plausible, else 'magnification' (CAMERA_PIXEL_UM / the objective's magnification, if
    that is plausible), else (None, why it is unknown)."""
    given = getattr(item, "pixel_size", None)
    px = plausible_pixel_size(given) or plausible_pixel_size(pixel_size_of(item.input) if item.input else None)
    if px:
        return px, "metadata"
    mag = getattr(item, "objective_mag", None)
    est = plausible_pixel_size(CAMERA_PIXEL_UM / mag) if mag and mag > 0 else None
    if est:
        return est, "magnification"
    return None, ("implausible" if given else "unknown")


def scale_of(pair, cfg):
    """Resampling factor of a pair's images (1.0 = keep them as they are): its pixel size / pixel_size_um, the
    pixel size from native_pixel_size (an implausible value is not used; then the objective's magnification;
    else the images are not resampled, with a warning once per study)."""
    target_px = setting(pair, cfg, "pixel_size_um")
    if not target_px:
        return 1.0
    px, how = native_pixel_size(pair)
    if px is None:
        given = getattr(pair, "pixel_size", None)
        _warn_once(("px", pair.study), f"Study_{pair.study}: pixel size {'implausible (' + str(given) + ' µm)' if given else 'unknown'}"
                   f" and no objective magnification: its images are not resampled")
        return 1.0
    if how == "magnification":
        _warn_once(("px-mag", pair.study), f"Study_{pair.study}: pixel size {getattr(pair, 'pixel_size', None)} "
                   f"unusable, estimated from the {pair.objective_mag:g}x objective: {px:.4f} µm")
    return px / target_px


def scale_for_file(px, target_px):
    """Resampling factor of an image of pixel size px (µm, from its file) for a run with pixel_size_um target_px
    (inference: no catalog); 1.0 where there is nothing to do or px is unknown / implausible."""
    px = plausible_pixel_size(px)
    if not target_px:
        return 1.0
    if px is None:
        _warn_once(("px-file", target_px), "an input without a plausible pixel size: predicted at its own size")
        return 1.0
    return px / target_px


def resample(a, scale=1.0, size=None):
    """`a` (2D) resized by `scale`, or to `size` (H, W), as float32: area averaging when shrinking (no aliasing),
    bilinear when enlarging."""
    import torch
    import torch.nn.functional as F
    H, W = a.shape
    size = tuple(size) if size is not None else (max(1, round(H * scale)), max(1, round(W * scale)))
    if size == (H, W):
        return a.astype(np.float32)
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
    if size[0] <= H and size[1] <= W:
        t = F.interpolate(t, size=size, mode="area")
    else:
        t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
    return t[0, 0].numpy()


# ============================================================================ loading
def load_image(path, lo, hi, prange=None, scale=1.0, keep_raw=False, flatfield=0.0):
    """Whole image normalised to [0, 1]: with the stored percentiles `prange` if given (else computed), resampled by
    `scale` (the percentiles are those of the original image). keep_raw: (image, raw image, (p_lo, p_hi)), the raw
    one as read (not resampled). flatfield > 0: divided by its background first (flatfield.py; inputs only), and
    normalised with the corrected image's percentiles (prange is ignored)."""
    raw = read_2d(path)
    src = raw
    if flatfield:
        from preprocessing import flatfield as flatfield_mod
        src, prange = flatfield_mod.correct(raw, flatfield), None
    p_lo, p_hi = prange if prange else percentiles(src, lo, hi)
    img = normalize(resample(src, scale) if scale != 1.0 else src, p_lo, p_hi)
    return (img, raw, (p_lo, p_hi)) if keep_raw else img


def ranges(pair, cfg):
    """(input, target) stored percentiles to normalise with, or None where they must be computed."""
    return (pair.input_range, pair.target_range) if cfg.norm_from_catalog else (None, None)


def flatfield_of(cfg):
    """preprocessing.flatfield of a config (0.0 for configs of runs from before it)."""
    return float(getattr(cfg, "flatfield", 0.0) or 0.0)


def load_input(item, cfg, scale=1.0):
    """The whole input of a Pair or Sample normalised to [0, 1], resampled by `scale` (as load_image). With
    input_background or flatfield, divided by its own background first and normalised with the percentiles of the
    result (the catalog's are the raw image's)."""
    first = item.pairs[0] if hasattr(item, "pairs") else item
    lo, hi = setting(first, cfg, "norm_lo"), setting(first, cfg, "norm_hi")
    bg = background_of(cfg)
    if bg is None:
        return load_image(item.input, lo, hi, ranges(first, cfg)[0], scale, flatfield=flatfield_of(cfg))
    a, prange, _ = flattened(read_2d(item.input), lo, hi, *bg)
    return normalize(resample(a, scale) if scale != 1.0 else a, *prange)


def load_pair(pair, cfg, resampled=True):
    """(input, target) of a Pair, both float32 in [0, 1] and the same shape; at the training pixel size unless
    resampled=False (the native size, which metrics are computed at)."""
    scale = scale_of(pair, cfg) if resampled else 1.0
    lo, hi = setting(pair, cfg, "norm_lo"), setting(pair, cfg, "norm_hi")
    x = load_input(pair, cfg, scale)
    y = load_image(pair.target, lo, hi, ranges(pair, cfg)[1], scale)
    if x.shape != y.shape:
        raise ValueError(f"{pair.key}: input {x.shape} != target {y.shape}")
    return x, y


def load_sample(sample, cfg, resampled=True, keep_raw=False):
    """(input, {organelle: target}) of a Sample, float32 in [0, 1], all the same shape; at the training pixel
    size unless resampled=False. Each target is normalised with its own percentiles and settings. keep_raw: also
    {organelle: (raw target as read, (p_lo, p_hi))}, for metrics on the raw intensity scale."""
    scale = scale_of(sample, cfg) if resampled else 1.0
    x = load_input(sample, cfg, scale)
    ys, raws = {}, {}
    for p in sample.pairs:
        y = load_image(p.target, setting(p, cfg, "norm_lo"), setting(p, cfg, "norm_hi"), ranges(p, cfg)[1], scale,
                       keep_raw)
        if keep_raw:
            y, raw, prange = y
            raws[p.organelle] = (raw, prange)
        ys[p.organelle] = y
        if y.shape != x.shape:
            raise ValueError(f"{p.key}: input {x.shape} != {p.organelle} target {y.shape}")
    return (x, ys, raws) if keep_raw else (x, ys)
