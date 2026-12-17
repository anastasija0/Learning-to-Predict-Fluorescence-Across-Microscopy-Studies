"""Flat-field correction of the transmitted-light input (preprocessing.flatfield > 0): the image divided by its own
slowly varying background, before the percentile normalisation.

Uneven illumination (a condenser off centre, the meniscus of the medium, DIC's shading ramp, vignetting) changes the
input from one microscope and study to the next without changing the cells. Dividing by a heavily smoothed copy of
the image keeps the local contrast of the cells (edges, halos, texture) and removes the illumination: the result is
~1 where the field is empty, whatever the lamp and the camera gain. Cytoland (Liu, Hirata-Miyasaki et al., Nature
Machine Intelligence 2025) does it with a physical deconvolution of a z-stack; the challenge gives one plane, so
this is its 2D counterpart (a retrospective, single-image flat field; BaSiC, Peng et al. 2017, needs many images of
one microscope).

The background of an H x W image, B:
  1. a coarse grid: the image averaged over blocks of f = max(8, min(H, W) // 32) px (adaptive average pooling to
     ceil(H / f) x ceil(W / f)), so the grid has ~32 cells along the shorter side whatever the image size;
  2. smoothed on the grid with a Gaussian of sigma = flatfield x min(H, W) / f grid cells (flatfield is the width
     of the background as a share of the image's shorter side: 0.125 = 1/8 of the field of view);
  3. brought back to the pixels by bilinear interpolation (PyTorch's align_corners=False convention), at least
     1e-3 x the grid's mean (dark corners don't explode).
The corrected image is raw / B, then normalised to [0, 1] with ITS percentiles (norm_lo / norm_hi), not the raw
image's. Only the input is corrected; the targets never are.

The background comes from the whole image, but data_backend lmdb reads patches: the coarse grid of every input
plane of the tile store, with the percentiles of its corrected image, is computed once into a side file (`maps`),
and a patch's background is interpolated from it (`window`), exactly as the whole image's is (validation,
evaluation and inference correct whole images with the same functions, `correct`). Build it with

    python -m preprocessing.flatfield --config configs/lmc2/flatfield.yaml --dataset lmc2 --lmdb-path <store>

(~10-20 min for LMC2 with 16 CPUs; skipped if it exists; scripts/cv_lmc2.sh flatfield does it first). The file is
<cache_dir>/flatfield_<store folder>_<path digest>_<flatfield>.npz (or preprocessing.flatfield_path).
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from uuid import uuid4

from preprocessing.images import file_revision
from validation.provenance import digest

import numpy as np
from scipy.ndimage import gaussian_filter

GRID = 32                                                 # coarse cells along the shorter side
MIN_BLOCK = 8                                             # px per coarse cell, at least
FLOOR = 1e-3                                              # the background is at least FLOOR x the grid's mean


# ============================================================================ the background
def grid_shape(H, W):
    """(block size f, (grid rows, grid columns)) of an H x W image."""
    f = max(MIN_BLOCK, min(H, W) // GRID)
    return f, (-(-H // f), -(-W // f))


def coarse(raw, frac):
    """The smoothed coarse background (float32 grid) of a 2D image, `frac` its width as a share of the shorter
    side."""
    import torch
    import torch.nn.functional as F
    H, W = raw.shape
    f, (hc, wc) = grid_shape(H, W)
    t = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32))[None, None]
    grid = F.adaptive_avg_pool2d(t, (hc, wc))[0, 0].numpy().astype(np.float32)
    return gaussian_filter(grid, float(frac) * min(H, W) / f, mode="nearest").astype(np.float32)


def _axis(n_grid, n_full, start, length):
    """Indices (i0, i1) and weights of the bilinear interpolation of pixels start..start+length-1 of an axis of
    n_full pixels from n_grid cells (align_corners=False, clamped at the borders)."""
    src = (np.arange(start, start + length, dtype=np.float64) + 0.5) * (n_grid / n_full) - 0.5
    src = np.clip(src, 0, n_grid - 1)
    i0 = np.floor(src).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_grid - 1)
    return i0, i1, (src - i0).astype(np.float32)


def window(grid, H, W, y, x, h, w):
    """The background (h, w) float32 of the window [y, y + h) x [x, x + w) of an H x W image whose coarse
    background is `grid`."""
    grid = np.asarray(grid, np.float32)
    hc, wc = grid.shape
    y0, y1, wy = _axis(hc, H, y, h)
    x0, x1, wx = _axis(wc, W, x, w)
    rows = grid[y0] * (1 - wy)[:, None] + grid[y1] * wy[:, None]          # (h, wc)
    bg = rows[:, x0] * (1 - wx)[None] + rows[:, x1] * wx[None]          # (h, w)
    return np.maximum(bg, FLOOR * float(grid.mean()) + 1e-6).astype(np.float32)


def correct(raw, frac):
    """The whole image divided by its background (float32, ~1 on an empty field)."""
    H, W = raw.shape
    return (np.asarray(raw, np.float32) / window(coarse(raw, frac), H, W, 0, 0, H, W)).astype(np.float32)


def correct_window(raw_window, grid, H, W, y, x):
    """A raw window (h, w) of an H x W image at (y, x), divided by the image's background there."""
    h, w = raw_window.shape
    return (np.asarray(raw_window, np.float32) / window(grid, H, W, y, x, h, w)).astype(np.float32)


# ============================================================================ the side file of a tile store
def default_path(cfg):
    """Where the maps of the run's tile store and flatfield are: preprocessing.flatfield_path, else
    <cache_dir>/flatfield_<store folder>_<path digest>_<flatfield>.npz."""
    if getattr(cfg, "flatfield_path", ""):
        return cfg.resolve(cfg.flatfield_path)
    store = Path(cfg.resolve(cfg.lmdb_path))
    return cfg.resolve(cfg.cache_dir) / f"flatfield_{store.name}_{digest(str(store.resolve()))[:12]}_{cfg.flatfield:g}.npz"


class Maps:
    """The coarse backgrounds of every input plane of a tile store, and the percentiles of each corrected plane.
    Row j: field of view fov[j], plane z[j], image H[j] x W[j], grid data[start[j]:][:size[j]] of shape
    grid_rows[j] x grid_cols[j]; pct[j, k] the percentile qs[k] of the corrected image."""

    def __init__(self, path):
        with np.load(path) as f:
            self.revision = str(f["store_revision"]) if "store_revision" in f else ""
            self.files = f["files"].tolist() if "files" in f else []
            self.frac = float(f["frac"])
            self.qs = [float(q) for q in f["qs"]]
            for k in ("fov", "z", "H", "W", "grid_rows", "grid_cols", "start"):
                setattr(self, k, f[k].astype(np.int64))
            self.data = f["data"].astype(np.float32)
            self.pct = f["pct"].astype(np.float64)
        self.path = str(path)
        self.row = {(int(a), int(b)): j for j, (a, b) in enumerate(zip(self.fov, self.z))}

    def __len__(self):
        return len(self.fov)

    def matches(self, store_path, frac, qs):
        return (self.revision == store_revision(store_path) and self.frac == frac
                and all(float(q) in self.qs for q in qs))

    def find(self, fov, z, file=None):
        """Row of (field of view, plane), or None."""
        row = self.row.get((int(fov), int(z)))
        if file is not None and row is not None and (not self.files or self.files[row] != file):
            raise ValueError(f"{self.path}: stale plane identity for {file}; rebuild flat-field maps")
        return row

    def grid(self, j):
        n = int(self.grid_rows[j] * self.grid_cols[j])
        return self.data[self.start[j]:self.start[j] + n].reshape(int(self.grid_rows[j]), int(self.grid_cols[j]))

    def percentiles(self, j, lo, hi):
        """(p_lo, p_hi) of row j's corrected image."""
        try:
            return float(self.pct[j, self.qs.index(float(lo))]), float(self.pct[j, self.qs.index(float(hi))])
        except ValueError:
            raise SystemExit(f"{self.path} has the percentiles {self.qs}, the run normalises with {lo} / {hi}: "
                             f"build it again with --percentiles {lo} {hi}") from None

    def correct(self, j, raw_window, y, x):
        """A raw window of row j's image at (y, x), divided by its background."""
        return correct_window(raw_window, self.grid(j), int(self.H[j]), int(self.W[j]), y, x)


def _one_fov(args):
    """(fov, [(z, H, W, grid, percentiles)]) of every input plane of one field of view of the store."""
    store_path, readahead, fid, frac, qs = args
    from preprocessing.store import TileStore
    store = TileStore(store_path, readahead)
    meta = store.meta(fid)
    out = []
    for ch, c in sorted(meta.channels.items()):
        if c.kind != "input":
            continue
        raw = store.read(fid, [ch], 0, 0, meta.height, meta.width)[0]
        g, p = plane_maps(raw, frac, qs)
        out.append((int(c.z), meta.height, meta.width, g, p, c.file))
    return fid, out


def store_revision(path):
    return digest(file_revision(Path(path) / "data.mdb"))


def write_maps(rows, out, frac, qs, revision=""):
    """Write the maps of rows [(fov, z, H, W, grid, [percentile of each q])] to `out` (atomically); returns it."""
    sizes = np.asarray([r[4].size for r in rows], np.int64)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.{uuid4().hex}.tmp.npz")
    np.savez(tmp, store_revision=revision, files=[r[6] if len(r) > 6 else "" for r in rows], frac=np.float64(frac), qs=np.asarray(qs, np.float64),
             fov=np.asarray([r[0] for r in rows], np.int64), z=np.asarray([r[1] for r in rows], np.int64),
             H=np.asarray([r[2] for r in rows], np.int64), W=np.asarray([r[3] for r in rows], np.int64),
             grid_rows=np.asarray([r[4].shape[0] for r in rows], np.int64),
             grid_cols=np.asarray([r[4].shape[1] for r in rows], np.int64),
             start=np.cumsum(sizes) - sizes, data=np.concatenate([r[4].ravel() for r in rows]).astype(np.float32),
             pct=np.asarray([r[5] for r in rows], np.float64))
    os.replace(tmp, out)
    return out


def plane_maps(raw, frac, qs):
    """(grid, [percentile of each q of the corrected image]) of one input plane."""
    H, W = raw.shape
    g = coarse(raw, frac)
    corrected = np.asarray(raw, np.float32) / window(g, H, W, 0, 0, H, W)
    return g, [float(v) for v in np.percentile(corrected, qs)]   # as images.percentiles (float32)


def build(store_path, out, frac, qs, workers, readahead=False, log=print):
    """Compute the maps of every complete field of view of the store and write them to `out` (atomically)."""
    from preprocessing.store import TileStore
    store = TileStore(store_path, readahead)
    revision = store_revision(store_path)
    fids = sorted(store.complete())
    store.close()
    if not fids:
        raise SystemExit(f"no complete field of view in the store {store_path}")
    log(f"flatfield: {len(fids)} fields of view of {store_path}, background width {frac:g} of the shorter side, "
        f"percentiles {qs}, {workers} workers")
    rows, t0, done = [], time.time(), 0
    jobs = [(str(store_path), readahead, fid, frac, list(qs)) for fid in fids]
    with ProcessPoolExecutor(max(1, workers)) as pool:
        for fid, planes in pool.map(_one_fov, jobs, chunksize=4):
            rows += [(fid, *p) for p in planes]
            done += 1
            if done % 500 == 0 or done == len(fids):
                rate = done / max(time.time() - t0, 1e-6)
                log(f"  {done}/{len(fids)} fields of view, {len(rows)} planes, {rate:.1f}/s, "
                    f"~{(len(fids) - done) / max(rate, 1e-6) / 60:.0f} min left")
    if store_revision(store_path) != revision:
        raise RuntimeError("tile store changed while building flat-field maps; retry")
    out = write_maps(rows, out, frac, qs, revision)
    log(f"flatfield: {len(rows)} input planes -> {out} ({out.stat().st_size / 1e6:.0f} MB, "
        f"{(time.time() - t0) / 60:.1f} min)")
    return out


def workers_default():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, n - 1)


def main():
    from training import config as config_mod
    parser = config_mod.build_parser("Background maps of the tile store's input planes for preprocessing.flatfield "
                                     "(see the module docstring).")
    g = parser.add_argument_group("flatfield maps")
    g.add_argument("--out", help="the file (default: preprocessing.flatfield_path, else <cache_dir>/flatfield_"
                                 "<store>_<path digest>_<flatfield>.npz)")
    g.add_argument("--percentiles", nargs="+", type=float, default=None,
                   help="percentiles of each corrected image to store (default: the config's norm_lo norm_hi)")
    g.add_argument("--workers", type=int, default=None, help="processes (default: every CPU but one)")
    g.add_argument("--force", action="store_true", help="build it again even if the file exists")
    args = parser.parse_args()
    cfg = config_mod.from_args(args)
    if not cfg.flatfield:
        raise SystemExit("preprocessing.flatfield is 0: give the config of a flat-field run (or --flatfield 0.125)")
    out = Path(args.out) if args.out else default_path(cfg)
    qs = args.percentiles or [cfg.norm_lo, cfg.norm_hi]
    if out.exists() and not args.force:
        maps = Maps(out)
        if maps.matches(cfg.resolve(cfg.lmdb_path), cfg.flatfield, qs):
            print(f"flatfield: {out} matches the store, correction width and percentiles")
            return
    build(cfg.resolve(cfg.lmdb_path), out, cfg.flatfield, qs, args.workers or workers_default(), cfg.lmdb_readahead)


if __name__ == "__main__":
    main()
