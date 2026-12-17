"""Training patches read from the tiled LMDB store (data_backend: lmdb), drawn by a sampler that the number of
DataLoader workers can't change.

  PatchIndex    the training input slices as numpy arrays: field of view, plane, store channels of the input and
                of each organelle, true shape, percentiles, foreground tiles (flattened, with offsets)
  PatchSampler  item idx of epoch e from np.random.default_rng([seed, e, idx]) alone, in the main process:
                an input slice (a field of view uniformly, then one of its slices uniformly; or by the index's
                weights: training.study_balance / organelle_balance and rule weights), then patches_per_image
                patches (a foreground tile, a window inside it and the image, a rotation and a flip)
                -> int64 array (k, 9): row, fov_id, z, y, x, rot, flip, size, seed. size: the window's side
                (patch_size; other with preprocessing.aug_scale, resized to patch_size when read); seed: of the
                input-only augmentation (aug_blur, ...; 0 = none). set_epoch() as DistributedSampler.
                preprocessing.pixel_size_um: the store stays at native resolution (its tiles and tile caches
                unchanged); each slice's window is round(patch_size / scale) native px (PatchIndex.window, scale =
                images.scale_of: native / target pixel size), resized to patch_size when read, so every patch
                covers the same area in µm. aug_scale zooms around that window
  LmdbPatches   reads them from the store: patch -> tile keys -> get -> decode -> stitch -> crop, the same (y, x)
                for the input and every target; normalised with the store's percentiles, clipped to [0, 1];
                then resized (zoom), rotated and flipped, and the input augmented (augment.py). With
                preprocessing.input_background, the input window is first divided by the same window of its
                background, from the slice's coefficients (computed once from the whole slice and cached in cache_dir:
                input_backgrounds) and normalised with the divided slice's percentiles: exactly the crop of what
                evaluation and inference compute from the whole image (images.load_input)
  TiffPatches   the same patches read from the TIFFs (images.read_strips / read_2d): to check the store and to
                benchmark against it

Both return what dataset.TrainPatches returns, so the training loop doesn't change: input (k, 1, P, P), targets
(k, C, P, P) with one channel per organelle of cfg.organelles, mask (C,) of the targets the slice has (and with
model.meta_features the slice's encoded metadata (dim,), preprocessing/metadata.py).

Refocusing (refocus.enabled): the sampler also draws a second slice of the same stack for each item (uniformly
among the stack's other slices with the same targets, or the slice itself with probability refocus.p0), two more
record columns: row2, z2 (k, 11). The item is then the dict triplets.TripletPatches gives: x, y, mask, x2 (the second
slice under the same patches, same rotations and flips), dz, dd, z_step, z_known, pixel_size, study, modality.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import multiprocessing
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

try:
    import fcntl  # POSIX: parallel runs build the background cache once
except ImportError:  # Windows: each run builds what it lacks
    fcntl = None

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from preprocessing import augment as augment_mod
from preprocessing import metadata as metadata_mod
from preprocessing.augment import Augment
from preprocessing.dataset import group_weights, mix_report, organelle_factors
from preprocessing.images import (background_of, background_window, flatfield_of, flattened, normalize, read_2d,
                                  read_strips, scale_of, setting)
from preprocessing.pairs import Sample, value_of
from preprocessing.store import TARGET_CHANNELS, TileStore, fov_name, input_channel, q_key
from preprocessing.tiles import sample_tiles, train_tiles
from preprocessing.tiles import tile_key as tile_index_key
from preprocessing.triplets import MAX_STUDIES, MODALITIES, net_pixel_size, z_step_of

ROW, FOV, Z, Y, X, ROT, FLIP, SIZE, SEED, ROW2, Z2 = range(11)   # columns of a sampler record (ROW2, Z2: refocusing)
BASE = ROW2                                               # columns of a record without a second slice


@dataclass
class PatchIndex:
    """The training input slices (rows), as numpy arrays."""
    fov: np.ndarray           # (n,) int64 fov_id
    z: np.ndarray             # (n,) int64 input plane
    channels: np.ndarray      # (n, 1 + C) int64 store channels: the input's, then each organelle's (-1: none)
    ranges: np.ndarray        # (n, 1 + C, 2) float64 (p_lo, p_hi) of each channel
    shape: np.ndarray         # (n, 2) int64 true H, W
    augment: np.ndarray       # (n,) bool
    tile_start: np.ndarray    # (n,) int64: row r's foreground tiles are origins[tile_start[r]:][:tile_count[r]]
    tile_count: np.ndarray
    origins: np.ndarray       # (m, 2) int64 (y, x) of the tiles
    fov_rows: np.ndarray      # (n,) int64 the rows grouped by field of view ...
    fov_start: np.ndarray     # (f,) int64 ... field of view f's rows are fov_rows[fov_start[f]:][:fov_count[f]]
    fov_count: np.ndarray
    paths: np.ndarray         # (n, 1 + C) bytes: each channel's TIFF, UTF-8 (b'' none), for TiffPatches
    keys: np.ndarray          # (n,) str: the slices' names, for messages
    # refocusing only (None otherwise): where each slice is, and which slices it pairs with
    dz: np.ndarray | None = None           # (n,) float64 slice minus its stack's best focus, in slices; NaN unknown
    z_step: np.ndarray | None = None       # (n,) float64 µm per slice; NaN unknown or a placeholder step
    pixel_size: np.ndarray | None = None   # (n,) float64 µm per pixel; NaN unknown
    study: np.ndarray | None = None        # (n,) int64
    modality: np.ndarray | None = None     # (n,) int64 index in triplets.MODALITIES
    stack_of: np.ndarray | None = None     # (n,) int64 the row's stack: a field of view's slices with the same
    stack_pos: np.ndarray | None = None    # (n,) int64   targets and tiles; the row is stack_rows[stack_start[g]:]
    stack_rows: np.ndarray | None = None   # (n,) int64   [stack_pos[r]], g = stack_of[r]
    stack_start: np.ndarray | None = None  # (s,) int64
    stack_count: np.ndarray | None = None  # (s,) int64
    meta: np.ndarray | None = None         # (n, dim) float32 encoded metadata (model.meta_features), None without
    weights: np.ndarray | None = None      # (n,) float64 sampling weight of each row; None: a field of view
    bg: np.ndarray | None = None           # (n, K) float64 input background coefficients (input_background)
                                           # uniformly, then one of its rows uniformly (row_weights)
    ff: np.ndarray | None = None           # preprocessing.flatfield: (n,) int64 the row's input plane in ff_maps
    source_ids: dict | None = None  # (field, channel) -> catalog identity for derived pixel maps
    ff_maps: object | None = None          # flatfield.Maps (ranges[:, 0] are then the corrected planes')
    window: np.ndarray | None = None       # pixel_size_um: (n,) int64 the side, in native pixels, of the window a
                                           # patch is read from (round(patch_size / scale)); None: patch_size

    def __len__(self):
        return len(self.fov)

    @property
    def refocus(self):
        return self.stack_of is not None


def patch_index(samples, tile_index, cfg, store, log=print, refocus=None, effective=None):
    """PatchIndex of the samples that are in the store (the others are left out, with a count). Targets the
    store lacks are left out of their sample; percentiles are the store's, for each pair's norm_lo / norm_hi.
    refocus (default: refocus.enabled): also where each slice is and the stacks it pairs within."""
    refocus = bool(getattr(cfg, "refocus_enabled", False)) if refocus is None else refocus
    info = store.info
    names = store.fov_ids()
    complete = store.complete()
    P = cfg.patch_size
    cols = {k: [] for k in ("fov", "z", "channels", "ranges", "shape", "augment", "tile_count", "paths", "keys",
                            "stack", "dz", "z_step", "pixel_size", "study", "modality", "sample", "q", "ff")}
    encoder = metadata_mod.encoder_of(cfg)
    maps = None
    if flatfield_of(cfg):                                 # the input planes' backgrounds (python -m preprocessing.flatfield)
        from preprocessing import flatfield as flatfield_mod
        path = flatfield_mod.default_path(cfg)
        if not path.exists():
            raise SystemExit(f"flatfield {cfg.flatfield:g}: no background maps at {path}; build them first: python -m "
                             f"preprocessing.flatfield --config <this config> --lmdb-path {cfg.lmdb_path}")
        maps = flatfield_mod.Maps(path)
        if not maps.matches(store.path, cfg.flatfield, []):
            raise SystemExit(f"{path}: flat-field maps differ from this store or correction width; rebuild them")
        log(f"lmdb: flat-field correction of the input (width {cfg.flatfield:g}), backgrounds from {path}")
    source_ids = {}
    stacks = {}
    origins = []
    windows, scales = [], {}
    not_in, small, no_target, lost, clamped = 0, 0, 0, 0, 0
    for s in samples:
        fid = names.get(fov_name(s))
        meta = store.meta(fid) if fid in complete else None
        input_plane = meta.channels.get(input_channel(s.z)) if meta else None
        if input_plane is None or (s.input_id and input_plane.file != s.input_id):
            not_in += 1
            continue
        chans, rng, paths = [input_channel(s.z)], [], [s.input]
        by_organelle = {p.organelle: p for p in s.pairs}
        for o in cfg.organelles:
            p, ch = by_organelle.get(o), TARGET_CHANNELS[o]
            ok = p is not None and ch in meta.channels and (not p.target_id or meta.channels[ch].file == p.target_id)
            if p is not None and not ok:
                lost += 1
            chans.append(ch if ok else -1)
            paths.append(p.target if ok else "")
        if all(c < 0 for c in chans[1:]):
            no_target += 1
            continue
        s = Sample(tuple(by_organelle[o] for o, ch in zip(cfg.organelles, chans[1:]) if ch >= 0))
        first = s.pairs[0]
        H, W, tiles = sample_tiles(s, tile_index, cfg)
        if (H, W) != (meta.height, meta.width):
            raise SystemExit(f"{s.key}: {meta.height} x {meta.width} in the store, {H} x {W} in the tile index "
                             "(the tile index must be at the native pixel size: tiles.native_tiles)")
        scale = scale_of(s, cfg)                          # pixel_size_um: the window is resampled to the patch
        window = P if scale == 1.0 else max(2, int(round(P / scale)))
        if window == P and (H < P or W < P):
            small += 1
            continue
        for c, ch in enumerate(chans):
            pair = first if c == 0 or chans[c] < 0 else by_organelle[cfg.organelles[c - 1]]
            if ch < 0:
                rng.append((0.0, 1.0))
                continue
            source_ids[fid, ch] = meta.channels[ch].file
            stored = meta.channels[ch].percentiles
            lo, hi = q_key(setting(pair, cfg, "norm_lo")), q_key(setting(pair, cfg, "norm_hi"))
            if lo not in stored or hi not in stored:
                raise SystemExit(f"the store has the percentiles {info.percentiles}, the run normalises with "
                                 f"{lo} / {hi}: rebuild the store with --percentiles {lo} {hi}")
            rng.append((stored[lo], stored[hi]))
        if maps is not None:                              # the input: the corrected plane's percentiles
            j = maps.find(fid, s.z, input_plane.file)
            if j is None:
                raise SystemExit(f"{s.key}: not in the flat-field maps {maps.path} (built before the store grew? "
                                 "build them again with --force)")
            rng[0] = maps.percentiles(j, setting(first, cfg, "norm_lo"), setting(first, cfg, "norm_hi"))
            cols["ff"].append(j)
        if window > min(H, W):                            # a small image: the largest window it has (a bit less
            window, clamped = min(H, W), clamped + 1      # zoomed out than the others)
        windows.append(window)
        scales.setdefault(s.study, scale)
        cols["fov"].append(fid)
        cols["z"].append(s.z)
        cols["q"].append((setting(first, cfg, "norm_lo"), setting(first, cfg, "norm_hi")))
        cols["channels"].append(chans)
        cols["ranges"].append(rng)
        cols["shape"].append((H, W))
        cols["augment"].append(bool(setting(first, cfg, "augment")))
        cols["tile_count"].append(len(tiles))
        cols["paths"].append(paths)
        cols["keys"].append(s.key)
        cols["sample"].append(s)
        if effective is not None:
            effective.append(s)
        origins += [tuple(o) for o in tiles]
        if refocus:                                       # slices pair within a field of view, same targets and tiles
            if s.study >= MAX_STUDIES:
                raise SystemExit(f"study {s.study}: refocus scales are indexed by study number < {MAX_STUDIES}")
            sig = (fid, tuple(chans[1:]), np.asarray(tiles, np.int64).tobytes())   # chans[0]: this slice's plane
            cols["stack"].append(stacks.setdefault(sig, len(stacks)))
            best = s.input_best_z
            px = net_pixel_size(s, cfg)
            cols["dz"].append(float(s.z - best) if best is not None else float("nan"))
            cols["z_step"].append(z_step_of(s, cfg.refocus_placeholder_z_steps))
            cols["pixel_size"].append(px if np.isfinite(px) or not meta.pixel_size else float(meta.pixel_size))
            cols["study"].append(int(s.study))
            cols["modality"].append(MODALITIES.index(s.modality) if s.modality in MODALITIES else 0)
    for n, why in ((not_in, "not in the store"), (small, f"smaller than a {P} px patch"),
                   (no_target, "without a target in the store")):
        if n:
            log(f"lmdb: {n} of {len(samples)} input slices {why}: left out")
    if lost:
        log(f"lmdb: {lost} targets not in the store (skipped when it was built): left out of their slices")
    if not cols["fov"]:
        raise SystemExit(f"none of the {len(samples)} input slices is in the store {store.path}")
    if any(w != P for w in windows) or cfg.pixel_size_um:
        sc = np.asarray(list(scales.values()), np.float64)
        resampled = sum(1 for v in sc if v != 1.0)
        log(f"lmdb: pixel_size_um {cfg.pixel_size_um:g}: each patch is a window of round({P} / scale) native px "
            f"resized to {P} px; {resampled} of {len(sc)} studies resampled (scale {sc.min():.2f}-{sc.max():.2f}: "
            f"windows {min(windows)}-{max(windows)} px)"
            + (f"; {clamped} slices smaller than their window: the whole image's side instead" if clamped else ""))
    fov = np.asarray(cols["fov"], np.int64)
    order = np.argsort(fov, kind="stable")
    _, fov_start, fov_count = np.unique(fov[order], return_index=True, return_counts=True)
    count = np.asarray(cols["tile_count"], np.int64)
    extra = {}
    if refocus:
        stack = np.asarray(cols["stack"], np.int64)
        rows = np.argsort(stack, kind="stable")
        _, s_start, s_count = np.unique(stack[rows], return_index=True, return_counts=True)
        pos = np.empty(len(stack), np.int64)
        pos[rows] = np.arange(len(stack)) - np.repeat(s_start, s_count)
        extra = dict(dz=np.asarray(cols["dz"], np.float64), z_step=np.asarray(cols["z_step"], np.float64),
                     pixel_size=np.asarray(cols["pixel_size"], np.float64),
                     study=np.asarray(cols["study"], np.int64), modality=np.asarray(cols["modality"], np.int64),
                     stack_of=stack, stack_pos=pos, stack_rows=rows.astype(np.int64),
                     stack_start=s_start.astype(np.int64), stack_count=s_count.astype(np.int64))
    extra["source_ids"] = source_ids
    if encoder is not None:
        extra["meta"] = encoder.encode_items(cols["sample"])
    if maps is not None:
        extra["ff"], extra["ff_maps"] = np.asarray(cols["ff"], np.int64), maps
    if any(w != P for w in windows):
        extra["window"] = np.asarray(windows, np.int64)
    chans_all = np.asarray(cols["channels"], np.int64)
    sets = [{o for o, ch in zip(cfg.organelles, row[1:]) if ch >= 0} for row in chans_all]
    weights = row_weights(cols["sample"], fov, sets, cfg)
    if weights is not None:
        log("lmdb: " + mix_report(weights, [s.study for s in cols["sample"]], sets, cfg.organelles))
    ranges = np.asarray(cols["ranges"], np.float64)
    shape = np.asarray(cols["shape"], np.int64)
    if background_of(cfg):                                # the inputs' backgrounds, the divided inputs' percentiles
        extra["bg"], ranges[:, 0] = input_backgrounds(store, fov, cols["z"], shape, cols["q"], source_ids, cfg, log)
    return PatchIndex(fov=fov, z=np.asarray(cols["z"], np.int64), channels=np.asarray(cols["channels"], np.int64),
                      ranges=ranges, shape=shape,
                      augment=np.asarray(cols["augment"], bool), tile_start=np.cumsum(count) - count, tile_count=count,
                      origins=np.asarray(origins, np.int64).reshape(-1, 2), fov_rows=order.astype(np.int64),
                      fov_start=fov_start.astype(np.int64), fov_count=fov_count.astype(np.int64),
                      paths=np.asarray([[p.encode() for p in row] for row in cols["paths"]], bytes),
                      keys=np.asarray(cols["keys"], str), weights=weights, **extra)


def row_weights(samples, fov, organelle_sets, cfg):
    """Sampling weight of each row (input slice) for data_backend lmdb, whose unit is a field of view: None when
    every field of view is drawn alike and then each of its slices alike (training.study_balance and
    organelle_balance none, no rule weights). Else a field of view weighs group_weights(study_balance) over the
    groups of balance_by (a field of view counts once in its group), times the mean rule weight of its slices,
    then organelle_factors(organelle_balance) over the targets it has; its slices share that by rule weight."""
    mode = getattr(cfg, "study_balance", "none")
    omode = getattr(cfg, "organelle_balance", "none")
    rule = np.asarray([float(getattr(s, "weight", 1.0)) for s in samples], np.float64)
    if mode == "none" and omode == "none" and (rule == 1.0).all():
        return None
    ids, inv = np.unique(np.asarray(fov), return_inverse=True)
    first = np.full(len(ids), -1)
    for r in range(len(inv) - 1, -1, -1):
        first[inv[r]] = r
    groups = [tuple(value_of(samples[first[f]], k) for k in cfg.balance_by) for f in range(len(ids))]
    rule_sum = np.bincount(inv, weights=rule, minlength=len(ids))
    w = np.asarray(group_weights(groups, mode)) * rule_sum / np.bincount(inv, minlength=len(ids))
    fov_sets = [set() for _ in ids]
    for r, f in enumerate(inv):
        fov_sets[f] |= organelle_sets[r]
    w = np.asarray(organelle_factors(w, fov_sets, omode), np.float64)
    share = np.divide(rule, rule_sum[inv], out=np.zeros_like(rule), where=rule_sum[inv] > 0)
    return w[inv] * share


# ============================================================================ input backgrounds (cached)
BG_CACHE = "bg-v2"                                        # change when background_fit / flattened change


def _background_job(job):
    path, readahead, fid, z, H, W, lo, hi, grid, degree = job
    raw = TileStore(path, readahead).read(fid, [input_channel(z)], 0, 0, H, W)[0]
    _, prange, params = flattened(raw, lo, hi, grid, degree)
    return params, prange


def _read_backgrounds(cache):
    """{(fov_id, z, lo, hi): (coefficients, (p_lo, p_hi))} of a cache file ({} without one)."""
    if not cache.exists():
        return {}
    with np.load(cache) as f:
        return {(int(k[0]), int(k[1]), float(k[2]), float(k[3]), str(source)): (c.copy(), (float(r[0]), float(r[1])))
                for k, source, c, r in zip(f["keys"], f["sources"], f["params"], f["ranges"])}


def _write_backgrounds(cache, known):
    keys = sorted(known)
    tmp = cache.with_suffix(f".{uuid.uuid4().hex}.tmp")         # shared by parallel runs, in pods where pids repeat
    with open(tmp, "wb") as f:
        np.savez(f, keys=np.asarray([k[:4] for k in keys], np.float64).reshape(-1, 4),
                 sources=np.asarray([k[4] for k in keys]),
                 params=np.stack([known[k][0] for k in keys]).astype(np.float64),
                 ranges=np.asarray([known[k][1] for k in keys], np.float64).reshape(-1, 2))
    tmp.replace(cache)


def input_backgrounds(store, fov, z, shape, q, source_ids, cfg, log=print):
    """(coefficients (n, K) float64, percentiles (n, 2)) of input slices (fov_id, z) of the store (true shapes
    `shape`, each normalised at its percentiles q = (norm_lo, norm_hi)): each slice's background (images.
    background_fit) and the percentiles of the slice divided by it (images.flattened, on the whole slice). Each slice
    is read once: the results are cached in cache_dir, keyed by the store and the background settings; parallel runs
    (training.cv) wait for the one building it and add only what they lack."""
    grid, degree = background_of(cfg)
    tag = hashlib.md5(json.dumps(dict(store=store.path, grid=grid, degree=degree, version=BG_CACHE),
                                 sort_keys=True).encode()).hexdigest()[:10]
    cache = cfg.resolve(cfg.cache_dir) / f"background_{tag}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    keys = [(int(f), int(zz), float(lo), float(hi), source_ids[f, input_channel(zz)])
            for f, zz, (lo, hi) in zip(fov, z, q)]
    hw = {k: (int(H), int(W)) for k, (H, W) in zip(keys, shape)}
    with open(cache.with_suffix(".lock"), "w") as lock:
        try:
            if fcntl:
                fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError as e:                              # a file system without locks: each run builds what it lacks
            log(f"input background: no lock on {lock.name} ({e}): building without it")
        known = _read_backgrounds(cache)
        todo = sorted(set(keys) - set(known))
        if todo:
            workers = 4 * cfg.num_workers                 # the other runs wait on the lock; 0: in this process
            log(f"input background: reading {len(todo)} input slices from the store, "
                f"{f'{workers} processes' if workers else 'in this process'} ({len(known)} cached in {cache.name})")
            jobs = [(store.path, bool(cfg.lmdb_readahead), *k[:2], *hw[k], *k[2:4], grid, degree) for k in todo]
            step = max(1, len(todo) // 20)
            with contextlib.ExitStack() as stack:
                # spawned, not forked: as the tile index (tiles.build_tile_index)
                results = (stack.enter_context(ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context(
                    "spawn"))).map(_background_job, jobs, chunksize=8) if workers else map(_background_job, jobs))
                for i, (k, res) in enumerate(zip(todo, results), 1):
                    known[k] = res
                    if i % step == 0 or i == len(todo):
                        log(f"  input background: {i}/{len(todo)}")
            _write_backgrounds(cache, known)
    params = np.stack([known[k][0] for k in keys]).astype(np.float64)
    return params, np.asarray([known[k][1] for k in keys], np.float64).reshape(-1, 2)


def grid_index(samples, store, cfg):
    """A tile index (tiles.build_tile_index's format) from the store's shapes, with every tile of the training grid
    (no foreground filter): to check or benchmark without reading every target first."""
    names, out = store.fov_ids(), {}
    for s in samples:
        meta = store.meta(names[fov_name(s)]) if fov_name(s) in names else None
        if meta is None:
            continue
        for p in s.pairs:
            out[tile_index_key(p, cfg)] = {"H": meta.height, "W": meta.width,
                                     "origins": train_tiles(meta.height, meta.width, cfg.train_tile, cfg.train_stride)}
    return out


def in_store(samples, store):
    """The samples whose field of view is complete in the store."""
    names, complete = store.fov_ids(), store.complete()
    filtered = []
    for sample in samples:
        fid = names.get(fov_name(sample))
        channels = store.meta(fid).channels if fid in complete else {}
        image = channels.get(input_channel(sample.z))
        if image and (not sample.input_id or image.file == sample.input_id):
            pairs = tuple(p for p in sample.pairs if (target := channels.get(TARGET_CHANNELS[p.organelle]))
                          and (not p.target_id or target.file == p.target_id))
            if pairs:
                filtered.append(Sample(pairs))
    return filtered


# ============================================================================ which patches
class PatchSampler(Sampler):
    """The patches of each epoch, drawn in the main process: item idx of epoch e comes from
    np.random.default_rng([seed, e, idx]) alone, whatever the number of workers. Weighting: a field of view
    uniformly, then one of its input slices uniformly; or each slice by index.weights. Each item is an int64 array
    (k, 9): row, fov_id, z, y, x, rot, flip, size, seed: a size x size window inside its tile's range and inside
    the true shape (size: patch_size, or drawn by aug.size), and the seed of the input augmentation (0: none).
    p0 (refocusing, an index with stacks): (k, 11), also row2, z2 of a second slice of the row's stack, drawn
    uniformly among its other slices, or the row itself with probability p0 (or if it is alone).
    set_epoch(e) as DistributedSampler; without it, each pass over the sampler is the next epoch.
    Without aug and weights, the draws are those of the sampler before them (the same patches for a seed)."""

    def __init__(self, index, num_samples, seed, patch_size, train_tile, patches_per_image, epoch=0, p0=None,
                 aug=None):
        self.index, self.num_samples, self.seed = index, int(num_samples), int(seed)
        self.patch_size, self.train_tile, self.k = int(patch_size), int(train_tile), int(patches_per_image)
        self.epoch = int(epoch)
        if p0 is not None and not index.refocus:
            raise ValueError("pairs of slices need a PatchIndex built with refocus=True")
        self.p0 = None if p0 is None else float(p0)
        self.aug = aug or Augment()
        self.cum = None
        if index.weights is not None:
            self.cum = np.cumsum(np.asarray(index.weights, np.float64))
            if not self.cum[-1] > 0:
                raise ValueError("every sampling weight is 0")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.num_samples

    def partner(self, r, rng):
        """Row of another slice of row r's stack (uniform), or r itself with probability p0 (or if it is alone)."""
        ix = self.index
        g = ix.stack_of[r]
        count = ix.stack_count[g]
        if count == 1 or rng.random() < self.p0:
            return int(r)
        j = int(rng.integers(count - 1))
        return int(ix.stack_rows[ix.stack_start[g] + j + (j >= ix.stack_pos[r])])

    def item(self, epoch, idx):
        ix, P = self.index, self.patch_size
        rng = np.random.default_rng([self.seed, epoch, idx])
        if self.cum is None:
            f = rng.integers(len(ix.fov_start))
            r = ix.fov_rows[ix.fov_start[f] + rng.integers(ix.fov_count[f])]
        else:
            r = min(int(np.searchsorted(self.cum, rng.random() * self.cum[-1], side="right")), len(self.cum) - 1)
        H, W = ix.shape[r]
        pair = ()
        if self.p0 is not None:
            r2 = self.partner(r, rng)
            pair = (r2, ix.z[r2])
        zoom = self.aug.zoom and ix.augment[r]
        photo = (self.aug.photometric or self.aug.elastic) and ix.augment[r]   # a seed for the patch's draws
        base = P if ix.window is None else int(ix.window[r])   # pixel_size_um: the window of a patch, native px
        out = np.empty((self.k, BASE + len(pair)), np.int64)
        for n in range(self.k):
            ty, tx = ix.origins[ix.tile_start[r] + rng.integers(ix.tile_count[r])]
            Q = self.aug.size(rng, base, min(max(self.train_tile, base), H, W)) if zoom else min(base, H, W)
            span = self.train_tile - Q                    # >= 0: the window inside its tile; < 0: covering it
            oy, ox = rng.integers(min(span, 0), max(span, 0) + 1, size=2)
            rot, flip = (int(rng.integers(4)), int(rng.random() < 0.5)) if ix.augment[r] else (0, 0)
            seed = int(rng.integers(1, 2 ** 62)) if photo else 0
            out[n] = (r, ix.fov[r], ix.z[r], max(0, min(ty + oy, H - Q)), max(0, min(tx + ox, W - Q)), rot, flip, Q,
                      seed, *pair)
        return out

    def __iter__(self):
        epoch, self.epoch = self.epoch, self.epoch + 1
        for idx in range(self.num_samples):
            yield self.item(epoch, idx)


# ============================================================================ reading them
class _Patches(Dataset):
    def __init__(self, index, patch_size, aug=None):
        self.index, self.P = index, int(patch_size)
        self.aug = aug or Augment()

    def __len__(self):
        return len(self.index)

    variance_cache = mask_cache = lmsf_cache = None       # variance.VarianceCache of make_loader (None: off)

    def _target_maps(self, cache, r, chans):
        """[whole-image map of each target channel of row r (None: no target)] from a variance.VarianceCache, or
        None without the cache."""
        if cache is None:
            return None
        ix = self.index
        return [cache.get(self.store, int(ix.fov[r]), int(ch), ix.shape[r], ix.ranges[r, c],
                          ix.source_ids[ix.fov[r], ch]) if ch >= 0 else None
                for c, ch in enumerate(chans) if c > 0]

    def flat(self, a, r, y, x):
        """Input window `a` of row r at (y, x), divided by the same window of its background (input_background or
        preprocessing.flatfield; unchanged without)."""
        ix = self.index
        if ix.ff is not None:
            return ix.ff_maps.correct(int(ix.ff[r]), a, int(y), int(x))
        if ix.bg is None:
            return a
        H, W = ix.shape[r]
        return a.astype(np.float32) / background_window(ix.bg[r], int(H), int(W), int(y), int(x), *a.shape)

    def raw(self, rec):
        """[(1 + C, size, size) uint16 of each patch]: the input and each organelle's target under its window
        (zeros: none), before normalisation, resizing and augmentation; for a record with a second slice,
        (2 + C, size, size), its input last."""
        raise NotImplementedError

    def __getitem__(self, rec):
        rec = np.asarray(rec)
        raw = self.raw(rec)
        ix, r, P = self.index, int(rec[0, ROW]), self.P
        r2 = int(rec[0, ROW2]) if rec.shape[1] > ROW2 else None
        chans = ix.channels[r]
        xs, ys, x2s, vs = [], [], [], []
        # preprocessing.target_variance / lmsf_target / segmentation_mask (variance.py): whole-image maps, cached
        var_maps, clean = self._target_maps(self.variance_cache, r, chans), self._target_maps(self.lmsf_cache, r, chans)
        fg = None if self.mask_cache is None else self.mask_cache.get(self.store, int(ix.fov[r]), int(chans[0]),
                                                                      ix.shape[r], ix.ranges[r, 0],
                                                                      ix.source_ids[ix.fov[r], chans[0]])
        for n, (y0, x0, rot, flip, Q, seed) in enumerate(rec[:, [Y, X, ROT, FLIP, SIZE, SEED]]):
            Q, y0, x0 = int(Q), int(y0), int(x0)
            a = normalize(self.flat(raw[n][0], r, y0, x0), *map(float, ix.ranges[r, 0]))
            b = np.zeros((len(chans) - 1, Q, Q), np.float32)
            for c in range(1, len(chans)):
                if chans[c] >= 0:
                    b[c - 1] = (normalize(raw[n][c], *map(float, ix.ranges[r, c])) if clean is None else
                                clean[c - 1][y0:y0 + Q, x0:x0 + Q])          # lmsf_target: the cleaned target
            a2 = None if r2 is None else normalize(self.flat(raw[n][len(chans)], r2, y0, x0),
                                                   *map(float, ix.ranges[r2, 0]))
            f = None if fg is None else np.array(fg[y0:y0 + Q, x0:x0 + Q], np.float32)
            v = None if var_maps is None else np.stack([np.zeros((Q, Q), np.float32) if m is None else
                                                        m[y0:y0 + Q, x0:x0 + Q] for m in var_maps])
            if Q != P:                                    # aug_scale: the window, resized to the patch
                a, b = augment_mod.resize(a, P), augment_mod.resize(b, P)
                a2 = None if a2 is None else augment_mod.resize(a2, P)
                f = None if f is None else (augment_mod.resize(f, P) >= 0.5).astype(np.float32)
                v = None if v is None else augment_mod.resize(v, P)
            if ix.augment[r]:                             # as dataset.TrainPatches
                a, b = np.rot90(a, int(rot)), np.rot90(b, int(rot), axes=(1, 2))
                a2 = None if a2 is None else np.rot90(a2, int(rot))
                f = None if f is None else np.rot90(f, int(rot))
                v = None if v is None else np.rot90(v, int(rot), axes=(1, 2))
                if flip:
                    a, b = a[:, ::-1], b[:, :, ::-1]
                    a2 = None if a2 is None else a2[:, ::-1]
                    f = None if f is None else f[:, ::-1]
                    v = None if v is None else v[:, :, ::-1]
            if seed:                                      # elastic_prob: input, targets and maps alike; then the
                params = self.aug.params(np.random.default_rng(int(seed)))   # input alone (aug_blur, ...), both
                if "elastic_seed" in params:                                 # slices alike
                    a, b, a2, f, v = augment_mod.elastic([a, b, a2, f, v], params["elastic_seed"], self.aug,
                                                         nearest=(False, False, False, True, False))
                a = augment_mod.apply(a, params)
                a2 = None if a2 is None else augment_mod.apply(a2, params)
            xs.append(np.ascontiguousarray(a[None] if f is None else np.stack([a, f])))
            ys.append(np.ascontiguousarray(b))
            if a2 is not None:
                x2s.append(np.ascontiguousarray(a2))
            if v is not None:
                vs.append(np.ascontiguousarray(np.clip(v, 0, 1)))
        mask = torch.from_numpy((chans[1:] >= 0).astype(np.float32))
        x, y = torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))
        if vs:                                            # target_variance: the L1's pixel weights
            item = {"x": x, "y": y, "mask": mask, "variance": torch.from_numpy(np.stack(vs))}
            if ix.meta is not None:
                item["meta"] = torch.from_numpy(ix.meta[r])
            return item
        if r2 is None:
            return (x, y, mask) if ix.meta is None else (x, y, mask, torch.from_numpy(ix.meta[r]))
        return {"x": x, "y": y, "mask": mask, "x2": torch.from_numpy(np.stack(x2s)[:, None]),
                "dz": torch.tensor(float(ix.dz[r])), "dd": torch.tensor(float(ix.z[r2] - ix.z[r])),
                "z_step": torch.tensor(float(ix.z_step[r])), "z_known": torch.tensor(bool(np.isfinite(ix.dz[r]))),
                "pixel_size": torch.tensor(float(ix.pixel_size[r])), "study": torch.tensor(int(ix.study[r])),
                "modality": torch.tensor(int(ix.modality[r]))}


class LmdbPatches(_Patches):
    """Patches from the tiled store. The LMDB environment is opened in the worker that reads, on its first item;
    readahead: see TileStore."""

    def __init__(self, index, store_path, patch_size, readahead=False, aug=None):
        super().__init__(index, patch_size, aug)
        self.store = TileStore(store_path, readahead)     # lazy: nothing is opened here

    def raw(self, rec):
        chans = self.index.channels[int(rec[0, ROW])]
        have = np.flatnonzero(chans >= 0)
        second = rec.shape[1] > ROW2
        if second:                                        # the second slice's input plane, in the same read
            have = np.append(have, len(chans))
            chans = np.append(chans, input_channel(int(rec[0, Z2])))
        out = []
        for fid, y, x, Q in rec[:, [FOV, Y, X, SIZE]]:
            a = np.zeros((len(chans), int(Q), int(Q)), np.uint16)
            a[have] = self.store.read(int(fid), chans[have], int(y), int(x), int(Q), int(Q))
            out.append(a)
        return out


class TiffPatches(_Patches):
    """The same patches from the TIFFs, read as dataset.TrainPatches reads them (the strips under the patches,
    else the whole image)."""

    def raw(self, rec):
        r = int(rec[0, ROW])
        paths, (H, W) = self.index.paths[r], self.index.shape[r]
        if rec.shape[1] > ROW2:                           # the second slice's input, last
            paths = np.append(paths, self.index.paths[int(rec[0, ROW2])][0])
        spans = [(int(y), int(y) + int(Q)) for y, Q in rec[:, [Y, SIZE]]]
        out = [np.zeros((len(paths), int(Q), int(Q)), np.uint16) for Q in rec[:, SIZE]]
        for c, path in enumerate(paths):
            if not path:
                continue
            path = path.decode()
            a = read_strips(path, spans)
            a = read_2d(path) if a is None else a
            if a.shape != (H, W):
                raise ValueError(f"{path}: shape {a.shape}, the store's {(H, W)}")
            for n, (y, x, Q) in enumerate(rec[:, [Y, X, SIZE]]):
                out[n][c] = a[y:y + Q, x:x + Q]
        return out


def make_loader(samples, tile_index, cfg, start=0, log=print, effective=None):
    """The training DataLoader of data_backend lmdb (same batches as train.make_loader's: batch_images items of
    patches_per_image patches), from epoch `start` on."""
    path = cfg.resolve(cfg.lmdb_path)
    refocus = bool(getattr(cfg, "refocus_enabled", False))
    store = TileStore(path)
    try:
        index = patch_index(samples, tile_index, cfg, store, log, refocus=refocus, effective=effective)
    finally:
        store.close()                                     # the workers open their own
    aug = Augment.of(cfg)
    how = ("a field of view uniformly, then one of its slices" if index.weights is None else
           f"weighted: study_balance {cfg.study_balance} over {'/'.join(cfg.balance_by) or 'nothing'}, "
           f"organelle_balance {cfg.organelle_balance}, rule weights")
    log(f"lmdb: training from {path}: {len(index)} input slices of {len(index.fov_start)} fields of view, each item "
        f"{how}; augmentation: flips/rotations {'on' if index.augment.any() else 'off'}, {aug.describe()}"
        + (f"; transfer-function swap within the batch, λ ~ U(0, {cfg.aug_otf:g}) on a share {cfg.aug_p:g}"
           if getattr(cfg, "aug_otf", 0) and cfg.augment else ""))
    if refocus:
        alone = int((index.stack_count == 1).sum())
        log(f"lmdb: refocusing: each slice paired with another of its stack ({len(index.stack_count)} stacks"
            + (f", {alone} of a single slice: paired with itself" if alone else "")
            + f"), or with itself with probability p0 = {cfg.refocus_p0:g}")
    sampler = PatchSampler(index, cfg.samples_per_epoch or len(index), cfg.seed, cfg.patch_size, cfg.train_tile,
                           cfg.patches_per_image, epoch=start, p0=cfg.refocus_p0 if refocus else None, aug=aug)
    ds = LmdbPatches(index, path, cfg.patch_size, cfg.lmdb_readahead, aug)
    if cfg.target_variance or cfg.segmentation_mask or cfg.lmsf_target:
        from preprocessing.variance import VarianceCache   # scipy: only where it is used
    if cfg.target_variance:
        ds.variance_cache = VarianceCache(cfg.resolve(cfg.variance_cache), cfg.variance_radius)
    if cfg.segmentation_mask:
        ds.mask_cache = VarianceCache(cfg.resolve(cfg.variance_cache), cfg.mask_radius, "mask")
    if cfg.lmsf_target:
        ds.lmsf_cache = VarianceCache(cfg.resolve(cfg.variance_cache), cfg.lmsf_radius, "lmsf", cfg.lmsf_threshold)
    return DataLoader(ds, batch_size=cfg.batch_images,
                      sampler=sampler, num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
                      drop_last=True, generator=torch.Generator().manual_seed(cfg.seed), persistent_workers=cfg.num_workers > 0)
