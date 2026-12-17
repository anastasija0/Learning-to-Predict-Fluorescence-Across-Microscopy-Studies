"""Training tiles: where in an image the training patches may be cut from.

Each normalised image is cut into a regular grid of train_tile x train_tile tiles inside the image (the last
row / column flush with the edge, so no tile is mirrored padding), and tiles whose target is nearly empty are
dropped (fewer than min_fg pixels above fg_thresh). Which tiles each target keeps is cached in cache_dir, keyed
by the target's catalog id (source/rel_path), so the cache stays valid when the data moves to another folder.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import uuid
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from preprocessing.images import file_revision, load_image, ranges, scale_of, setting
from preprocessing.pairs import Sample


def pad_to(img, Hp, Wp):
    ph, pw = Hp - img.shape[0], Wp - img.shape[1]
    return np.pad(img, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else img


def pad_min(img, tile):
    """Pad only images smaller than a tile (training tiles never reach into padding otherwise)."""
    return pad_to(img, max(img.shape[0], tile), max(img.shape[1], tile))


def grid_starts(n, tile, stride):
    """Tile starts along one axis: a regular grid inside [0, n), plus one tile flush with the far edge,
    so the whole image is covered without mirrored padding."""
    if n <= tile:
        return [0]
    starts = list(range(0, n - tile + 1, stride))
    if starts[-1] + tile < n:
        starts.append(n - tile)
    return starts


def train_tiles(H, W, tile, stride):
    return [(y, x) for y in grid_starts(H, tile, stride) for x in grid_starts(W, tile, stride)]


def foreground_tiles(target, tile, stride, fg_thresh, min_fg):
    """Training tiles (inside the image) with at least min_fg of target pixels above fg_thresh."""
    t = pad_min(target, tile)
    return [(y, x) for y, x in train_tiles(*t.shape, tile, stride)
            if (t[y:y + tile, x:x + tile] > fg_thresh).mean() >= min_fg]


# ============================================================================ tile index (cached)
def _tiles_of(args):
    key, path, lo, hi, prange, scale, tile, stride, fg_thresh, min_fg = args
    try:
        t = load_image(path, lo, hi, prange, scale)
        return key, {"H": t.shape[0], "W": t.shape[1],
                     "origins": foreground_tiles(t, tile, stride, fg_thresh, min_fg)}
    except Exception as e:                                # an unreadable target: its pairs are dropped
        return key, {"error": f"{type(e).__name__}: {e}"}


TARGET_SETTINGS = ("norm_lo", "norm_hi", "fg_thresh", "min_fg", "pixel_size_um")   # what the tiles depend on


def tile_key(pair, cfg):
    """The target's key in the tile index: its id, plus the settings preprocessing rules changed for it."""
    changed = [(k, v) for k, v in pair.overrides if k in TARGET_SETTINGS and v != getattr(cfg, k)]
    if setting(pair, cfg, "pixel_size_um"):
        scale = scale_of(pair, cfg)
        if scale != 1.0:
            changed.append(("scale", scale))
    return (pair.target_id or pair.target) + ("?" + "&".join(f"{k}={v}" for k, v in changed) if changed else "")


def _targets(items):
    """The pairs of samples (or pairs as given)."""
    return [p for item in items for p in (item.pairs if hasattr(item, "pairs") else (item,))]


def native_tiles(cfg):
    """Whether the tile index is at each image's native pixel size: data_backend lmdb, whose store holds the images
    as they are and resamples each patch's window when it reads it (patches.py), so pixel_size_um doesn't change
    which tiles hold cells, nor the cache of the index."""
    return getattr(cfg, "data_backend", "") == "lmdb"


def build_tile_index(pairs, cfg, log=print, native=None):
    """{target id: {H, W, origins}} for the targets of `pairs` (H, W: the target's size at the training pixel
    size; native (default: native_tiles(cfg)): at its own pixel size, train_tile native pixels per tile). The
    foreground filter only depends on the target, which all z-slices of a field of view share, so each target is
    read once and the result cached."""
    native = native_tiles(cfg) if native is None else native
    params = dict(lo=cfg.norm_lo, hi=cfg.norm_hi, tile=cfg.train_tile, stride=cfg.train_stride,
                  fg_thresh=cfg.fg_thresh, min_fg=cfg.min_fg, grid="inner-v2", key="id",
                  pixel_size_um=0.0 if native else cfg.pixel_size_um, stored_percentiles=cfg.norm_from_catalog)
    tag = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
    cache = cfg.resolve(cfg.cache_dir) / f"tiles_{tag}.json"
    index = json.loads(cache.read_text()) if cache.exists() else {}
    first = {}                                            # one pair per target (and settings), to read it from
    for p in _targets(pairs):
        first.setdefault(tile_key(p, cfg), p)
    revisions = {}
    for key, pair in first.items():
        try:
            revision = file_revision(pair.target)
        except OSError:
            revision = None
        bounds = ranges(pair, cfg)[1]
        revisions[key] = [revision, list(bounds) if bounds is not None else None, scale_of(pair, cfg)]
    todo = sorted(key for key in first if revisions[key][0] is None
                  or revisions[key] != index.get(key, {}).get("revision"))
    if todo:
        log(f"tile index: reading {len(todo)} targets ({len(index)} cached in {cache.name})")
        jobs = [(key, p.target, setting(p, cfg, "norm_lo"), setting(p, cfg, "norm_hi"), ranges(p, cfg)[1],
                 1.0 if native else scale_of(p, cfg), cfg.train_tile, cfg.train_stride, setting(p, cfg, "fg_thresh"),
                 setting(p, cfg, "min_fg"))
                for key, p in ((key, first[key]) for key in todo)]
        workers = max(1, cfg.num_workers)
        # spawned, not forked: a fork inherits torch's OpenMP thread pool once torch has run, and resampling
        # (torch) in the child then hangs
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, (path, entry) in enumerate(pool.map(_tiles_of, jobs, chunksize=4), 1):
                entry["revision"] = revisions[path]
                index[path] = entry
                if i % 200 == 0 or i == len(todo):
                    log(f"  tile index: {i}/{len(todo)}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        # parallel runs (training.cv, also in pods of their own, where pids repeat) share the cache
        from filelock import FileLock
        with FileLock(str(cache) + ".lock"):
            merged = json.loads(cache.read_text()) if cache.exists() else {}
            for key in todo:
                if "error" in index[key]:
                    merged.pop(key, None)
                else:
                    merged[key] = index[key]
            tmp = cache.with_suffix(f".{uuid.uuid4().hex}.tmp")
            tmp.write_text(json.dumps(merged))
            tmp.replace(cache)
    errors = {k: v["error"] for k, v in index.items() if "error" in v and k in first}
    for path, err in list(errors.items())[:10]:
        log(f"  unreadable target {path}: {err}")
    return index


def keep_with_tiles(samples, index, cfg, log=print):
    """Samples without the targets that have no foreground tile (or are unreadable); samples left without any
    target are dropped."""
    kept, dropped = [], 0
    for s in samples:
        pairs = tuple(p for p in _targets([s]) if index.get(tile_key(p, cfg), {}).get("origins"))
        dropped += len(_targets([s])) - len(pairs)
        if pairs:
            kept.append(s if not hasattr(s, "pairs") or len(pairs) == len(s.pairs) else Sample(pairs))
    if dropped:
        log(f"dropped {dropped} targets without a foreground tile (or unreadable); {len(kept)} of {len(samples)} "
            "input slices left")
    return kept


def sample_tiles(sample, index, cfg):
    """(H, W, origins) of a sample: the training tiles of any of its targets (the first target's in its order,
    then the others' new ones), at the training pixel size."""
    entries = [index[tile_key(p, cfg)] for p in _targets([sample])]
    H, W = entries[0]["H"], entries[0]["W"]
    if any((e["H"], e["W"]) != (H, W) for e in entries):
        raise ValueError(f"{sample.key}: targets of different sizes {[(e['H'], e['W']) for e in entries]}")
    origins, seen = [], set()
    for e in entries:
        for o in e["origins"]:
            if tuple(o) not in seen:
                seen.add(tuple(o))
                origins.append(o)
    return H, W, origins
