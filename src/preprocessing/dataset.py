"""What the model is fed: random training patches, sampling weights, and fixed validation patches.

Training takes a random patch_size crop of a kept tile (see tiles.py), with random flips / 90 degree rotations
(what the official pix2pix notebook did with the 512 px tiles it was given), and with preprocessing.aug_* a random
zoom and blur, contrast, brightness, gamma and noise of the input (augment.py). Sampling weights: study_balance over
the groups of balance_by, then organelle_balance over the targets (balance_weights).

Reading is the slow part, so a training item reads as little as it can: the patch positions are drawn first, the
patches are cut from the raw image and normalised alone (normalisation is pointwise), and with the catalog's
stored percentiles only the TIFF strips under the patches are decoded. The result is the same as normalising the
whole image and cropping it.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing import augment as augment_mod
from preprocessing import metadata as metadata_mod
from preprocessing.augment import Augment
from preprocessing import flatfield as flatfield_mod
from preprocessing.images import (background_of, flatfield_of, flattened, load_sample, normalize, percentiles, ranges,
                                  read_2d, read_strips, resample, scale_of, setting)
from preprocessing.pairs import value_of
from preprocessing.tiles import foreground_tiles, pad_min, sample_tiles


class TrainPatches(Dataset):
    """Item i = `patches_per_image` random patches of sample i: input (k, 1, P, P), targets (k, C, P, P) in [0, 1]
    with one channel per organelle of cfg.organelles, and mask (C,): 1 for the targets the sample has, 0 for the
    others (their channel is zeros; the losses leave it out). Several patches per image read, because reading
    a 2048x2048 TIFF costs far more than a training step. With model.meta_features, also meta (dim,): the input's
    encoded metadata (preprocessing/metadata.py)."""

    def __init__(self, samples, tile_index, cfg):
        self.samples, self.index, self.cfg = samples, tile_index, cfg
        self.bad = 0
        enc = metadata_mod.encoder_of(cfg)
        self.meta = enc.encode_items(samples) if enc is not None else None
        self.aug = Augment.of(cfg)

    def __len__(self):
        return len(self.samples)

    def _raw(self, path, prange, scale, spans, shape, lo, hi, background=None, flatfield=0.0):
        """The raw image ready for cropping (resampled, padded to at least a tile) and its (p_lo, p_hi). With the
        percentiles known and no resampling, only the rows in `spans` are read. background (the input's, (grid,
        degree) of input_background) or flatfield > 0 (flatfield.py): the whole image, divided by its background,
        and the result's percentiles."""
        c = self.cfg
        if background:
            a, prange, _ = flattened(read_2d(path), lo, hi, *background)
            return pad_min(resample(a, scale) if scale != 1.0 else a, c.train_tile), prange
        if flatfield:
            raw = flatfield_mod.correct(read_2d(path), flatfield)
            prange = percentiles(raw, lo, hi)
            return pad_min(resample(raw, scale) if scale != 1.0 else raw, c.train_tile), prange
        if prange is not None and scale == 1.0 and spans:
            a = read_strips(path, spans)
            if a is not None:
                if a.shape != shape:
                    raise ValueError(f"{path}: shape {a.shape}, its target {shape}")
                return a, prange
        raw = read_2d(path)
        prange = prange or percentiles(raw, lo, hi)
        return pad_min(resample(raw, scale) if scale != 1.0 else raw, c.train_tile), prange

    def _patches(self, i, rng):
        c, sample = self.cfg, self.samples[i]
        first = sample.pairs[0]
        H, W, origins = sample_tiles(sample, self.index, c)
        P = c.patch_size
        augment = setting(first, c, "augment")
        zoom, photo = augment and self.aug.zoom, augment and (self.aug.photometric or self.aug.elastic)
        picks = []                              # (y, x, rotation, flip, window size, input augmentation) of each patch
        for j in rng.integers(len(origins), size=c.patches_per_image):
            ty, tx = origins[j]
            Q = self.aug.size(rng, P, c.train_tile) if zoom else P   # (the image is padded to at least a tile)
            oy, ox = rng.integers(c.train_tile - Q + 1, size=2)
            k, flip = (int(rng.integers(4)), bool(rng.random() < 0.5)) if augment else (0, False)
            picks.append((ty + oy, tx + ox, k, flip, Q, self.aug.params(rng) if photo else None))
        spans = [(y, y + Q) for y, _, _, _, Q, _ in picks] if H >= c.train_tile and W >= c.train_tile else None
        scale = scale_of(sample, c)
        x, x_range = self._raw(sample.input, ranges(first, c)[0], scale, spans, (H, W),
                               setting(first, c, "norm_lo"), setting(first, c, "norm_hi"), background_of(c),
                               flatfield_of(c))
        targets = {}
        for p in sample.pairs:
            targets[p.organelle] = self._raw(p.target, ranges(p, c)[1], scale, spans, (H, W),
                                             setting(p, c, "norm_lo"), setting(p, c, "norm_hi"))
            if targets[p.organelle][0].shape != x.shape:
                raise ValueError(f"{p.key}: input {x.shape} != {p.organelle} target {targets[p.organelle][0].shape}")
        channels = [targets.get(o) for o in c.organelles]
        xs, ys = [], []
        for py, px, k, flip, Q, params in picks:
            a = normalize(x[py:py + Q, px:px + Q], *x_range)
            b = np.zeros((len(channels), Q, Q), np.float32)
            for j, t in enumerate(channels):
                if t is not None:
                    b[j] = normalize(t[0][py:py + Q, px:px + Q], *t[1])
            if Q != P:                                    # aug_scale: the window, resized to the patch
                a, b = augment_mod.resize(a, P), augment_mod.resize(b, P)
            if augment:
                a, b = np.rot90(a, k), np.rot90(b, k, axes=(1, 2))
                if flip:
                    a, b = a[:, ::-1], b[:, :, ::-1]
            if params and "elastic_seed" in params:      # elastic_prob: input and targets alike
                a, b = augment_mod.elastic([a, b], params["elastic_seed"], self.aug)
            a = augment_mod.apply(a, params)              # the input alone (aug_blur, ...); nothing without params
            xs.append(np.ascontiguousarray(a))
            ys.append(np.ascontiguousarray(b))
        mask = torch.tensor([t is not None for t in channels], dtype=torch.float32)
        return torch.from_numpy(np.stack(xs)[:, None]), torch.from_numpy(np.stack(ys)), mask

    def __getitem__(self, i):
        # DataLoader seeds torch differently in every worker and epoch; derive numpy's generator from it
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 62, (1,)).item()))
        for _ in range(5):
            try:
                item = self._patches(i, rng)
                return item if self.meta is None else (*item, torch.from_numpy(self.meta[i]))
            except Exception as e:                        # one bad file must not kill a 10-hour run
                self.bad += 1
                print(f"[data] skipping {self.samples[i].key}: {type(e).__name__}: {e}", flush=True)
                if self.bad > self.cfg.max_bad_files:
                    raise RuntimeError(f"more than {self.cfg.max_bad_files} unreadable files in one worker") from e
                i = int(rng.integers(len(self.samples)))
        raise RuntimeError("5 unreadable files in a row")


POWER = {"none": 0.0, "sqrt": 0.5, "equal": 1.0}


def group_weights(groups, mode):
    """1 / n^power for each item of a group of n: none = every item alike | sqrt = a group is drawn ~sqrt(its
    size) | equal = every group as often."""
    power = POWER[mode]
    if not power:
        return [1.0] * len(groups)
    n = Counter(groups)
    return [1.0 / n[g] ** power for g in groups]


def organelle_factors(weights, organelle_sets, mode):
    """The weights, each times max over the item's organelles o of (M_max / M_o)^power, where M_o is the weight of
    the items with o's target: rare organelles (LMC1: tubulin, actin) are drawn more often. none = unchanged |
    sqrt | equal = each organelle about as often as the commonest (an item counts for its rarest organelle, so
    the commonest still gains from items that also have a rare one)."""
    power = POWER[mode]
    if not power:
        return list(weights)
    mass = Counter()
    for w, s in zip(weights, organelle_sets):
        for o in s:
            mass[o] += w
    top = max(mass.values(), default=0.0)
    return [w * max(((top / mass[o]) ** power for o in s if mass[o] > 0), default=1.0)
            for w, s in zip(weights, organelle_sets)]


def mix_report(weights, studies, organelle_sets, organelles):
    """What a sampler draws: each organelle's share of the draws (whose targets include it) and the largest
    studies' shares."""
    w = np.asarray(weights, np.float64)
    total = w.sum()
    if total <= 0:
        return "training mix: every sampling weight is 0"
    org = {o: sum(x for x, s in zip(w, organelle_sets) if o in s) / total for o in organelles}
    by_study = Counter()
    for x, st in zip(w, studies):
        by_study[st] += x
    top = by_study.most_common(4)
    return ("training mix (share of the draws): " + ", ".join(f"{o} {100 * v:.1f}%" for o, v in org.items())
            + f"; {len(by_study)} studies, the largest " + ", ".join(f"{s} {100 * v / total:.1f}%" for s, v in top))


def balance_weights(pairs, fields, mode, organelles=(), organelle_mode="none"):
    """Sampling weight of each pair (an input slice: preprocessing.pairs.Sample) so that big groups don't drown the
    small ones. Groups are the combinations of `fields` (e.g. ['study'], ['cell_line'], ['study', 'modality']),
    weighted by group_weights(mode); then organelle_factors(organelle_mode) over the targets of `organelles` each
    pair has. Times the weight the preprocessing rules gave the pair."""
    w = [g * getattr(p, "weight", 1.0)
         for g, p in zip(group_weights([tuple(value_of(p, f) for f in fields) for p in pairs], mode), pairs)]
    if POWER[organelle_mode]:
        w = organelle_factors(w, [organelles_of(p, organelles) for p in pairs], organelle_mode)
    return w


def organelles_of(sample, organelles):
    """The organelles of `organelles` whose target the sample has."""
    have = set(getattr(sample, "organelles", ()) or ())
    return {o for o in organelles if o in have}


def val_patches(samples, cfg, log=print):
    """Fixed validation patches (centre crops of the tiles with signal in any target), loaded once:
    X (N, 1, P, P), Y (N, C, P, P), mask M (N, C) and keys."""
    c = cfg
    off = (c.train_tile - c.patch_size) // 2

    def crop(img, ty, tx):
        return img[ty + off:ty + off + c.patch_size, tx + off:tx + off + c.patch_size]

    def one(sample):
        try:
            x, ys = load_sample(sample, c)
        except Exception as e:
            return sample, None, f"{type(e).__name__}: {e}"
        origins, seen = [], set()                         # tiles with signal in any target (the first's first)
        for p in sample.pairs:
            for o in foreground_tiles(ys[p.organelle], c.train_tile, c.train_stride, setting(p, c, "fg_thresh"),
                                      setting(p, c, "min_fg")):
                if o not in seen:
                    seen.add(o)
                    origins.append(o)
        if not origins:
            return sample, None, "no foreground tile"
        xp = pad_min(x, c.train_tile)
        if c.segmentation_mask:
            from preprocessing.variance import foreground_mask
            fp = pad_min(foreground_mask(x, c.mask_radius), c.train_tile)
        yp = {o: pad_min(y, c.train_tile) for o, y in ys.items()}
        pick = np.linspace(0, len(origins) - 1, min(c.val_tiles_per_image, len(origins))).round().astype(int)
        crops = []
        for ty, tx in (origins[j] for j in sorted(set(pick))):
            y = np.zeros((len(c.organelles), c.patch_size, c.patch_size), np.float32)
            for j, o in enumerate(c.organelles):
                if o in yp:
                    y[j] = crop(yp[o], ty, tx)
            a = crop(xp, ty, tx)
            crops.append((np.stack([a, crop(fp, ty, tx)]) if c.segmentation_mask else a[None], y))
        return sample, crops, None

    X, Y, M, keys = [], [], [], []
    with ThreadPoolExecutor(max(1, c.num_workers)) as pool:
        for sample, crops, err in pool.map(one, samples):
            if err:
                log(f"  val: skipping {sample.key}: {err}")
                continue
            mask = [o in sample.organelles for o in c.organelles]
            for k, (x, y) in enumerate(crops):
                X.append(x); Y.append(y); M.append(mask); keys.append(f"{sample.key}#{k}")
    if not X:
        raise SystemExit("no validation patches (all val images unreadable or empty)")
    return (torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y)),
            torch.tensor(M, dtype=torch.bool), keys)
