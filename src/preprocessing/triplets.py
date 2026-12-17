"""Pairs of slices of one stack for the refocusing model (refocus.enabled): what TrainPatches gives, plus another
slice of the same stack and where both are.

An item is a dict: x (k, 1, P, P) patches of the input slice I_z, y (k, C, P, P) its targets, mask (C,) as
TrainPatches gives them; x2 (k, 1, P, P) the same patches (same crops, same flips and rotations) of another slice
I_{z+δ} of the same stack (same study, field of view and modality), drawn uniformly from the stack in both
directions, or the input itself with probability refocus.p0; and
    dz       input slice minus the stack's best focus (transmitted light, organisers' table), in slices; NaN if unknown
    dd       second slice minus input slice, in slices
    z_step   µm per slice; NaN where the catalog has none or a placeholder (refocus.placeholder_z_steps): those
             studies get a learned scale (model/refocus.py)
    z_known  whether dz is known (the focus loss and teacher forcing need it)
    pixel_size  µm per pixel at the network's resolution (pixel_size_um if the run resamples); NaN if unknown
    study, modality (index in MODALITIES)

TrainPatches is used as it is: the second slice is cut by calling it again with the same random generator state
(its tiles come from the targets, which all slices of a stack share), and a per-item cache keeps the targets from
being read twice.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch

from preprocessing.dataset import TrainPatches, val_patches
from preprocessing.images import plausible_pixel_size, scale_of, setting
from preprocessing.tiles import sample_tiles

MODALITIES = ("BF", "PC", "DIC")                          # FiLM's modality index
MAX_STUDIES = 256                                         # the learned µm-per-slice scales, indexed by study number


def stack_key(sample):
    return (sample.source, sample.study, sample.set_no, sample.modality)


def z_step_of(sample, placeholders):
    """µm per slice of a sample's stack, or NaN when unknown or a placeholder."""
    step = sample.z_step
    if step is None or not math.isfinite(step) or step <= 0 or any(abs(step - p) < 1e-9 for p in placeholders):
        return float("nan")
    return float(step)


def net_pixel_size(sample, cfg):
    """µm per pixel of a sample's input as the network sees it: the run's pixel_size_um if it resamples the image,
    else its own pixel size; NaN if unknown."""
    first = sample.pairs[0] if hasattr(sample, "pairs") else sample
    target = setting(first, cfg, "pixel_size_um")
    if target and scale_of(first, cfg) != 1.0:
        return float(target)
    px = plausible_pixel_size(first.pixel_size)            # an implausible value (a placeholder) is unknown
    if target and px and abs(px - target) < 1e-9:           # already at the training pixel size
        return float(target)
    return float(px) if px else float("nan")


def where(sample, partner, cfg):
    """The tensors of an item that say where its two slices are."""
    placeholders = cfg.refocus_placeholder_z_steps
    best = sample.input_best_z
    if sample.study >= MAX_STUDIES:
        raise ValueError(f"study {sample.study}: refocus scales are indexed by study number < {MAX_STUDIES}")
    return {"dz": torch.tensor(float(sample.z - best) if best is not None else float("nan")),
            "dd": torch.tensor(float(partner.z - sample.z)),
            "z_step": torch.tensor(z_step_of(sample, placeholders)),
            "z_known": torch.tensor(best is not None),
            "pixel_size": torch.tensor(net_pixel_size(sample, cfg)),
            "study": torch.tensor(int(sample.study)),
            "modality": torch.tensor(MODALITIES.index(sample.modality) if sample.modality in MODALITIES else 0)}


class TripletPatches(TrainPatches):
    """TrainPatches whose items also hold another slice of the same stack (see the module docstring)."""

    def __init__(self, samples, tile_index, cfg):
        super().__init__(samples, tile_index, cfg)
        self.stacks = defaultdict(list)
        for i, s in enumerate(samples):
            self.stacks[stack_key(s)].append(i)
        self._memo = None

    def _raw(self, path, prange, scale, spans, shape, lo, hi, background=None, flatfield=0.0):
        if self._memo is None:
            return super()._raw(path, prange, scale, spans, shape, lo, hi, background, flatfield)
        key = (path, prange, scale, tuple(spans) if spans else None, shape, lo, hi, background, flatfield)
        if key not in self._memo:
            self._memo[key] = super()._raw(path, prange, scale, spans, shape, lo, hi, background, flatfield)
        return self._memo[key]

    def partner(self, i, rng):
        """Another slice of sample i's stack (uniform), or i itself with probability p0 (or if it's alone)."""
        stack = self.stacks[stack_key(self.samples[i])]
        if len(stack) == 1 or rng.random() < self.cfg.refocus_p0:
            return i
        j = int(rng.integers(len(stack) - 1))
        others = [k for k in stack if k != i]
        return others[j]

    def _same_tiles(self, i, j):
        return sample_tiles(self.samples[i], self.index, self.cfg) == sample_tiles(self.samples[j], self.index, self.cfg)

    def _patches(self, i, rng):
        j = self.partner(i, rng)
        if j != i and not self._same_tiles(i, j):         # targets differ (a rule dropped one): no common crops
            j = i
        seed = int(rng.integers(2 ** 62))
        self._memo = {}
        try:
            x, y, mask = super()._patches(i, np.random.default_rng(seed))
            x2 = x if j == i else super()._patches(j, np.random.default_rng(seed))[0]
        finally:
            self._memo = None
        return {"x": x, "y": y, "mask": mask, "x2": x2,
                **where(self.samples[i], self.samples[j], self.cfg)}


def make_dataset(samples, tile_index, cfg):
    """The training dataset of a config: TripletPatches with refocus.enabled, else TrainPatches."""
    return TripletPatches(samples, tile_index, cfg) if cfg.refocus_enabled else TrainPatches(samples, tile_index, cfg)


# ============================================================================ validation stacks
def pick_stacks(samples, n_stacks, n_slices):
    """Up to n_stacks stacks (spread over the sorted stack keys) and up to n_slices of each (spread over z,
    with the best focus where known)."""
    stacks = defaultdict(list)
    for s in samples:
        stacks[stack_key(s)].append(s)
    keys = sorted((k for k, v in stacks.items() if len(v) > 1), key=str)
    if not keys or n_stacks == 0:
        return []
    keys = [keys[i] for i in sorted(set(np.linspace(0, len(keys) - 1, min(n_stacks, len(keys))).round().astype(int)))]
    picked = []
    for k in keys:
        slices = sorted(stacks[k], key=lambda s: s.z)
        idx = set(np.linspace(0, len(slices) - 1, min(n_slices, len(slices))).round().astype(int))
        best = slices[0].input_best_z
        if best is not None:
            near = min(range(len(slices)), key=lambda i: abs(slices[i].z - best))
            if near not in idx:
                idx.discard(min(idx, key=lambda i: abs(slices[i].z - best)))
                idx.add(near)
        picked += [slices[i] for i in sorted(idx)]
    return picked


def val_stacks(samples, cfg, log=print):
    """Fixed patches of a few validation stacks, the same crops in every slice of a stack: X (N, 1, P, P),
    Y (N, C, P, P), M (N, C), keys, and per patch its group (stack and crop: the patches of one group are one place
    at several z) and where it is (dz, z, z_step, z_known, study, modality, pixel_size). None without such stacks."""
    picked = pick_stacks(samples, cfg.refocus_val_stacks, cfg.refocus_val_slices)
    if not picked:
        log("refocus diagnostics: no validation stack with several slices")
        return None
    X, Y, M, keys = val_patches(picked, cfg, log)
    by_key = {s.key: s for s in picked}
    groups, info = {}, defaultdict(list)
    for key in keys:
        name, crop = key.rsplit("#", 1)
        s = by_key[name]
        groups.setdefault((stack_key(s), crop), len(groups))
        info["group"].append(groups[(stack_key(s), crop)])
        info["z"].append(float(s.z))
        for k, v in where(s, s, cfg).items():
            if k != "dd":
                info[k].append(v)
    out = {"X": X, "Y": Y, "M": M, "keys": keys, "group": torch.tensor(info["group"]), "z": torch.tensor(info["z"])}
    out.update({k: torch.stack(info[k]) for k in ("dz", "z_step", "z_known", "study", "modality", "pixel_size")})
    log(f"refocus diagnostics: {len(keys)} patches of {len(groups)} places in {len({k[0] for k in groups})} "
        f"validation stacks")
    return out
