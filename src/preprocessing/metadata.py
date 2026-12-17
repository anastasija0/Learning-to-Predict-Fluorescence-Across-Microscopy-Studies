"""The input image's acquisition metadata, as the generator sees it (model.meta_features).

The catalog has, for every file, what the scraper read from its OME-XML (file_meta): pixel size, z step,
objective, immersion, microscope, detector, exposure, and pixel statistics. A run with model.meta_features
conditions its generator on some of these, the input's (never the target's: a prediction is made from the
transmitted-light image and what its own file says). Each value is encoded into a vector, and FiLM layers
(model/conditioning.py) scale and shift the generator's features with it.

Encoding (MetaEncoder, fitted on the run's training images, kept in its config.yaml as model.meta_encoder):
    num, log   a number (log10 for log): standardised with the training set's mean and std, plus a 1 / 0 flag
               "unknown" (missing in the catalog)
    cat        one-hot over the values the training set has, plus one slot "unknown" (missing, or a value the
               training set didn't have: e.g. the microscope of a validation study)
model.meta_drop replaces each value by "unknown" at random during training, so that the model learns what to do
without it. With a split by study, categorical values such as the microscope are mostly new on the validation
and test studies: numbers (pixel size, NA, magnification) carry over, names don't.

At inference (python -m inference.predict) the same values are read from the input file's OME-XML.

    python -m preprocessing.metadata --dataset lmc1      # the features, and how much of the catalog has them
"""
from __future__ import annotations

import argparse
import math
import sqlite3

import numpy as np

# name: (kind, file_meta column (None: from the pair itself), what it is)
FEATURES = {
    "modality": ("cat", None, "transmitted-light modality: BF | PC | DIC (from the file name)"),
    "pixel_size": ("log", "phys_x", "µm per pixel"),
    "z_step": ("log", "phys_z", "µm between the stack's slices"),
    "objective_mag": ("log", "objective_mag", "objective magnification"),
    "objective_na": ("num", "objective_na", "objective numerical aperture"),
    "immersion": ("cat", "immersion", "objective immersion: air, oil, water, ..."),
    "refractive_index": ("num", "refractive_index", "refractive index of the immersion medium"),
    "working_distance": ("log", "working_distance", "objective working distance"),
    "manufacturer": ("cat", "microscope_manufacturer", "microscope manufacturer"),
    "microscope": ("cat", "microscope_model", "microscope model"),
    "objective": ("cat", "objective_model", "objective model"),
    "detector": ("cat", "detector_model", "camera / detector model"),
    "exposure": ("log", "exposure_time", "exposure time of the input"),
    "sharpness": ("log", "norm_variance", "variance / mean of the input image (the dataset's focus measure)"),
    "cell_line": ("cat", None, "cell line (the input's biological_entity annotation)"),
}
RECOMMENDED = ["modality", "pixel_size", "z_step", "objective_mag", "objective_na", "immersion", "refractive_index",
               "sharpness"]
# the features a Pair already carries (from the train_pairs view): the others are read from file_meta
PAIR_ATTRIBUTES = {"modality": "modality", "pixel_size": "pixel_size", "z_step": "z_step",
                   "objective_mag": "objective_mag", "objective_na": "objective_na", "immersion": "immersion",
                   "microscope": "microscope", "sharpness": "sharpness", "cell_line": "cell_line"}
CLIP = 5.0                                                # standardised numbers are clipped to ±CLIP


def check_names(names):
    unknown = [n for n in names if n not in FEATURES]
    if unknown:
        raise ValueError(f"unknown metadata {unknown}; choose from {list(FEATURES)}")
    if len(set(names)) != len(names):
        raise ValueError(f"a metadata feature is listed twice: {list(names)}")
    return list(names)


def catalog_columns(names):
    """[(feature, file_meta column)] of the features that are read from file_meta (not carried by a Pair)."""
    return [(n, FEATURES[n][1]) for n in names if n not in PAIR_ATTRIBUTES]


# ============================================================================ raw values
def clean(kind, value):
    """A raw value as the encoder takes it: a positive finite number (num: any finite), a lower-case word, or
    None for unknown."""
    if value is None:
        return None
    if kind == "cat":
        text = str(value).strip().lower()
        return text or None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or (kind == "log" and v <= 0):
        return None
    return v


def raw_of(item, names):
    """{feature: raw value} of a Sample or Pair (its input's)."""
    first = item.pairs[0] if hasattr(item, "pairs") else item
    extra = dict(getattr(first, "meta", ()) or ())
    return {n: getattr(first, PAIR_ATTRIBUTES[n], None) if n in PAIR_ATTRIBUTES else extra.get(n) for n in names}


def raw_from_file(path, names, modality=None):
    """{feature: raw value} of an image file, from its OME-XML and pixels (what the scraper stores in file_meta):
    for inference on files that aren't in the catalog."""
    from preprocessing.images import length_um
    from scraping.extract.metadata import read_image
    try:
        fields, annotations = read_image(str(path))
    except Exception:
        fields, annotations = {}, []
    out = {}
    for n in names:
        if n == "modality":
            out[n] = modality
        elif n in ("pixel_size", "z_step"):
            field = FEATURES[n][1]
            out[n] = length_um(fields.get(field), fields.get(field + "_unit"))
        elif n == "cell_line":
            out[n] = next((v for kind, key, v in annotations if kind == "map" and key == "biological_entity"), None)
        else:
            out[n] = fields.get(FEATURES[n][1])
    return out


# ============================================================================ the encoder
class MetaEncoder:
    """Raw metadata -> a float32 vector (see the module docstring). spec: what fit() found, to_dict() gives it."""

    def __init__(self, spec):
        self.spec = spec
        self.features = list(spec["features"])
        self.names = [f["name"] for f in self.features]
        self.slices, start = [], 0
        for feat in self.features:
            width = len(feat["values"]) + 1 if feat["kind"] == "cat" else 2
            self.slices.append((start, start + width))
            start += width
        self.dim = start
        self.owner = np.repeat(np.arange(len(self.features)), [b - a for a, b in self.slices])   # dim -> feature
        self.missing = self.encode({})

    @classmethod
    def fit(cls, items, names):
        """The encoding of these features on the training samples (or pairs)."""
        features = []
        for n in check_names(names):
            kind = FEATURES[n][0]
            values = [clean(kind, raw_of(s, [n])[n]) for s in items]
            known = [v for v in values if v is not None]
            entry = {"name": n, "kind": kind, "known": round(len(known) / max(1, len(values)), 4)}
            if kind == "cat":
                entry["values"] = sorted(set(known))
            else:
                x = np.log10(known) if kind == "log" else np.asarray(known, float)
                entry["mean"] = float(x.mean()) if len(x) else 0.0
                entry["std"] = float(x.std()) if len(x) > 1 and x.std() > 1e-8 else 1.0
            features.append(entry)
        return cls({"version": 1, "features": features})

    def to_dict(self):
        return self.spec

    def encode(self, raw):
        """{feature: raw value} -> vector (dim,), float32; missing or unseen values are 'unknown'."""
        out = np.zeros(self.dim, np.float32)
        for feat, (a, b) in zip(self.features, self.slices):
            v = clean(feat["kind"], raw.get(feat["name"]))
            if feat["kind"] == "cat":
                out[a + feat["values"].index(v) if v in feat["values"] else b - 1] = 1.0
            elif v is None:
                out[a + 1] = 1.0
            else:
                x = math.log10(v) if feat["kind"] == "log" else v
                out[a] = float(np.clip((x - feat["mean"]) / feat["std"], -CLIP, CLIP))
        return out

    def encode_items(self, items):
        """(N, dim) float32 of samples or pairs."""
        if not len(items):
            return np.zeros((0, self.dim), np.float32)
        return np.stack([self.encode(raw_of(s, self.names)) for s in items])

    def describe(self):
        parts = []
        for feat in self.features:
            known = f"{feat.get('known', 1) * 100:.0f}% known"
            if feat["kind"] == "cat":
                parts.append(f"{feat['name']} ({len(feat['values'])} values, {known})")
            else:
                parts.append(f"{feat['name']} ({feat['kind']}, {known})")
        return ", ".join(parts)


def encoder_of(cfg):
    """The run's MetaEncoder (model.meta_encoder), or None without model.meta_features."""
    names = list(getattr(cfg, "meta_features", []) or [])
    if not names:
        return None
    spec = getattr(cfg, "meta_encoder", None) or {}
    if not spec.get("features"):
        raise SystemExit("model.meta_features is set but model.meta_encoder is empty: the encoding is fitted when "
                         "training starts (training.train), and kept in the run's config.yaml")
    enc = MetaEncoder(spec)
    if enc.names != names:
        raise SystemExit(f"model.meta_features {names} but the run's encoder is for {enc.names}: the features "
                         "can't change for a trained run")
    return enc


def encoder_for_run(cfg, train_items, log=print):
    """The encoder of a new run: fitted on its training samples, or, for a boosting stage (boost.prev), the
    previous stage's (every stage of a chain gets the same vector)."""
    if cfg.boost_prev:
        from model.boost import stage_config
        prev = stage_config(cfg.boost_prev)
        if list(prev.meta_features) != list(cfg.meta_features):
            raise SystemExit(f"boost.prev {cfg.boost_prev} has meta_features {prev.meta_features}, this stage "
                             f"{cfg.meta_features}: every stage of a chain conditions on the same metadata")
        enc = encoder_of(prev)
        log(f"metadata: the previous stage's encoding ({enc.dim} values): {enc.describe()}")
        return enc
    enc = MetaEncoder.fit(train_items, cfg.meta_features)
    log(f"metadata: the generator is conditioned on {enc.dim} values (FiLM), encoded from the training set: "
        f"{enc.describe()}")
    return enc


# ============================================================================ what the catalog has
def coverage(db, dataset):
    """{feature: (share of input files that have it, distinct values)} of a dataset's inputs in the catalog."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        n = con.execute("SELECT count(*) FROM files WHERE role = 'input' AND source_id = ?", (dataset,)).fetchone()[0]
        out = {}
        for name, (kind, col, _) in FEATURES.items():
            if col is None:
                continue
            filled, distinct = con.execute(
                f"SELECT sum(m.{col} IS NOT NULL AND m.{col} != ''), count(DISTINCT m.{col}) FROM files f "
                "JOIN file_meta m ON m.file_id = f.file_id WHERE f.role = 'input' AND f.source_id = ?",
                (dataset,)).fetchone()
            out[name] = ((filled or 0) / max(1, n), distinct)
        return n, out
    finally:
        con.close()


def main():
    from catalog import settings
    from catalog.db import dataset_name
    parser = argparse.ArgumentParser(description="The metadata features a run can condition on, and how much of "
                                                 "the catalog has them.")
    parser.add_argument("--dataset", required=True, help="lmc1 | lmc2 (or S-BIAD1047 | LMC_2026)")
    parser.add_argument("--db", default=str(settings.path("LMC_DB_PATH", "data/lmc.db")), help="the catalog")
    args = parser.parse_args()
    n, cov = coverage(args.db, dataset_name(args.dataset) or args.dataset)
    print(f"{n} input files of {args.dataset} in {args.db}")
    for name, (kind, col, what) in FEATURES.items():
        share, distinct = cov.get(name, (None, None))
        has = "from the pair" if share is None else f"{share * 100:5.1f}% known, {distinct} values"
        star = "*" if name in RECOMMENDED else " "
        print(f" {star} {name:<17} {kind:<4} {has:<28} {what}")
    print("* = what `meta_features: opt` searches (numbers and the modality carry over to new studies best)")


if __name__ == "__main__":
    main()
