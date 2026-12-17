"""Predict fluorescence images from transmitted-light images with a trained run: the challenge inference command.

    python -m inference.predict --run runs/<run> --input image.ome.tiff [more.ome.tiff ...] --out predictions/

For each input (one transmitted-light image: bright field, phase contrast or DIC, at any focal plane) it writes
one float32 TIFF per organelle the run predicts, <out>/<input name>_<Organelle>.tiff, in [0, 1] (the run's
percentile normalisation). Nothing comes from the catalog: each image is normalised with its own percentiles (a
run with input_background divides it by its own background first, as in training), and its pixel size, if the run
resamples (pixel_size_um), is read from its OME-XML.

The run's settings decide how: its generator (checkpoints/best.pt, or --checkpoint), the equivariant one exported
to plain PyTorch when model.eq_export, tiles of the patch size blended with eval_window every eval_stride, or the
whole image in one pass (--whole, or eval_whole), padded to an exact size and cropped back. A refocusing run
(refocus.enabled) predicts through E -> ẑ -> R(−ẑ) -> D_fluo, the spectral operator with the image's pixel size
(OME-XML); with refocus.modality_film it needs each input's modality, read from its name
(image_X_<BF|PC|DIC>_z<k>) or given with --modality. A run conditioned on metadata (model.meta_features) reads them
from each input's OME-XML and pixels, as the scraper read them for the catalog (missing ones count as unknown).

--run also takes an ensemble file of python -m inference.bundle (the fold models of a CV as one network): it
predicts with the first fold's settings.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import tifffile
import torch

from catalog.naming import channel_name, parse
from model.equivariant import depth_for
from model import build as build_model
from preprocessing import metadata as metadata_mod, rules as rules_mod
from preprocessing import flatfield as flatfield_mod
from preprocessing.images import (background_of, flatfield_of, flattened, normalize, percentiles, pixel_size_of,
                                  plausible_pixel_size, read_2d, resample, scale_for_file)
from training import config as config_mod
from validation.stitching import predict_image, predict_padded


def load_run(run_dir, checkpoint="best", device="auto"):
    """(model, cfg, epoch) of a run folder, with the generator of `checkpoint` (best, latest or a .pt file)."""
    from training.train import checkpoint_config, load_generator, pick_device, read_checkpoint
    run_dir = Path(run_dir)
    if not (run_dir / "config.yaml").exists():
        raise SystemExit(f"{run_dir} has no config.yaml: not a run folder")
    loaded = read_checkpoint(run_dir, checkpoint)
    cfg = checkpoint_config(config_mod.load(run_dir / "config.yaml"), loaded[0])
    device = pick_device(device if device != "auto" else cfg.device)
    model = build_model(cfg, device, inference_only=True)
    epoch = load_generator(model, run_dir, checkpoint, device, loaded)
    return model, cfg, epoch


def check_ensemble_input(first, other, run):
    keys = ("organelles", "patch_size", "norm_lo", "norm_hi", "rules", "families", "pixel_size_um",
            "input_background", "input_background_grid", "input_background_degree", "flatfield",
            "segmentation_mask", "mask_radius", "equivariant", "group")
    changed = [k for k in keys if getattr(first, k) != getattr(other, k)]
    if changed:
        raise SystemExit(f"{run}: ensemble input settings differ in {', '.join(changed)}")


@functools.lru_cache(maxsize=1)
def pair_schema():
    """Use the catalog's column names and SQLite types when interpreting a rule on one input."""
    from catalog.db import SCHEMA, VIEWS
    with contextlib.closing(sqlite3.connect(":memory:")) as con:
        con.executescript(SCHEMA.read_text())
        con.executescript(VIEWS.read_text())
        return ", ".join(f'"{name}" {kind}' for _, name, kind, *_ in con.execute("PRAGMA table_info(train_pairs)"))


def input_config(cfg, raw, pixel_size, modality=None, path=None):
    """Apply the catalog's ordered input preprocessing rules to a standalone image."""
    keys = {"norm_lo", "norm_hi", "pixel_size_um"}
    rules = [r for r in rules_mod.parse(getattr(cfg, "rules", []), rules_mod.Names(getattr(cfg, "families", {})))
             if keys.intersection(dict(r.overrides))]
    if not rules:
        return cfg

    from scraping.extract.stats import pixel_stats
    stats = pixel_stats(raw)
    fields = dict(width=raw.shape[1], height=raw.shape[0], pixel_size=pixel_size,
                  input_std=stats.get("px_std"), input_sharpness=stats.get("norm_variance"))
    fields.update({f"input_{key}": stats.get(key) for key in ("p1", "p2", "p50", "p99", "p99_8")})
    if modality:
        fields["modality"] = channel_name(modality)
    if path is not None:
        info = parse(str(path))
        fields.update({k: v for k, v in (("study_no", info["study"]), ("set_no", info["image"]), ("z", info["z"]))
                       if v is not None})
        from scraping.extract.ome import parse_ome
        from preprocessing.images import length_um
        with tifffile.TiffFile(path) as tif:
            xml = tif.pages[0].description or ""
        ome, annotations = parse_ome(xml) if "<OME" in xml else ({}, [])
        fields.update({k: ome.get(k) for k in ("microscope_model", "objective_mag", "objective_na", "immersion")})
        fields["z_step"] = length_um(ome.get("phys_z"), ome.get("phys_z_unit"))
        fields["cell_line"] = next((str(v).strip() for kind, key, v in annotations
                                    if kind == "map" and key == "biological_entity"), None)
    changes = {}
    with contextlib.closing(sqlite3.connect(":memory:")) as con:
        rules_mod.install(con)
        con.execute(f"CREATE TABLE train_pairs ({pair_schema()})")
        placeholders = ", ".join("?" for _ in fields)
        con.execute(f"INSERT INTO train_pairs ({', '.join(fields)}) VALUES ({placeholders})", list(fields.values()))

        def available(action, table, column, database, trigger):
            if action == sqlite3.SQLITE_READ and table == "train_pairs" and column and column not in fields:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        con.set_authorizer(available)
        for rule in rules:
            try:
                matches, = con.execute(f"SELECT CASE WHEN {rule.where} THEN 1 ELSE 0 END "
                                       "FROM train_pairs").fetchone()
            except sqlite3.Error as exc:
                raise ValueError(f"standalone preprocessing rule {rule.name!r} requires unavailable catalog "
                                 f"information ({exc}); supply a config with resolved input settings") from exc
            if matches:
                changes.update((k, v) for k, v in rule.overrides if k in keys)
    return cfg.replace(**changes) if changes else cfg


def predict_array(model, cfg, image, pixel_size=None, whole=None, modality=None):
    """{organelle: prediction (H, W) in [0, 1]} for one transmitted-light image (2D array, raw intensities)."""
    raw = np.asarray(image)
    cfg = input_config(cfg, raw, pixel_size, modality)
    with contextlib.ExitStack() as stack:
        if hasattr(model, "using_input") and (modality is not None or pixel_size is not None):
            net_px = cfg.pixel_size_um if (pixel_size and cfg.pixel_size_um) else pixel_size
            stack.enter_context(model.using_input(channel_name(modality) if modality else None, net_px))
        return _predict_array(model, cfg, raw, pixel_size, whole)


def _predict_array(model, cfg, raw, pixel_size, whole):
    bg = background_of(cfg)                               # input_background: divided by its own background first
    if flatfield_of(cfg):                                 # preprocessing.flatfield: as the run was trained
        raw = flatfield_mod.correct(raw, flatfield_of(cfg))
    a, prange = (flattened(raw, cfg.norm_lo, cfg.norm_hi, *bg)[:2] if bg else
                 (raw, percentiles(raw, cfg.norm_lo, cfg.norm_hi)))
    x = normalize(a, *prange)
    scale = scale_for_file(pixel_size, cfg.pixel_size_um)
    xs = normalize(resample(a, scale), *prange) if scale != 1.0 else x
    if cfg.eval_whole if whole is None else whole:
        if getattr(cfg, "arch", None) == "vqgan":
            raise ValueError("VQGAN inference requires tiles of the trained patch size")
        pred = predict_padded(model, xs, depth_for(cfg.patch_size, cfg.unet_depth))
    else:
        pred = predict_image(model, xs, cfg.patch_size, cfg.eval_stride or None, cfg.eval_batch,
                             cfg.eval_window)
    if scale != 1.0:
        pred = np.clip(np.stack([resample(c, size=x.shape) for c in pred]), 0, 1)
    return dict(zip(cfg.organelles, pred))


def modality_of(path, given=None):
    """The input's modality: `given`, else from its name (image_X_<BF|PC|DIC>_z<k>), else None."""
    return channel_name(given) if given else parse(Path(path).name)["modality"]


def output_stem(path):
    return re.sub(r"(?:\.ome)?\.tiff?$", "", Path(path).name, flags=re.IGNORECASE)


def predict_file(model, cfg, path, out_dir, whole=None, modality=None):
    """Predict one OME-TIFF and write <out_dir>/<name>_<Organelle>.tiff; returns the written paths."""
    path = Path(path)
    film = getattr(cfg, "refocus_enabled", False) and cfg.refocus_modality_film
    m = modality_of(path, modality)
    if film and m is None:
        raise SystemExit(f"{path.name}: this run needs the input's modality (refocus.modality_film): name the file "
                         "image_X_<BF|PC|DIC>_z<k>.ome.tiff or give --modality")
    px = plausible_pixel_size(pixel_size_of(str(path)))
    py = plausible_pixel_size(pixel_size_of(str(path), "Y"))
    raw = read_2d(path)
    cfg = input_config(cfg, raw, px, m, path)
    net_px = cfg.pixel_size_um if (cfg.pixel_size_um and px) else px     # µm per pixel the network sees
    with contextlib.ExitStack() as stack:
        if hasattr(model, "using_input"):
            stack.enter_context(model.using_input(m, net_px))
        if cfg.meta_features:                             # the input's own metadata, as the catalog has them
            stack.enter_context(model.using_meta(metadata_mod.raw_from_file(path, cfg.meta_features, m)))
        preds = _predict_array(model, cfg, raw, px, whole)
    stem = output_stem(path)
    written = []
    for organelle, img in preds.items():
        out = Path(out_dir) / f"{stem}_{organelle}.tiff"
        metadata = {"axes": "YX"}
        if px:
            metadata.update(PhysicalSizeX=px, PhysicalSizeXUnit="µm")
        if py:
            metadata.update(PhysicalSizeY=py, PhysicalSizeYUnit="µm")
        tifffile.imwrite(out, img.astype(np.float32), ome=True, metadata=metadata)
        written.append(out)
    return written


def main():
    parser = argparse.ArgumentParser(description="Predict fluorescence images from transmitted-light OME-TIFFs.")
    parser.add_argument("--run", required=True, help="a run folder (runs/<run>), or an ensemble file "
                                                     "(python -m inference.bundle)")
    parser.add_argument("--input", nargs="+", required=True, help="transmitted-light images (OME-TIFF)")
    parser.add_argument("--out", required=True, help="folder for the predictions")
    parser.add_argument("--checkpoint", default="best", help="best | latest | path to a .pt file")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--whole", action=argparse.BooleanOptionalAction, default=None,
                        help="predict each image in one pass (default: the run's eval_whole)")
    parser.add_argument("--modality", choices=["BF", "PC", "DIC"], default=None,
                        help="the inputs' modality, for refocus.modality_film runs and runs conditioned on it "
                             "(model.meta_features) (default: from the file names)")
    args = parser.parse_args()
    stems = [output_stem(p) for p in args.input]
    if len(set(stems)) != len(stems):
        parser.error("inputs share an output basename: use separate output directories")
    if Path(args.run).is_file():                          # an ensemble file of inference.bundle
        from inference import bundle
        model, cfg, info = bundle.load(args.run, args.device)
        epoch = f"ensemble of {len(info['folds'])} folds: " + ", ".join(str(f['epoch']) for f in info["folds"])
    else:
        model, cfg, epoch = load_run(args.run, args.checkpoint, args.device)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    print(f"{args.run}: {', '.join(cfg.organelles)} from {args.checkpoint} (epoch {epoch})"
          f"{', equivariant ' + cfg.group if cfg.equivariant else ''}"
          f"{', refocusing (' + cfg.refocus_operator + ')' if cfg.refocus_enabled else ''}")
    t0 = time.time()
    with torch.no_grad():
        for i, path in enumerate(args.input, 1):
            written = predict_file(model, cfg, path, args.out, args.whole, args.modality)
            print(f"  {i}/{len(args.input)} {Path(path).name} -> {', '.join(p.name for p in written)}")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
