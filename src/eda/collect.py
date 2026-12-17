"""The per-image table of a dataset: one row per input slice and per target image, with what the catalog knows
(study, field of view, modality / organelle, z, optics, label, cell line, best focus, pixel statistics) and what
the images on this machine add:

  - pixel statistics of the images the catalog has none for (--compute-missing), as the scraper computes them;
  - the foreground of every training target (the image training uses as the target: LMC1's best-focus image, the
    slice of an LMC2 target z-stack at the organelle's best focus), measured as training sees it: the image
    normalised with norm_lo / norm_hi (clipped to [0, 1]) at the training pixel size, then
      frac_above_fg    share of pixels above fg_thresh
      tiles, tiles_kept  training tiles (train_tile, train_stride) and those with >= min_fg pixels above fg_thresh
                       (tiles.py: only those are trained on)
      otsu, frac_above_otsu  Otsu's threshold of the same image (Otsu 1979) and the share above it: a data-driven
                       foreground to compare fg_thresh with. On an almost empty target both thresholds split noise.

What is read from the images is cached (cache.jsonl in the output folder, one line per image), so a run that is
stopped continues where it was, and a later run only reads new images or images whose foreground settings changed.
"""
from __future__ import annotations

import json
import multiprocessing
import random
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from catalog import db as catalog_db
from catalog import focus
from preprocessing.images import normalize, percentiles, resample
from preprocessing.pairs import _local_path, roots_for
from preprocessing.tiles import foreground_tiles, pad_min, train_tiles
from scraping.extract.ome import parse_ome
from scraping.extract.stats import pixel_stats

STATS = ("px_min", "px_max", "px_mean", "px_std", "p1", "p2", "p50", "p99", "p99_8", "frac_zero", "frac_saturated",
         "norm_variance")
FOREGROUND = ("frac_above_fg", "tiles", "tiles_kept", "otsu", "frac_above_otsu")
# file_meta / OME field -> column of the table
META = {"dtype": "dtype", "size_x": "width", "size_y": "height", "phys_x": "pixel_size", "phys_z": "z_step",
        "objective_mag": "objective_mag", "objective_na": "objective_na", "immersion": "immersion",
        "microscope_model": "microscope", "fluor": "fluor"}

META_UM = {k + "_um" if k in ("phys_x", "phys_z") else k: v for k, v in META.items()}

FILES_SQL = f"""
SELECT f.file_id, f.rel_path, f.location, f.role, f.modality, f.organelle, f.z_index AS z, f.status,
       f.size_bytes, f.sha256, f.set_pk, st.study_no AS study, a.set_no AS fov,
       {', '.join(f'm.{k} AS {v}' for k, v in META_UM.items())},
       {', '.join(f'm.{s}' for s in STATS)},
       fo.best_z AS focus_z, fo.n_z AS focus_n_z
FROM files f
LEFT JOIN studies st         ON st.study_pk = f.study_pk
LEFT JOIN acquisition_sets a ON a.set_pk = f.set_pk
LEFT JOIN file_meta_um m     ON m.file_id = f.file_id
LEFT JOIN focus fo           ON fo.study_no = st.study_no AND fo.set_no = a.set_no
                            AND fo.channel = coalesce(f.modality, f.organelle)
WHERE f.source_id = ? AND f.role IN ('input', 'target')
"""


# ============================================================================ the catalog
def refresh(db, log=print):
    """Bring the catalog's views and focus table up to date, as training does (no image data is changed)."""
    con = catalog_db.connect(db)
    try:
        focus.sync(con, log)
    finally:
        con.close()


def catalog_table(db, dataset):
    """(per-image DataFrame of the dataset from the catalog, {role / status counts of every file of it})."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query(FILES_SQL, con, params=(dataset,))
        cells = dict(con.execute("""SELECT a.file_id, trim(a.value) FROM file_annotations a JOIN files f
                                    ON f.file_id = a.file_id WHERE f.source_id = ? AND a.kind = 'map'
                                    AND a.key = 'biological_entity'""", (dataset,)).fetchall())
        sharpest = {(s, c): z for s, c, z in con.execute("SELECT set_pk, channel, z_index FROM sharpest_slice")}
        counts = {f"{role}/{status}": n for role, status, n in con.execute(
            "SELECT role, status, count(*) FROM files WHERE source_id = ? GROUP BY role, status", (dataset,))}
    finally:
        con.close()
    df["key"] = dataset + "/" + df["rel_path"]
    df["channel"] = df["modality"].fillna(df["organelle"])
    df["label"] = df["fluor"].str.strip().str.lower()
    df["cell_line"] = df["file_id"].map(cells)
    df["stats_source"] = np.where(df["p2"].notna(), "catalog", None)
    # the image training uses as the target: LMC1's single image, or the slice of an LMC2 stack at best focus
    best = df["focus_z"].where(df["focus_z"].notna(),
                               pd.Series([sharpest.get((s, c)) for s, c in zip(df["set_pk"], df["channel"])],
                                         index=df.index, dtype="float"))
    df["training_target"] = (df["role"] == "target") & (df["z"].isna() | (df["z"] == best))
    return df, counts


def locate(df, dataset, data_roots):
    """Add `path`: where each image is on this machine ('' if it isn't)."""
    roots = roots_for(dataset, data_roots)
    df["path"] = [_local_path(rel, loc, roots) for rel, loc in zip(df["rel_path"], df["location"].fillna(""))]
    df["local"] = df["path"] != ""
    return df


# ============================================================================ reading images
def foreground(raw, s):
    """The foreground numbers of one target image (see the module docstring), with the settings `s`."""
    from skimage.filters import threshold_otsu
    lo, hi = percentiles(raw, s["norm_lo"], s["norm_hi"])
    t = normalize(resample(raw, s["scale"]) if s["scale"] != 1.0 else raw, lo, hi)
    padded = pad_min(t, s["tile"])
    kept = foreground_tiles(t, s["tile"], s["stride"], s["fg_thresh"], s["min_fg"])
    otsu = float(threshold_otsu(t)) if t.max() > t.min() else None
    return {"frac_above_fg": float((t > s["fg_thresh"]).mean()),
            "tiles": len(train_tiles(*padded.shape, s["tile"], s["stride"])), "tiles_kept": len(kept),
            "otsu": otsu, "frac_above_otsu": float((t > otsu).mean()) if otsu is not None else None}


def measure(job):
    """Read one image: its statistics and metadata (job['stats']) and / or its foreground (job['fg'])."""
    out = {"key": job["key"]}
    try:
        with tifffile.TiffFile(job["path"], is_ome=False) as tif:
            xml = tif.pages[0].description or ""
            pixels = tif.series[0].asarray()
        if job.get("stats"):
            fields = parse_ome(xml)[0] if "<OME" in xml else {}
            from preprocessing.images import length_um
            for k in ("phys_x", "phys_z"):
                fields[k] = length_um(fields.get(k), fields.get(k + "_unit"))
            fields.update(pixel_stats(pixels))
            fields["dtype"] = str(pixels.dtype)
            out["stats"] = {k: fields.get(k) for k in (*STATS, *META)}
        if job.get("fg"):
            raw = np.squeeze(pixels)
            raw = raw.reshape(-1, *raw.shape[-2:])[0] if raw.ndim > 2 else raw
            out["fg"] = foreground(raw, job["fg"])
            out["fg_settings"] = job["fg"]
    except Exception as e:                                # an unreadable image is reported, not fatal
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def read_cache(path):
    """{key: merged cache entry} of cache.jsonl (later lines win)."""
    cache = {}
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:                  # a line cut off when a run was stopped
                continue
            previous = cache.setdefault(entry["key"], {})
            if "error" not in entry:
                previous.pop("error", None)
            previous.update(entry)
    return cache


def fg_settings(cfg, pixel_size):
    """The foreground settings training uses for a target of this pixel size."""
    scale = pixel_size / cfg.pixel_size_um if cfg.pixel_size_um and pixel_size and pixel_size > 0 else 1.0
    return {"norm_lo": cfg.norm_lo, "norm_hi": cfg.norm_hi, "fg_thresh": cfg.fg_thresh, "min_fg": cfg.min_fg,
            "tile": cfg.train_tile, "stride": cfg.train_stride, "scale": round(float(scale), 6)}


def plan_jobs(df, cache, cfg, compute_missing, with_foreground, sample=0, seed=0):
    """The images to read: those without statistics (compute_missing) and the training targets without an
    up-to-date foreground; with `sample`, at most that many per study and channel."""
    jobs = {}
    for r in df.itertuples():
        if not r.local:
            continue
        have = cache.get(r.key, {})
        want_stats = compute_missing and r.stats_source is None and "stats" not in have
        settings = fg_settings(cfg, r.pixel_size if pd.notna(r.pixel_size) else None) \
            if with_foreground and r.training_target else None
        want_fg = settings is not None and have.get("fg_settings") != settings
        if want_stats or want_fg:
            jobs[r.key] = {"key": r.key, "path": r.path, "stats": want_stats, "fg": settings if want_fg else None,
                           "group": (r.study, r.channel)}
    if sample:
        rng, by_group = random.Random(seed), {}
        for job in jobs.values():
            by_group.setdefault(job["group"], []).append(job)
        jobs = {j["key"]: j for group in by_group.values() for j in rng.sample(group, min(sample, len(group)))}
    for job in jobs.values():
        del job["group"]
    return list(jobs.values())


def run_jobs(jobs, cache_path, workers=1, log=print):
    """Read the images of `jobs` (in worker processes), appending each result to the cache as it comes."""
    if not jobs:
        return
    start, done, last = time.time(), 0, 0.0
    with open(cache_path, "a") as cache:
        def keep(result):
            nonlocal done, last
            cache.write(json.dumps(result) + "\n")
            cache.flush()
            done += 1
            if time.time() - last > 30 or done == len(jobs):
                last = time.time()
                rate = done / max(last - start, 1e-9)
                log(f"  read {done}/{len(jobs)} images, {rate:.1f}/s, about {(len(jobs) - done) / rate / 60:.0f} "
                    "min left")

        if workers <= 1:
            for job in jobs:
                keep(measure(job))
        else:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                for result in pool.map(measure, jobs, chunksize=8):
                    keep(result)


def apply_cache(df, cache, cfg=None, with_foreground=True):
    """Fill the table from the cache: statistics where the catalog had none, foreground, read errors."""
    for col in (*FOREGROUND, "read_error"):
        df[col] = None
    idx = {k: i for i, k in enumerate(df["key"])}
    for key, entry in cache.items():
        i = idx.get(key)
        if i is None:
            continue
        row = df.index[i]
        if "stats" in entry and df.at[row, "stats_source"] is None:
            for field, value in entry["stats"].items():
                col = META.get(field, field)
                if col in df.columns and (pd.isna(df.at[row, col]) if col not in STATS else True):
                    df.at[row, col] = value
            df.at[row, "stats_source"] = "computed"
        px = df.at[row, "pixel_size"]
        if ("fg" in entry and with_foreground and df.at[row, "training_target"]
                and (cfg is None or entry.get("fg_settings") == fg_settings(cfg, px if pd.notna(px) else None))):
            for col in FOREGROUND:
                df.at[row, col] = entry["fg"].get(col)
        if "error" in entry:
            df.at[row, "read_error"] = entry["error"]
    df["label"] = df["fluor"].astype("string").str.strip().str.lower()
    return df


def collect(cfg, out_dir, compute_missing=False, with_foreground=True, sample=0, workers=1, log=print):
    """The per-image table of cfg.dataset and the catalog's file counts."""
    db = cfg.resolve(cfg.db_path)
    if not db.exists():
        raise SystemExit(f"database {db} not found")
    refresh(db, log)
    df, counts = catalog_table(db, cfg.dataset)
    if df.empty:
        raise SystemExit(f"the catalog has no images of {cfg.dataset}")
    if cfg.studies:
        df = df[df["study"].isin(cfg.studies)].reset_index(drop=True)
    df = locate(df, cfg.dataset, [str(cfg.resolve(r)) for r in cfg.data_root])
    log(f"{cfg.dataset}: {len(df)} images in the catalog, {int(df['local'].sum())} on this machine, "
        f"{int(df['stats_source'].notna().sum())} with pixel statistics in the catalog")
    cache_path = Path(out_dir) / "cache.jsonl"
    cache = read_cache(cache_path)
    jobs = plan_jobs(df, cache, cfg, compute_missing, with_foreground, sample)
    if jobs:
        log(f"reading {len(jobs)} images ({sum(bool(j['stats']) for j in jobs)} for statistics, "
            f"{sum(bool(j['fg']) for j in jobs)} for the foreground) with {workers} workers")
        run_jobs(jobs, cache_path, workers, log)
        cache = read_cache(cache_path)
    return apply_cache(df, cache, cfg, with_foreground), counts
