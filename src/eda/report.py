"""EDA of a dataset without looking at the images: per-study modality / organelle shares, optics, intensities,
focus, foreground, consistency checks and suspicious images, as files small enough to copy to a laptop.

    python3 -m eda.report --dataset S-BIAD1047                       # the catalog only: seconds
    python3 -m eda.report --dataset LMC_2026 --compute-missing --workers 16
    python3 -m eda.report --dataset S-BIAD1047 --compute-missing --sample 30   # 30 images per study and channel
    python3 -m eda.report --config configs/pix2pix_baseline/nucleus.yaml --dataset lmc1   # that run's settings

It reads the catalog (data/lmc.db, or --db-path) and the images under --data-root / LMC_DATA_ROOTS. The catalog
has pixel statistics for every image the scraper extracted; --compute-missing reads the others. The foreground of
the training targets is always measured from the images (--no-foreground skips it), with the config's norm_lo /
norm_hi, fg_thresh, min_fg, train_tile, train_stride and pixel_size_um (the preprocessing rules' per-label settings
are not applied). Like training, it brings the catalog's views and focus table up to date first; it changes nothing
else in it.

Writes to <out>/<dataset>/:
    summary.json   everything, by dataset, modality, organelle and study (see eda/summarize.py)
    studies.csv    one row per study: the main numbers
    images.csv     one row per image: catalog metadata, statistics, foreground (for plots on another machine)
    flags.csv      suspicious images, one row per image and reason
    cache.jsonl    what was read from the images (a run that is stopped continues from it)
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from eda.collect import collect
from eda.summarize import summarize
from preprocessing.split import choose_dataset
from training import config as config_mod

IMAGE_COLUMNS = ["key", "study", "fov", "role", "channel", "modality", "organelle", "z", "training_target",
                 "local", "status", "size_bytes", "dtype", "width", "height", "pixel_size", "z_step",
                 "objective_mag", "objective_na", "immersion", "microscope", "label", "cell_line", "focus_z",
                 "focus_n_z", "stats_source", "px_min", "px_max", "px_mean", "px_std", "p1", "p2", "p50", "p99",
                 "p99_8", "frac_zero", "frac_saturated", "norm_variance", "frac_above_fg", "tiles", "tiles_kept",
                 "otsu", "frac_above_otsu", "read_error"]


def print_overview(summary, log=print):
    o, c = summary["overview"], summary["coverage"]
    log(f"{summary['dataset']}: {o['studies']} studies, {o['fovs']} fields of view, {o['input_images']} input "
        f"images, {o['training_targets']} training targets ({o['size_gb']} GB listed)")
    for role in ("input", "target"):
        if role in c:
            r = c[role]
            log(f"  {role}s: {r['on_this_machine']} on this machine, statistics: {r['stats_from_catalog']} from the "
                f"catalog + {r['stats_computed']} computed, {r['without_stats']} without")
    log("  modalities: " + ", ".join(f"{m} {v['share_of_inputs']:.0%} ({len(v['studies'])} studies)"
                                     for m, v in summary["by_modality"].items()))
    log("  organelles: " + ", ".join(f"{k} {v['share_of_fovs']:.0%} of FOVs ({len(v['studies'])} studies)"
                                     for k, v in summary["by_organelle"].items()))
    for name, fg in summary["foreground"].items():
        if fg.get("measured"):
            log(f"  {name} foreground: {fg['kept_share']:.0%} of training tiles kept, {fg['no_foreground']} of "
                f"{fg['measured']} targets without any")
    issues = {k: v["count"] for k, v in summary["consistency"].items() if v["count"]}
    log(f"  consistency: {issues or 'no issues'}")
    log(f"  flags: {summary['flags'] or 'none'}")


def main():
    parser = config_mod.build_parser("EDA of a dataset from the catalog (and the images on this machine).")
    parser.add_argument("--out", default="eda", help="output folder (a subfolder per dataset)")
    parser.add_argument("--compute-missing", action="store_true",
                        help="read the images the catalog has no pixel statistics for")
    parser.add_argument("--no-foreground", action="store_true", help="don't measure the training targets' foreground")
    parser.add_argument("--sample", type=int, default=0,
                        help="read at most this many images per study and channel (0 = all)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="processes reading images")
    args = parser.parse_args()
    cfg = config_mod.from_args(args)
    choose_dataset(cfg)
    out = Path(args.out) / cfg.dataset
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    df, file_counts = collect(cfg, out, args.compute_missing, not args.no_foreground, args.sample, args.workers)
    settings = {"db": str(cfg.resolve(cfg.db_path)), "studies": cfg.studies or "all",
                "compute_missing": args.compute_missing, "sample": args.sample,
                "foreground": None if args.no_foreground else
                {k: getattr(cfg, k) for k in ("norm_lo", "norm_hi", "fg_thresh", "min_fg", "train_tile",
                                              "train_stride", "pixel_size_um")},
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    summary, studies, flags = summarize(df, file_counts, cfg.dataset, settings)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    studies.to_csv(out / "studies.csv", index=False)
    df[[c for c in IMAGE_COLUMNS if c in df.columns]].to_csv(out / "images.csv", index=False)
    flags.to_csv(out / "flags.csv", index=False)
    print_overview(summary)
    print(f"saved {out}/summary.json, studies.csv, images.csv, flags.csv ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
