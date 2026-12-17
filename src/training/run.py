"""Bookkeeping of a run folder: log, run info, metrics.csv and its curves, atomic checkpoint writes."""
from __future__ import annotations

import csv
import os
import platform
import random
import subprocess
import sys
import threading
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from training.config import ROOT  # noqa: E402
from validation.evaluate import VAL_METRICS  # noqa: E402

CSV_FIELDS = ["epoch", "lr", "loss_D", "loss_G_GAN", "loss_G_L1", "D_real", "D_fake", "loss_rec",
              *[f"val_{m}" for m in VAL_METRICS], "best", "sec"]


def csv_fields(organelles, extra=()):
    """metrics.csv columns: val_<metric> is the mean over the organelles; with several, also val_<metric>_<organelle>;
    `extra` columns before best and sec."""
    per = [] if len(organelles) == 1 else [f"val_{m}_{o.lower()}" for o in organelles for m in VAL_METRICS]
    return CSV_FIELDS[:-2] + per + list(extra) + CSV_FIELDS[-2:]


class Log:
    _lock = threading.Lock()                              # threads of one process (training.cv) share log files

    def __init__(self, path):
        self.path = path

    def __call__(self, msg=""):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
        with self._lock:
            print(line, flush=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("device=cuda but no GPU is visible")
    return torch.device(name)


def run_info(device):
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=ROOT, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                                    cwd=ROOT, timeout=10).stdout.strip())
    except Exception:
        commit, dirty = "", None
    return {"started": datetime.now().isoformat(timespec="seconds"), "host": platform.node(),
            "python": sys.version.split()[0], "torch": torch.__version__, "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "git_commit": commit, "git_dirty": dirty, "argv": sys.argv}


SHORT = {"S-BIAD1047": "lmc1", "LMC_2026": "lmc2"}         # in run folder names


def run_label(cfg):
    """<arch>_<run_name>_<dataset>[_fold<k>]: the run folder's name without its timestamp."""
    name = cfg.run_name if cfg.run_name == cfg.arch or cfg.run_name.startswith(cfg.arch + "_") \
        else f"{cfg.arch}_{cfg.run_name}"
    tag = f"_{SHORT.get(cfg.dataset, cfg.dataset)}" if cfg.dataset else ""
    fold = f"_fold{cfg.split_fold}" if cfg.split_folds else ""
    return f"{name}{tag}{fold}"


def make_run_dir(cfg):
    out = cfg.resolve(cfg.out_dir)
    run_dir = out / f"{run_label(cfg)}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_atomic(obj, path):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def publish_evaluation(stage, path):
    """Rotate the previous complete directory before publishing the fully written replacement."""
    from uuid import uuid4
    from filelock import FileLock
    history = path.parent / "evaluation_history"
    history.mkdir(exist_ok=True)
    with FileLock(str(history / ".lock")):
        if path.exists():
            backup = history / f"{path.name}_{uuid4().hex}"
            path.rename(backup)
            try:
                stage.rename(path)
            except BaseException:
                backup.rename(path)
                raise
        else:
            stage.rename(path)


def append_csv(path, row, fields=CSV_FIELDS):
    new = not path.exists()
    if not new:                                           # a resumed run of an older version: keep its columns
        with open(path, newline="") as f:
            fields = next(csv.reader(f), None) or fields
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="")
        if new:
            w.writeheader()
        w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def plot_curves(csv_path, out_path):
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    ep = [int(r["epoch"]) for r in rows]
    panels = [("generator / discriminator losses", ["loss_G_GAN", "loss_D"]),
              ("reconstruction loss (unweighted)", ["loss_rec"]),
              ("validation SSIM / PCC", ["val_ssim", "val_pcc", "val_whole_ssim", "val_whole_pcc"]),
              ("validation MAE", ["val_mae"])]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for ax, (title, keys) in zip(axes, panels):
        for k in keys:
            pts = [(e, float(r[k])) for e, r in zip(ep, rows) if r.get(k)]
            if pts:
                ax.plot(*zip(*pts), "o-" if len(pts) < 30 else "-", ms=3, label=k)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        if ax.lines:
            ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
