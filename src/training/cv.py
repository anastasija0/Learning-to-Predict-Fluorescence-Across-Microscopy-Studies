"""K-fold cross-validation and model comparison: trains every (architecture, fold), in parallel if asked, then
summarises them (mean ± std over the folds, and the paired difference of two architectures fold by fold).

    # 5 folds of pix2pix and of the U-Net, two at a time on GPUs 0 and 1 (any training flag can be added)
    python -m training.cv --config configs/pix2pix_baseline/nucleus.yaml --dataset lmc1 --folds 5 \\
        --archs pix2pix unet --jobs 2 --gpus 0 1 --early-stop-patience 20

    # no CV: one run of each architecture on the usual train / val / test split, side by side
    python -m training.cv --config configs/pix2pix_baseline/nucleus.yaml --dataset lmc1 --folds 0 --archs pix2pix unet --jobs 2

    # several pods: each trains some folds into the same folder (shared disk), then summarise (and --ensemble,
    # which waits until every fold is finished)
    python -m training.cv --config ... --folds 5 --run-folds 0 1 2 --cv-dir runs/cv_nucleus_lmc1_5fold
    # the pod stopped (12 h): the same command with --cv-dir <that folder> skips the finished runs and resumes the
    # interrupted ones from their checkpoints/latest.pt
    python -m training.cv --summarize runs/cv_nucleus_lmc1_5fold
    # the K fold models of an architecture as one (mean of their predictions), on the test set
    python -m training.cv --ensemble runs/cv_nucleus_lmc1_5fold [--archs unet]
    # only some folds trained (a screening round's 3 of 5; the test set is the same in every fold): theirs
    python -m training.cv --ensemble runs/lmc2_screen_loss --partial

    # refocusing: each fold pretrains (pretrain.yaml), then trains joint from its own pretrained generator
    python -m training.cv --config configs/refocus_pointwise/joint.yaml \
        --pretrain configs/refocus_pointwise/pretrain.yaml --dataset lmc1 --folds 5

    # boosting (boost.stages, or --boost-stages): each fold trains stage 1, then stage 2 on top of it (its frozen
    # best.pt), ...; stage k's runs are <run_name>_boost<k> and summarise as <arch>_boost<k> next to <arch>, with
    # the paired difference fold by fold when two are compared (--folds 0: the chain on one split)
    python -m training.cv --config configs/pix2pix_equivariant/nucleus.yaml --dataset lmc1 --folds 5 --boost-stages 2
    # ... or on top of a finished CV: its runs are stage 1 (not trained again), stage 2 goes into the same folder
    python -m training.cv --config <the CV's config> --dataset lmc1 --folds 5 --boost-stages 2 --cv-dir runs/<cv>


How the folds are made: preprocessing/split.py (the test set is the same as without folds; the other groups are
dealt into K folds; fold k validates, the rest trains). Each fold run is an ordinary training run (training.train
with --split-folds K --split-fold k): best.pt and early stopping use its validation fold, the final evaluation
scores the test set (eval_best/) and the validation fold's whole images (eval_best_val/).

The CV folder holds:
    config.yaml            the settings every run starts from (+ --arch, --split-fold per run)
    config_pretrain.yaml   with --pretrain: those of the pretraining runs (a fold's joint run gets --init-from its
                           pretraining run)
    folds.json             which groups / studies validate in each fold
    logs/<run>.log         each run's output
    <arch>_..._fold<k>_*/  the runs (see training/train.py)
    cv_summary.csv / .json per run, per architecture (mean ± std over folds, median best epoch), paired differences;
                           columns test_* / val_* (eval_best, eval_best_val)
    eval_ensemble_<arch>/  with --ensemble

Reporting: the validation-fold scores are the CV estimate (slightly optimistic: the same fold chose the checkpoint
and when to stop); the test scores are unbiased (nothing was chosen on them), evaluate them once, at the end.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import queue
import re
import statistics
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from training import config as config_mod
from training.run import SHORT, Log, run_label

METRICS = ("ssim", "pcc", "mae", "ed", "psnr", "ssim_pcc")
EVAL_FOLDERS = ("eval_best", "eval_best_val")
PREFIXES = ("val_", "test_")
SPLIT_SETTINGS = ("dataset", "organelles", "studies", "modalities", "z_mode", "max_defocus_um", "rules", "families",
                  "seed")                                 # with the split section: what makes the folds
GENERATOR_SETTINGS = ("patch_size", "unet_depth", "ngf", "norm", "dropout", "equivariant", "group", "eq_kernel",
                      "eq_fields", "refocus_operator", "refocus_inv_frac", "refocus_rotate_skips",
                      "refocus_modality_film", "refocus_bf_width", "refocus_focus_hidden", "refocus_fixed_physics",
                      "refocus_spectral_exact", "refocus_spectral_per_level", "refocus_spectral_hidden",
                      "refocus_pad_frac", "refocus_wavelength_um", "refocus_refractive_index")   # a pretraining's
ARCHS = ("pix2pix", "unet", "vqgan")


def quiet(*_):
    pass


def temp_path(path):
    """A temporary name next to path, for writing it and then renaming it into place. It must be unique across
    machines, not only processes: the jobs of a CV run in pods of their own, which share the disk but each count
    process ids from 1, so two jobs are often both pid 45 (two of them once wrote .config.yaml.45.tmp at the same
    time, and the second rename found its file gone)."""
    path = Path(path)
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def atomic_write(path, text):
    """Write a file of the CV folder whole or not at all: one job per fold (--run-folds) shares the folder, and a
    job starting may read what another is writing."""
    tmp = temp_path(path)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ============================================================================ preparing
def plan_folds(cfg, log):
    """Check that the folds can be made, describe them, and build the tile index once for all of them (the runs then
    find it cached). Returns {fold: {val_studies, val_groups, val_inputs, train_inputs}}."""
    from preprocessing import tiles
    from preprocessing.pairs import find_pairs, group_samples
    from preprocessing.split import filter_sets, make_split
    samples = group_samples(find_pairs(cfg, log), cfg.organelles)
    out, union = {}, {}
    for k in range(max(cfg.split_folds, 1)):
        c = cfg.replace(split_fold=k)
        split, rep = make_split(c, samples, quiet)
        out[k] = {"val_studies": rep["sets"]["val"]["studies"], "test_studies": rep["sets"]["test"]["studies"],
                  "val_groups": [g["group"] for g in rep.get("groups", []) if g["split"] == "val"],
                  "train_inputs": len(split["train"]), "val_inputs": len(split["val"]),
                  "test_inputs": len(split["test"])}
        if k == 0:
            sets = filter_sets(c, split, quiet)
            for s in sets["train"] + sets["val"]:                 # train + val of one fold: train of all of them
                union[s.key] = s
    if cfg.split_folds:
        tests = {json.dumps(v["test_studies"]) for v in out.values()}
        if len(tests) != 1:
            raise SystemExit("the test set must be the same in every fold")
        validations = [group for plan in out.values() for group in plan["val_groups"]]
        eligible = {g["group"] for g in rep["groups"] if g.get("fold") is not None}
        if set(validations) != eligible or len(validations) != len(eligible):
            raise SystemExit("every eligible validation group must occur in exactly one fold")
    tiles.build_tile_index(list(union.values()), cfg, log)
    return out


def cv_dir_for(cfg):
    tag = f"_{SHORT.get(cfg.dataset, cfg.dataset)}" if cfg.dataset else ""
    kind = f"{cfg.split_folds}fold" if cfg.split_folds else "holdout"
    return cfg.resolve(cfg.out_dir) / f"cv_{cfg.run_name}{tag}_{kind}_{datetime.now():%Y%m%d-%H%M%S}"


# ============================================================================ running
def find_run(cv_dir, cfg, arch, fold, validation_only=False):
    """The latest run folder of (arch, fold) in the CV folder, and its state: None | 'done' | 'started' (has
    checkpoints/latest.pt, can be resumed) | 'empty' (stopped before its first epoch)."""
    label = run_label(cfg.replace(arch=arch, split_fold=fold or 0))
    runs = sorted(p for p in Path(cv_dir).glob(f"{label}_*")
                  if p.is_dir() and re.fullmatch(re.escape(label) + r"_\d{8}-\d{6}", p.name))
    if not runs:
        return None, None
    run = runs[-1]
    log_file = run / "log.txt"
    if log_file.exists() and log_file.read_text(encoding="utf-8").rstrip().endswith("done"):
        which = "best" if (run / "checkpoints" / "best.pt").is_file() else "latest"
        folder = f"eval_{which}_val" if validation_only else f"eval_{which}"
        metrics = run / folder / "metrics.json"
        if cfg.stage == "pretrain_refocus":
            return run, "done"
        if metrics.is_file():
            result = json.loads(metrics.read_text())
            expected = not validation_only or result.get("split") == "val"
            if expected and result.get("model", {}).get("n", 0) > 0:
                return run, "done"
    return run, "started" if (run / "checkpoints" / "latest.pt").exists() else "empty"


def launch(cmd, gpu, log_path):
    """Run a command of this package (its exit code), on GPU slot `gpu`, its output appended to log_path."""
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1])       # the package, installed or not
    env["PYTHONPATH"] = src + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with open(log_path, "a", encoding="utf-8") as out:
        return subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env).returncode


def is_pretrain(run):
    s = Path(run) / "summary.json"
    return s.exists() and json.loads(s.read_text()).get("stage") == "pretrain_refocus"


def stage_cfg(cfg, k):
    """The config of boosting stage k (1: cfg itself): its own run name, so that its runs are found apart."""
    return cfg if k == 1 else cfg.replace(run_name=f"{cfg.run_name}_boost{k}")


def group_of(summary):
    """What a run is summarised (and ensembled) with: its architecture, and its boosting stage after the first."""
    k = summary.get("boost_stage") or 1
    return summary["arch"] if k == 1 else f"{summary['arch']}_boost{k}"


def slots_of(n_jobs, gpus):
    slots = queue.Queue()
    for i in range(n_jobs):
        slots.put(gpus[i % len(gpus)] if gpus else None)
    return slots


def run_all(cv_dir, cfg, jobs_list, n_jobs, gpus, log, pre_cfg=None, validation_only=False):
    """Run (arch, fold) jobs, n_jobs at a time; job i gets a GPU slot from `gpus` (CUDA_VISIBLE_DEVICES). A job is a
    chain on its slot: [pretraining (pre_cfg) ->] training [-> the next boosting stages]. What is already finished in
    the folder is skipped, what was interrupted (e.g. the pod's 12 h) is resumed."""
    slots = slots_of(n_jobs, gpus)
    (cv_dir / "logs").mkdir(exist_ok=True)

    def train_one(config, arch, fold, run, state, gpu, name, extra=()):
        if state == "started":
            cmd = [sys.executable, "-m", "training.train", "--resume", str(run)]
        else:
            cmd = [sys.executable, "-m", "training.train", "--config", str(config), "--arch", arch]
            if fold is not None:
                cmd += ["--split-fold", str(fold)]
            cmd += list(extra)
        if validation_only:
            cmd.append("--validation-only")
        log(f"{'resume ' + name + ' (' + run.name + ')' if state == 'started' else 'start ' + name}"
            + (f" on GPU {gpu}" if gpu is not None else ""))
        code = launch(cmd, gpu, cv_dir / "logs" / f"{name}.log")
        log(f"{'done ' if code == 0 else 'FAILED'} {name}" + ("" if code == 0 else
                                                             f" (exit {code}, see logs/{name}.log)"))
        return code

    stages = [stage_cfg(cfg, k) for k in range(1, cfg.boost_stages + 1)]   # [cfg] without boosting

    def one(job):
        arch, fold = job
        name = f"{arch}" + (f"_fold{fold}" if fold is not None else "")
        names = [name] + [f"{name}_boost{k}" for k in range(2, len(stages) + 1)]
        found = [find_run(cv_dir, c, arch, fold, validation_only) for c in stages]
        last, _ = found[-1]
        if all(state == "done" for _, state in found):
            log(f"skip  {names[-1]}: already done ({last.name})")
            return 0
        gpu = slots.get()
        try:
            prev = None
            for k, (c, stage_name) in enumerate(zip(stages, names), 1):
                run, state = find_run(cv_dir, c, arch, fold, validation_only)
                if state != "done":
                    extra = []
                    if k == 1 and pre_cfg is not None and state != "started":   # a new joint run starts from its
                        prun, pstate = find_run(cv_dir, pre_cfg, arch, fold)    # pretraining
                        if pstate != "done":
                            code = train_one(cv_dir / "config_pretrain.yaml", arch, fold, prun, pstate, gpu,
                                             f"{name}_pretrain")
                            if code:
                                return code
                            prun, _ = find_run(cv_dir, pre_cfg, arch, fold)
                        extra = ["--init-from", str(prun)]
                    if k > 1:                                 # boosting: on top of the previous stage, frozen
                        extra = ["--run-name", c.run_name, "--boost-prev", str(prev)]
                    code = train_one(cv_dir / "config.yaml", arch, fold, run, state, gpu, stage_name, extra)
                    if code:
                        return code
                    run, state = find_run(cv_dir, c, arch, fold, validation_only)
                prev = run
            return 0
        finally:
            slots.put(gpu)

    with ThreadPoolExecutor(max(1, n_jobs)) as pool:
        return list(pool.map(one, jobs_list))


# ============================================================================ summarising
def _metrics(path):
    if not path.exists():
        return None, {}, None
    from validation.provenance import saved_cohort
    data = json.loads(path.read_text())
    return data.get("split"), {m: data["model"].get(m) for m in METRICS}, saved_cohort(data, path.parent)


def collect(cv_dir):
    """One row per finished run of the folder."""
    rows = []
    for run in sorted(p for runs in fold_groups(cv_dir).values() for p in runs):
        s = json.loads((run / "summary.json").read_text())
        if s.get("stage") == "pretrain_refocus":          # its joint run is what is scored
            continue
        row = {"run": run.name, "arch": group_of(s), "fold": s.get("fold"), "best_epoch": s["best_epoch"],
               "epochs_run": s["epochs_run"], "stopped_early": s["stopped_early"],
               (f"val_{s['best_metric']}" if s.get("selected_on") == "whole images"   # val_whole_<metric>
                else f"val_patches_{s['best_metric']}"): s["best_value"]}
        for folder in EVAL_FOLDERS:
            split, values, cohort_id = _metrics(run / folder / "metrics.json")
            if split:
                row[f"{split}_cohort_id"] = cohort_id
                row.update({f"{split}_{m}": v for m, v in values.items()})
        rows.append(row)
    return rows


def _mean_std(values):
    values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not values:
        return None
    return {"mean": statistics.fmean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values)}


def summarize(cv_dir, log=print):
    rows = collect(cv_dir)
    if not rows:
        log(f"no finished runs in {cv_dir}")
        return None
    columns = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=columns, restval="")
    w.writeheader()
    w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    atomic_write(Path(cv_dir) / "cv_summary.csv", buf.getvalue())
    numeric = [c for c in columns if not c.endswith("_cohort_id") and c not in ("run", "arch", "fold", "stopped_early")]
    archs = sorted({r["arch"] for r in rows}, key=lambda a: (ARCHS.index(a) if a in ARCHS else 9, a))
    result = {"runs": len(rows), "by_arch": {}, "paired": {}}
    for a in archs:
        mine = [r for r in rows if r["arch"] == a]
        best_epochs = [r["best_epoch"] for r in mine if r["best_epoch"] is not None]
        result["by_arch"][a] = {"folds": sorted(r["fold"] for r in mine if r["fold"] is not None),
                                "median_best_epoch": statistics.median(best_epochs) if best_epochs else None,
                                **{c: _mean_std([r.get(c) for r in mine]) for c in numeric}}
    if len(archs) == 2:                                   # fold by fold: the same validation and test images
        a, b = archs
        by = {(r["arch"], r["fold"]): r for r in rows}
        folds = sorted({r["fold"] for r in rows if (a, r["fold"]) in by and (b, r["fold"]) in by},
                       key=lambda f: -1 if f is None else f)
        for c in numeric:
            if c.startswith(PREFIXES):
                cohort_key = c.rsplit("_", 1)[0] + "_cohort_id"
                diffs = [by[(a, f)].get(c) - by[(b, f)].get(c) for f in folds
                         if by[(a, f)].get(cohort_key) and by[(a, f)][cohort_key] == by[(b, f)].get(cohort_key)
                         and isinstance(by[(a, f)].get(c), float) and isinstance(by[(b, f)].get(c), float)]
                if diffs:
                    result["paired"][f"{c}: {a} - {b}"] = {**_mean_std(diffs), "per_fold": diffs}
    atomic_write(Path(cv_dir) / "cv_summary.json", json.dumps(result, indent=1))

    log(f"summary of {len(rows)} runs in {cv_dir}:")
    shown = [c for c in numeric if c.startswith(PREFIXES) and c.split("_")[-1] in ("ssim", "pcc", "mae", "ed")]
    for a in archs:
        e = result["by_arch"][a]
        log(f"  {a:<8} folds {e['folds'] or '-'}  median best epoch {e['median_best_epoch']}")
        for c in shown:
            if e.get(c):
                log(f"    {c:<27} {e[c]['mean']:.4f} ± {e[c]['std']:.4f}  (n={e[c]['n']})")
    for c, d in result["paired"].items():
        if c.split(":")[0].split("_")[-1] in ("ssim", "pcc", "mae", "ed"):
            log(f"  paired {c:<34} {d['mean']:+.4f} ± {d['std']:.4f}  (n={d['n']})")
    log(f"  saved {Path(cv_dir) / 'cv_summary.csv'} and cv_summary.json")
    return result


# ============================================================================ ensemble
def still_training(cv_dir, group):
    """Fold run folders of a group (arch, or arch_boost<k>) without a summary.json yet, by their names
    (<arch>_<run name>[_boost<k>]_<dataset>_fold<i>_<time>): runs still training."""
    arch, _, stage = group.partition("_boost")
    out = []
    for p in sorted(Path(cv_dir).iterdir()):
        if p.is_dir() and p.name.startswith(arch + "_") and re.search(r"_fold\d+_", p.name) \
                and not (p / "summary.json").exists():
            m = re.search(r"_boost(\d+)_", p.name)
            if (m.group(1) if m else "") == stage:
                out.append(p.name)
    return out


def fold_groups(cv_dir, archs=None):
    """{group: [its finished fold runs]} of a CV folder: each architecture, and each boosting stage after the first on
    its own (arch_boost<k>). What --ensemble averages, and inference.bundle packs."""
    runs = [p for p in sorted(Path(cv_dir).iterdir()) if (p / "summary.json").exists() and not is_pretrain(p)]
    groups = {}
    for p in runs:
        s = json.loads((p / "summary.json").read_text())
        if s["arch"] in (archs or ARCHS):
            groups.setdefault(group_of(s), {})[s.get("fold")] = p
    return {group: [by_fold[k] for k in sorted(by_fold, key=lambda f: -1 if f is None else f)]
            for group, by_fold in groups.items()}


def ensemble(cv_dir, archs, log, overrides=None, partial=False):
    """The fold models of each architecture as one (mean prediction), evaluated on the test set. overrides: other
    evaluation settings than the runs' ({eval_z_mode, eval_pairs}), written to eval_ensemble_<arch>_<z><n>/.
    partial: the folds that are finished when not all of the config's are (a screening round trains 3 of 5; the
    test set is the same in every fold), at least 2 and none of the folder's still training."""
    import torch

    from inference.predict import check_ensemble_input, load_run
    from model.base import Ensemble
    from preprocessing.split import load_splits
    from training.run import pick_device
    from validation.evaluate import evaluate
    groups = fold_groups(cv_dir, archs)                   # arch, or arch_boost<k>: each boosting stage on its own
    for arch, mine in sorted(groups.items()):
        cfg = config_mod.load(mine[0] / "config.yaml")
        tag = ""
        if overrides:
            cfg = cfg.replace(**overrides)
            tag = f"_{cfg.eval_z_mode}{cfg.eval_pairs}"
        done = sorted(json.loads((p / "summary.json").read_text()).get("fold") for p in mine)
        if cfg.split_folds and done != list(range(cfg.split_folds)):
            training = still_training(cv_dir, arch)
            if not partial or len(done) < 2 or training:
                why = f" ({', '.join(training)} still training)" if partial and training else ""
                log(f"{arch}: only folds {done} of {cfg.split_folds} are finished{why}: no ensemble yet (one job "
                    "per fold: run --ensemble once they all are; --partial: of the finished folds)")
                continue
            log(f"{arch}: folds {done} of {cfg.split_folds}: the ensemble of the finished folds (--partial)")
        # A group assignment alone does not guarantee that the folds saw the same test examples.
        manifests = [p / "split_images.json" for p in mine]
        if all(path.is_file() for path in manifests):
            def test_images(path):
                return sorted((e["input"], sorted(e["targets"].items())) for e in json.loads(path.read_text())["test"])
            expected = test_images(manifests[0])
            if any(test_images(path) != expected for path in manifests[1:]):
                raise SystemExit(f"{arch}: fold test manifests differ; cannot score this ensemble")
        device = pick_device(cfg.device)
        models = []
        for run in mine:
            m, c, _ = load_run(run, "best", str(device))
            if models:
                check_ensemble_input(cfg, c, run)
            else:
                cfg = c.replace(**(overrides or {}))
            models.append(m)
        cfg.split_file = str(mine[0] / "split.json")
        _, _, test_all, _ = load_splits(cfg, quiet, required=("test",), exact_manifest=True)
        if not test_all:
            log(f"{arch}: no test set: an ensemble of the folds would be scored on images it trained on; skipped")
            continue
        log(f"{arch}: ensemble of {len(models)} fold models on {len(test_all)} test images")
        from validation.provenance import ensemble_id
        combined = Ensemble(models)
        combined.fold_ids = done
        checkpoint_ids = [m.checkpoint_id for m in models]
        combined.checkpoint_id = ensemble_id(done, checkpoint_ids)
        with torch.no_grad():
            evaluate(combined, test_all, "test", cfg, Path(cv_dir) / f"eval_ensemble_{arch}{tag}", log,
                     f"ensemble of {len(models)} {arch} folds", reuse=True)


# ============================================================================ command
def pretrain_config(args, cfg, archs):
    """The config of --pretrain (the same flags as --config), checked against the joint one: a refocusing model,
    the same data and split, so that each fold's joint run starts from the pretraining of the same fold."""
    pre_args = argparse.Namespace(**vars(args))
    pre_args.config = args.pretrain
    pre = config_mod.from_args(pre_args)
    pre.dataset = cfg.dataset
    if pre.stage != "pretrain_refocus" or not pre.refocus_enabled:
        raise SystemExit(f"--pretrain {args.pretrain}: needs refocus.enabled and training.stage pretrain_refocus")
    if not cfg.refocus_enabled or cfg.stage != "joint":
        raise SystemExit("--pretrain: --config must be a refocusing run of stage joint")
    if archs != ["pix2pix"]:
        raise SystemExit("--pretrain: refocusing trains pix2pix only (--archs pix2pix)")
    keys = [*config_mod.SECTIONS["split"], *SPLIT_SETTINGS]
    differ = [k for k in keys if getattr(pre, k) != getattr(cfg, k)]
    if differ:
        raise SystemExit(f"--pretrain and --config must split the data alike; they differ in {', '.join(differ)}")
    differ = [k for k in GENERATOR_SETTINGS if getattr(pre, k) != getattr(cfg, k)]
    if differ:
        raise SystemExit(f"--pretrain and --config must build the same generator (the joint run loads the pretrained "
                         f"one); they differ in {', '.join(differ)}")
    if run_label(pre) == run_label(cfg):
        raise SystemExit("--pretrain and --config need different run_name values (their runs share the folder)")
    return pre


def main():
    parser = config_mod.build_parser("Cross-validation / side-by-side runs (see the module docstring).")
    cv = parser.add_argument_group("cross-validation")
    cv.add_argument("--folds", type=int, default=None, help="K folds, e.g. 5 (0: no CV, one run per architecture; "
                                                            "default: split folds of the config)")
    cv.add_argument("--archs", nargs="+", default=None, choices=ARCHS, help="architectures to train (default: --arch)")
    cv.add_argument("--jobs", type=int, default=1, help="runs at the same time")
    cv.add_argument("--gpus", nargs="*", default=[], help="GPU ids the parallel runs are spread over (e.g. 0 1; "
                                                          "0 0 = two runs on GPU 0)")
    cv.add_argument("--run-folds", nargs="*", type=int, default=None, help="only these folds (e.g. one pod each)")
    cv.add_argument("--cv-dir", help="use this folder (made if missing) instead of a new one: finished runs in it "
                                     "are skipped, interrupted ones resumed")
    cv.add_argument("--summarize", metavar="CV_DIR", help="only summarise the runs of this folder")
    cv.add_argument("--ensemble", metavar="CV_DIR", help="evaluate each architecture's fold models as one (with "
                                                         "--eval-z-mode / --eval-pairs: on other images than the "
                                                         "runs', in eval_ensemble_<arch>_<z><n>/)")
    cv.add_argument("--partial", action="store_true", help="with --ensemble: the finished folds' models when not "
                                                          "all folds are (a screening round's 3 of 5), once none "
                                                          "is still training")
    cv.add_argument("--pretrain", metavar="CONFIG", help="refocusing: each fold first trains this config (stage "
                                                         "pretrain_refocus), then --config from it (--init-from)")
    cv.add_argument("--validation-only", action="store_true", help="screen on validation folds (the test set is not scored)")
    args = parser.parse_args()

    if args.summarize:
        return summarize(Path(args.summarize))
    if args.ensemble:
        out = Path(args.ensemble)
        overrides = {k: getattr(args, k) for k in ("eval_z_mode", "eval_pairs") if getattr(args, k) is not None}
        return ensemble(out, args.archs, Log(out / "cv_log.txt"), overrides, partial=args.partial)

    from preprocessing.split import choose_dataset
    if args.folds is not None:
        args.split_folds = args.folds
    cfg = config_mod.from_args(args)
    choose_dataset(cfg)
    archs = args.archs or [cfg.arch]
    pre_cfg = pretrain_config(args, cfg, archs) if args.pretrain else None
    cv_dir = Path(args.cv_dir).resolve() if args.cv_dir else cv_dir_for(cfg)
    cv_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dir = str(cv_dir)
    log = Log(cv_dir / "cv_log.txt")
    saved = cv_dir / "config.yaml"
    if pre_cfg is not None:
        pre_cfg.out_dir = str(cv_dir)
    pairs = [(cfg, saved)] + ([(pre_cfg, cv_dir / "config_pretrain.yaml")] if pre_cfg is not None else [])
    for c, path in pairs:
        if path.exists() and args.cv_dir:                 # joining a CV: it must be the same experiment
            before = config_mod.load(path).flat()
            now = c.flat()
            # boost_stages may differ: more stages on top of a finished CV's runs (they are its stage 1, unchanged;
            # stage k's runs have names of their own), e.g. --boost-stages 2 --cv-dir <a finished CV>
            same = ("arch", "split_fold", "boost_stages")
            differ = sorted(k for k in now if k not in same and before.get(k) != now[k])
            if differ:
                raise SystemExit(f"{cv_dir} was made with other settings ({', '.join(differ)} in {path.name}): use "
                                 "another --cv-dir")
    for c, path in pairs:
        tmp = temp_path(path)
        config_mod.save(c, tmp)
        os.replace(tmp, path)

    folds = list(range(cfg.split_folds)) if cfg.split_folds else [None]
    if args.run_folds is not None:
        unknown = set(args.run_folds) - set(folds)
        if unknown:
            raise SystemExit(f"--run-folds {sorted(unknown)}: the folds are {folds}")
        folds = [f for f in folds if f in args.run_folds]
    log(f"{'cross-validation' if cfg.split_folds else 'side-by-side runs'} in {cv_dir}: "
        f"{', '.join(archs)} x {'folds ' + str(folds) if cfg.split_folds else 'one split'}, "
        f"{args.jobs} at a time" + (f" on GPUs {args.gpus}" if args.gpus else "")
        + (", each pretrained first" if pre_cfg is not None else ""))
    plan = plan_folds(cfg, log)
    atomic_write(cv_dir / "folds.json", json.dumps(plan, indent=1, default=str))
    for k, p in plan.items():
        log(f"  fold {k}: val {p['val_inputs']} inputs, studies {p['val_studies']} | train {p['train_inputs']} | "
            f"test {p['test_inputs']}, studies {p['test_studies']}" if cfg.split_folds else
            f"  split: train {p['train_inputs']} | val {p['val_inputs']} | test {p['test_inputs']} inputs")

    jobs = [(a, f) for f in folds for a in archs]          # fold by fold: both architectures of a fold together
    codes = run_all(cv_dir, cfg, jobs, args.jobs, args.gpus, log, pre_cfg, args.validation_only)
    summarize(cv_dir, log)
    if any(codes):
        raise SystemExit(f"{sum(1 for c in codes if c)} of {len(codes)} runs failed (see {cv_dir / 'logs'})")


if __name__ == "__main__":
    main()
