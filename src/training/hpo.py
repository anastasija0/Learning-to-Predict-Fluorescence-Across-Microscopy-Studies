"""Hyperparameter search with Optuna: every setting marked `opt` in the config is searched, each trial is an
ordinary training run (training.train) scored on its validation set.

    # mark what to search in the config files (search_space.py), e.g. training.yaml / model.yaml:
    #   lr: opt                          the built-in range (log-uniform 2e-5 .. 1e-3)
    #   lambda_l1: opt(20.0, 200.0, log) a range of your own
    #   ngf: opt[32, 48, 64]             a choice
    python -m training.hpo --config configs/pix2pix_equivariant/nucleus.yaml --dataset lmc1 --trials 30 \\
        --jobs 2 --gpus 0 1 --epochs 15 --epochs-decay 15
    # or without touching the files: --opt lr lambda_l1 ngf (their built-in ranges)

    # another pod adds trials to the same study (one shared disk), or a stopped one continues:
    python -m training.hpo --study-dir runs/hpo_<...> --jobs 2 --gpus 0 1 [--stale resume]
    python -m training.hpo --summarize runs/hpo_<...>
    # then the best settings, trained and scored properly (test set, CV):
    python -m training.cv --config runs/hpo_<...>/best.yaml --dataset lmc1 --folds 5

A trial: the config with the trial's values (configs/trial_NNNN.yaml), trained by training.train --no-eval into
trials/ (its own run folder, <arch>_<run_name>_tNNNN_<dataset>_<time>). Its value is the run's best validation
<best_metric> (summary.json: on the whole validation images with val_whole, else the patches): the number that
picks its best.pt. Flags given here (--epochs 15) apply to every trial: shorter trials are the usual trade.
--trial-folds 0 1 2: each trial trains these folds of the config's K-fold split (--split-folds K) one after
another and is scored on their mean (more reliable, K times the cost).

Pruning: while a trial trains, this process reads its metrics.csv and reports every validation to Optuna; the
median pruner stops trials clearly worse than the others at the same epoch, after a warm-up (--prune-warmup
epochs, default a quarter of the planned epochs; --pruner none lets every trial finish).

The test set is never scored by a trial (their runs skip the final evaluation): nothing is chosen on it.

Several processes, on several machines, can run trials of one study: its storage is a journal file on the shared
disk (study.journal). A trial whose process died (pod stopped) stays RUNNING; --stale resume continues those
trials' runs from their checkpoints (give it to one process only), --stale fail gives them up.

The study folder:
    study.journal         Optuna's storage
    config.yaml           the settings every trial starts from (the searched ones at their defaults)
    search_space.yaml     what is searched, and how
    hpo_log.txt           what happened
    configs/trial_NNNN.yaml, logs/trial_NNNN.log, trials/<run folders>
    trials.csv            every trial: state, value, its values, epochs, run folder
    best.json, best.yaml  the best trial, and the config with its values (train or cross-validate it)
    importance.json       how much each searched setting mattered (fANOVA), from 4 finished trials on
Disk: a finished trial's checkpoints/latest.pt is removed (best.pt is kept), and a pruned or failed trial's
checkpoints altogether; --keep-checkpoints keeps everything.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import yaml

from training import config as config_mod
from training import search_space
from training.cv import atomic_write, plan_folds, temp_path
from training.run import SHORT, Log, run_label

TILE_SETTINGS = {"train_tile", "train_stride", "fg_thresh", "min_fg", "norm_lo", "norm_hi"}   # the tile index's


def objective_of(cfg):
    """(metrics.csv column a trial is scored on, 'maximize' | 'minimize')."""
    from validation.metrics import HIGHER_IS_BETTER
    if cfg.refocus_enabled and cfg.stage == "pretrain_refocus":
        return "val_refocus_l1", "minimize"
    key = f"val_{'whole_' if cfg.val_whole else ''}{cfg.best_metric}"
    return key, "maximize" if HIGHER_IS_BETTER[cfg.best_metric] else "minimize"


def study_dir_for(cfg):
    tag = f"_{SHORT.get(cfg.dataset, cfg.dataset)}" if cfg.dataset else ""
    return cfg.resolve(cfg.out_dir) / f"hpo_{cfg.run_name}{tag}_{datetime.now():%Y%m%d-%H%M%S}"


def open_study(study_dir, direction, sampler="tpe", pruner="median", seed=42, startup=5, warmup=0):
    """The study of a folder (created if new), on its journal file."""
    import warnings

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)   # multivariate TPE
    try:
        from optuna.storages.journal import JournalFileBackend
    except ImportError:                                   # optuna < 4
        from optuna.storages import JournalFileStorage as JournalFileBackend
    storage = optuna.storages.JournalStorage(JournalFileBackend(str(Path(study_dir) / "study.journal")))
    if sampler == "random":
        smp = optuna.samplers.RandomSampler(seed=seed)
    else:                                                 # constant liar: parallel trials don't all try one spot
        smp = optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup, multivariate=True, constant_liar=True)
    if pruner == "none":
        prn = optuna.pruners.NopPruner()
    elif pruner == "hyperband":
        prn = optuna.pruners.HyperbandPruner(min_resource=max(1, warmup))
    else:
        prn = optuna.pruners.MedianPruner(n_startup_trials=startup, n_warmup_steps=warmup)
    return optuna.create_study(study_name="hpo", storage=storage, direction=direction, sampler=smp, pruner=prn,
                               load_if_exists=True)


# ============================================================================ one trial
class Stopped(Exception):
    """This process is stopping (Ctrl-C, SIGTERM): the trial is left RUNNING (--stale resume continues it)."""


class Runner:
    """Runs trials on one GPU slot, reporting their validations to Optuna and stopping the pruned ones."""

    def __init__(self, ctx, gpu):
        self.ctx, self.gpu = ctx, gpu

    def launch(self, cmd, log_path):
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = src + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src
        if self.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        out = open(log_path, "a", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        proc._log_file = out
        self.ctx.add_process(proc)
        return proc

    def run_fold(self, trial, cfg_t, config_path, fold, pos, resume_dir=None, reported_steps=()):
        """Train one run of a trial (one fold), reporting its validations at steps pos * epochs + epoch (those in
        reported_steps were, before a resume). Returns ('done', value, run) | ('pruned', None, run) |
        ('failed', message, run)."""
        ctx = self.ctx
        c = cfg_t if fold is None else cfg_t.replace(split_fold=fold)
        if resume_dir is not None:
            cmd = [sys.executable, "-m", "training.train", "--resume", str(resume_dir), "--no-eval"]
        else:
            cmd = [sys.executable, "-m", "training.train", "--config", str(config_path), "--no-eval"]
            if fold is not None:
                cmd += ["--split-fold", str(fold)]
        n = trial.number
        log_path = ctx.study_dir / "logs" / f"trial_{n:04d}{'' if fold is None else f'_fold{fold}'}.log"
        proc = self.launch(cmd, log_path)
        offset = pos * (c.epochs + c.epochs_decay)
        run, reported = resume_dir, {s - offset for s in reported_steps if s > offset}
        attr = "run" if fold is None else f"run_fold{fold}"
        try:
            while True:
                done = proc.poll() is not None
                if run is None:
                    run = ctx.find_run(c)
                    if run is not None:
                        trial.set_user_attr(attr, str(run))
                if run is not None:
                    for epoch, value in ctx.new_values(run, reported):
                        trial.report(value, offset + epoch)
                        if not done and trial.should_prune():
                            ctx.kill(proc)
                            return "pruned", None, run
                if done:
                    break
                if ctx.stopping.wait(ctx.poll):
                    ctx.kill(proc)
                    raise Stopped()
        finally:
            ctx.drop_process(proc)
            proc._log_file.close()
        if ctx.stopping.is_set():
            raise Stopped()
        if proc.returncode != 0 or run is None:
            return "failed", f"exit code {proc.returncode} (see {log_path.relative_to(ctx.study_dir)})", run
        summary = run / "summary.json"
        value = json.loads(summary.read_text()).get("best_value") if summary.exists() else None
        if not search_space.finite(value):
            return "failed", f"no validation value (summary.json best_value {value})", run
        return "done", float(value), run

    def run_trial(self, trial, params, resume=None, reported_steps=()):
        """Train a trial (all its folds) and tell Optuna how it went. resume: {fold: run folder} of a stale
        trial, reported_steps: the steps it reported already."""
        import optuna
        from optuna.trial import TrialState
        ctx, n = self.ctx, trial.number
        try:
            cfg_t = ctx.base.replace(**params, run_name=f"{ctx.base.run_name}_t{n:04d}",
                                     out_dir=str(ctx.study_dir / "trials"))
        except SystemExit as e:                           # values that don't go together: a failed trial
            trial.set_user_attr("error", str(e))
            ctx.tell(trial, state=TrialState.FAIL)
            ctx.log(f"trial {n}: invalid settings {params}: {e}")
            return
        config_path = ctx.study_dir / "configs" / f"trial_{n:04d}.yaml"
        if not config_path.exists():
            config_mod.save(cfg_t, config_path)
        if resume is None:
            ctx.log(f"trial {n} start" + (f" on GPU {self.gpu}" if self.gpu is not None else "") + ": "
                    + ", ".join(f"{k}={_short(v)}" for k, v in params.items()))
        t0, values = time.time(), []
        for pos, fold in enumerate(ctx.folds):
            prev = (resume or {}).get(fold)
            state = run_state(prev) if prev else None
            if state == "done":
                summary = json.loads((Path(prev) / "summary.json").read_text())
                values.append(float(summary["best_value"]))
                continue
            how, value, run = self.run_fold(trial, cfg_t, config_path, fold, pos,
                                            resume_dir=prev if state == "started" else None,
                                            reported_steps=reported_steps if state == "started" else ())
            if how == "pruned":
                ctx.tell(trial, state=TrialState.PRUNED)
                ctx.log(f"trial {n} pruned at epoch {_last_epoch(run)}" + ("" if fold is None else f" (fold {fold})"))
                ctx.cleanup(run, keep_best=False)
                return
            if how == "failed":
                trial.set_user_attr("error", value)
                ctx.tell(trial, state=TrialState.FAIL)
                ctx.log(f"trial {n} FAILED: {value}")
                ctx.cleanup(run, keep_best=False)
                return
            values.append(value)
            ctx.cleanup(run, keep_best=True)
        value = statistics.fmean(values)
        trial.set_user_attr("minutes", round((time.time() - t0) / 60, 1))
        if len(values) > 1:
            trial.set_user_attr("fold_values", values)
        ctx.tell(trial, value)
        best = ctx.study.best_trial if any(t.state == optuna.trial.TrialState.COMPLETE
                                           for t in ctx.study.get_trials(deepcopy=False)) else None
        ctx.log(f"trial {n} done: {ctx.key} {value:.4f}" + (f" (folds {', '.join(f'{v:.4f}' for v in values)})"
                                                          if len(values) > 1 else "")
                + (f"; best so far: trial {best.number} {best.value:.4f}" if best is not None else ""))


def _short(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _last_epoch(run):
    rows = _rows(Path(run) / "metrics.csv") if run else []
    return rows[-1]["epoch"] if rows else 0


def _rows(path):
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def run_state(run):
    """'done' | 'started' (can resume) | None of a trial's run folder."""
    run = Path(run)
    log = run / "log.txt"
    if log.exists() and log.read_text(encoding="utf-8").rstrip().endswith("done") and (run / "summary.json").exists():
        return "done"
    return "started" if (run / "checkpoints" / "latest.pt").exists() else None


class Context:
    """What the workers share: the study, its folder, the base config and search space, the running processes."""

    def __init__(self, study, study_dir, base, space, folds, log, poll, keep_checkpoints):
        self.study, self.study_dir, self.base, self.space = study, Path(study_dir), base, space
        self.folds, self.log, self.poll, self.keep = folds, log, poll, keep_checkpoints
        self.key, _ = objective_of(base)
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.processes = set()

    # ---- the study
    def ask(self, n_trials, deadline):
        with self.lock:
            if self.stopping.is_set() or (deadline and time.time() > deadline):
                return None
            if len(self.study.get_trials(deepcopy=False)) >= n_trials:
                return None
            trial = self.study.ask()
            trial.set_user_attr("worker_lock", True)
            trial.set_user_attr("host", platform.node())
            trial.set_user_attr("pid", os.getpid())
            return trial

    def tell(self, trial, value=None, state=None):
        with self.lock:
            self.study.tell(trial, value, state=state)
            write_summary(self.study, self.study_dir, self.base, self.space, quiet=True)

    # ---- runs
    def find_run(self, c):
        label = run_label(c)
        runs = sorted(p for p in (self.study_dir / "trials").glob(f"{label}_*")
                      if p.is_dir() and re.fullmatch(re.escape(label) + r"_\d{8}-\d{6}", p.name))
        return runs[-1] if runs else None

    def new_values(self, run, reported):
        """(epoch, value) of the validations in a run's metrics.csv not reported yet."""
        out = []
        for row in _rows(Path(run) / "metrics.csv"):
            try:
                epoch, value = int(row["epoch"]), float(row.get(self.key) or "nan")
            except (KeyError, ValueError):
                continue
            if epoch not in reported and math.isfinite(value):
                reported.add(epoch)
                out.append((epoch, value))
        return out

    def cleanup(self, run, keep_best):
        if self.keep or run is None:
            return
        for name in ("latest.pt",) + (() if keep_best else ("best.pt",)):
            (Path(run) / "checkpoints" / name).unlink(missing_ok=True)

    # ---- processes
    def add_process(self, proc):
        with self.lock:
            self.processes.add(proc)

    def drop_process(self, proc):
        with self.lock:
            self.processes.discard(proc)

    @staticmethod
    def kill(proc):
        """Stop a training process and its DataLoader workers (its own process group)."""
        if proc.poll() is not None:
            return
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                return
            try:
                proc.wait(wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def stop_all(self):
        self.stopping.set()
        with self.lock:
            procs = list(self.processes)
        for p in procs:
            self.kill(p)


# ============================================================================ summary
def write_summary(study, study_dir, base, space, log=print, quiet=False):
    """trials.csv, best.json, best.yaml (and importance.json unless quiet) of a study folder."""
    from optuna.trial import TrialState
    study_dir = Path(study_dir)
    trials = study.get_trials(deepcopy=False)
    if not trials:
        if not quiet:
            log(f"no trials in {study_dir}")
        return None
    names = list(space)
    key, direction = objective_of(base)
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(["trial", "state", key, "minutes", "best_epoch", "epochs_run", *names, "run", "error"])
    for t in trials:
        values = search_space.values_of(t.params, space)
        run = t.user_attrs.get("run") or next((v for k, v in t.user_attrs.items() if k.startswith("run_fold")), "")
        summary = Path(run) / "summary.json" if run else None
        s = json.loads(summary.read_text()) if summary is not None and summary.exists() else {}
        w.writerow([t.number, t.state.name, "" if t.value is None else f"{t.value:.6g}", t.user_attrs.get("minutes", ""),
                    s.get("best_epoch", ""), s.get("epochs_run", ""),
                    *[_short(values[n]) if n in values else "" for n in names],
                    Path(run).name if run else "", t.user_attrs.get("error", "")])
    atomic_write(study_dir / "trials.csv", buf.getvalue())
    complete = [t for t in trials if t.state == TrialState.COMPLETE]
    if not complete:
        if not quiet:
            log(f"{len(trials)} trials, none finished yet")
        return None
    best = study.best_trial
    values = search_space.values_of(best.params, space)
    atomic_write(study_dir / "best.json", json.dumps({
        "trial": best.number, "objective": key, "direction": direction, "value": best.value, "values": values,
        "run": best.user_attrs.get("run"), "fold_values": best.user_attrs.get("fold_values"),
        "trials": {s.name: sum(t.state == s for t in trials) for s in TrialState}}, indent=1, default=str))
    cfg = base.replace(**values)
    tmp = temp_path(study_dir / "best.yaml")
    config_mod.save(cfg, tmp)
    text = (f"# the best trial ({best.number}, {key} {best.value:.4f}) of the search in this folder:\n# "
            + "\n# ".join(f"{k}: {_short(v)}" for k, v in values.items()) + "\n" + tmp.read_text())
    tmp.unlink()
    atomic_write(study_dir / "best.yaml", text)
    if quiet:
        return best
    importance = {}
    if len(complete) >= 4 and len(best.params) > 1:
        try:
            import optuna
            importance = optuna.importance.get_param_importances(study)
            atomic_write(study_dir / "importance.json", json.dumps(importance, indent=1))
        except Exception as e:                            # e.g. a parameter that never varied
            log(f"importance: not computed ({type(e).__name__}: {e})")
    log(f"{len(trials)} trials: " + ", ".join(f"{sum(t.state == s for t in trials)} {s.name.lower()}"
                                             for s in TrialState if any(t.state == s for t in trials)))
    ranked = sorted(complete, key=lambda t: t.value, reverse=direction == "maximize")[:5]
    for t in ranked:
        vals = search_space.values_of(t.params, space)
        log(f"  trial {t.number:>4}  {key} {t.value:.4f}  " + ", ".join(f"{k}={_short(v)}" for k, v in vals.items()))
    if importance:
        log("  importance: " + ", ".join(f"{k} {v:.2f}" for k, v in importance.items()))
    log(f"  best: trial {best.number}; its config: {study_dir / 'best.yaml'}")
    return best


# ============================================================================ command
def _same(saved, now, what):
    if saved != now:
        differ = sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))
        raise SystemExit(f"the study was made with other {what} ({', '.join(differ)}): use another --study-dir")


def stale_trials(study):
    from optuna.trial import TrialState
    return [t for t in study.get_trials(deepcopy=False) if t.state == TrialState.RUNNING]


def recoverable(trial):
    # All current workers hold the study lock for their lifetime. Older workers recorded host and PID only.
    if trial.user_attrs.get("worker_lock"):
        return True
    if trial.user_attrs.get("host") != platform.node() or not trial.user_attrs.get("pid"):
        return False
    try:
        os.kill(int(trial.user_attrs["pid"]), 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        pass
    return False


def main():
    parser = config_mod.build_parser("Hyperparameter search with Optuna (see the module docstring).")
    h = parser.add_argument_group("search")
    h.add_argument("--trials", type=int, default=20, help="trials in the study, in all (with other processes)")
    h.add_argument("--opt", nargs="+", default=[], metavar="SETTING",
                   help="also search these settings, with their built-in ranges (as `opt` in the config)")
    h.add_argument("--jobs", type=int, default=1, help="trials at the same time in this process")
    h.add_argument("--gpus", nargs="*", default=[], help="GPU ids the parallel trials are spread over (0 0: two on 0)")
    h.add_argument("--study-dir", help="use this folder (made if missing): join or continue its study")
    h.add_argument("--summarize", metavar="STUDY_DIR", help="only write the summary of this study folder")
    h.add_argument("--trial-folds", nargs="+", type=int, default=None,
                   help="each trial trains these folds of the config's split folds and is scored on their mean")
    h.add_argument("--sampler", choices=["tpe", "random"], default="tpe")
    h.add_argument("--pruner", choices=["median", "hyperband", "none"], default="median")
    h.add_argument("--prune-warmup", type=int, default=None,
                   help="epochs before a trial can be pruned (default: a quarter of epochs + epochs_decay)")
    h.add_argument("--startup-trials", type=int, default=5,
                   help="trials sampled at random (and never pruned against) before TPE and pruning start")
    h.add_argument("--sampler-seed", type=int, default=42, help="seed of the sampler of the process that makes the "
                                                                "study (one that joins it: plus its process id)")
    h.add_argument("--timeout", type=float, default=None, help="hours after which no new trial starts")
    h.add_argument("--stale", choices=["ignore", "resume", "fail"], default="ignore",
                   help="trials left RUNNING by a process that died: resume their runs | mark them failed")
    h.add_argument("--keep-checkpoints", action="store_true", help="keep every trial's checkpoints")
    h.add_argument("--poll", type=float, default=30.0, help="seconds between reads of the trials' metrics.csv")
    args = parser.parse_args()

    if args.summarize:
        study_dir = Path(args.summarize)
        base = config_mod.load(study_dir / "config.yaml")
        space = search_space.load(yaml.safe_load((study_dir / "search_space.yaml").read_text()))
        study = open_study(study_dir, objective_of(base)[1])
        return write_summary(study, study_dir, base, space, Log(study_dir / "hpo_log.txt"))

    from preprocessing.split import choose_dataset
    study_dir = Path(args.study_dir).resolve() if args.study_dir else None
    joining = study_dir is not None and (study_dir / "config.yaml").exists()
    space = {}
    if joining and not args.config:                       # the study's own settings
        if any(getattr(args, name, None) is not None for name in config_mod.FLAT) or args.opt:
            raise SystemExit("a study's settings can't change: give --study-dir alone (or the same --config and "
                             "flags it was made with)")
        cfg = config_mod.load(study_dir / "config.yaml")
        space = search_space.load(yaml.safe_load((study_dir / "search_space.yaml").read_text()))
    else:
        if not args.config:
            raise SystemExit("--config is needed (or --study-dir of an existing study)")
        cfg = config_mod.from_args(args, search=space)
        for name in args.opt:
            if getattr(args, name, None) is not None:
                raise SystemExit(f"--opt {name} and --{name.replace('_', '-')}: search it or fix it, not both")
        for name, dist in search_space.defaults(args.opt).items():
            space.setdefault(name, dist)                  # a range written in the config wins
        choose_dataset(cfg)
    if not space:
        raise SystemExit("nothing to search: mark settings `opt` in the config (e.g. lr: opt) or name them with --opt")
    search_space.check(space, cfg)
    folds = [None]
    if args.trial_folds:
        if not cfg.split_folds:
            raise SystemExit("--trial-folds needs a K-fold split: --split-folds K (or split: folds: K)")
        bad = [f for f in args.trial_folds if not 0 <= f < cfg.split_folds]
        if bad:
            raise SystemExit(f"--trial-folds {bad}: the folds are 0..{cfg.split_folds - 1}")
        folds = list(args.trial_folds)
        if len(set(folds)) != len(folds):
            raise SystemExit("--trial-folds must contain distinct folds")
    key, direction = objective_of(cfg)
    total = cfg.epochs + cfg.epochs_decay
    warmup = args.prune_warmup if args.prune_warmup is not None else max(1, total // 4)

    study_dir = study_dir or study_dir_for(cfg)
    for sub in ("configs", "logs", "trials"):
        (study_dir / sub).mkdir(parents=True, exist_ok=True)
    with worker_lease(study_dir, recover=args.stale != "ignore"):
        run_study(args, study_dir, cfg, space, folds, key, direction, warmup)


@contextmanager
def worker_lease(study_dir, recover):
    import fcntl
    with (study_dir / ".workers.lock").open("a") as lease:
        mode = fcntl.LOCK_EX if recover else fcntl.LOCK_SH
        try:
            fcntl.flock(lease, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another HPO worker is active; stale recovery requires an idle study") from None
        yield


def run_study(args, study_dir, cfg, space, folds, key, direction, warmup):
    log = Log(study_dir / "hpo_log.txt")
    from filelock import FileLock
    with FileLock(str(study_dir / ".setup.lock")):
        joining = (study_dir / "config.yaml").exists()
        if joining:                                       # joining: the same experiment
            _same(config_mod.load(study_dir / "config.yaml").flat(), cfg.flat(), "settings")
            _same(yaml.safe_load((study_dir / "search_space.yaml").read_text()) or {}, search_space.dump(space),
                  "searched settings")
        else:
            tmp = temp_path(study_dir / "config.yaml")
            config_mod.save(cfg, tmp)
            atomic_write(study_dir / "search_space.yaml", yaml.safe_dump(search_space.dump(space), sort_keys=False))
            os.replace(tmp, study_dir / "config.yaml")
        path = study_dir / "trial_folds.json"
        if path.exists():
            previous = json.loads(path.read_text())
        else:
            # Older launchers recorded their ordered fold selection in each worker's startup log.
            logfile = study_dir / "hpo_log.txt"
            history = set()
            if logfile.is_file():
                for line in logfile.read_text().splitlines():
                    if "hyperparameter search in " in line and "; objective " in line:
                        match = re.search(r"; folds (\[[\d, ]+\]) per trial", line)
                        history.add(tuple(json.loads(match[1])) if match else (None,))
            if len(history) > 1:
                raise SystemExit("this legacy HPO study mixed fold selections; use a new study directory")
            if not history and any((study_dir / "configs").glob("trial*.yaml")):
                raise SystemExit("the trial folds of this legacy HPO study are unknown; restore its "
                                 "hpo_log.txt or use a new study directory")
            previous = list(history.pop()) if history else folds
        if previous != [None] and (not isinstance(previous, list) or not previous or
                                   any(type(f) is not int or not 0 <= f < cfg.split_folds for f in previous)
                                   or len(set(previous)) != len(previous)):
            raise SystemExit(f"invalid saved trial folds: {previous}")
        if args.trial_folds and folds != previous:
            raise SystemExit(f"this study uses trial folds {previous}, requested {folds}")
        folds = previous
        if not path.exists():
            atomic_write(path, json.dumps(folds))
    # the process that makes the study samples from --sampler-seed; one joining it must not replay that sequence
    seed = args.sampler_seed if not joining else args.sampler_seed + os.getpid()
    study = open_study(study_dir, direction, args.sampler, args.pruner, seed, args.startup_trials, warmup)
    log(f"hyperparameter search in {study_dir}: {args.trials} trials in all, {args.jobs} at a time here"
        + (f" on GPUs {args.gpus}" if args.gpus else "") + f"; objective {direction} {key}, sampler {args.sampler}, "
        f"pruner {args.pruner} (warm-up {warmup} epochs)" + (f"; folds {folds} per trial" if folds != [None] else ""))
    for line in search_space.describe(space):
        log(f"  search {line}")
    if not joining and not (TILE_SETTINGS & set(space)):  # the tile index once, before parallel trials want it
        plan_folds(cfg, log)

    ctx = Context(study, study_dir, cfg, space, folds, log, args.poll, args.keep_checkpoints)
    resumable = []
    stale = stale_trials(study)
    if args.stale != "ignore":
        unknown = [t.number for t in stale if not recoverable(t)]
        if unknown:
            log(f"preserving RUNNING trials whose owner may still be active: {unknown}")
        stale = [t for t in stale if t.number not in unknown]
    if stale and args.stale == "fail":
        from optuna.trial import TrialState
        for t in stale:
            study.tell(t.number, state=TrialState.FAIL)
        log(f"{len(stale)} stale trials marked failed: {[t.number for t in stale]}")
    elif stale and args.stale == "resume":
        resumable = list(stale)
        log(f"resuming {len(stale)} stale trials: {[t.number for t in stale]}")
    elif stale:
        log(f"{len(stale)} trials are RUNNING ({[t.number for t in stale]}): in other processes, or left by one "
            "that died (then --stale resume / fail)")
    deadline = time.time() + args.timeout * 3600 if args.timeout else None
    pending = threading.Lock()

    def next_stale():
        with pending:
            return resumable.pop(0) if resumable else None

    def worker(slot):
        import optuna
        runner = Runner(ctx, args.gpus[slot % len(args.gpus)] if args.gpus else None)
        while not ctx.stopping.is_set():
            frozen = next_stale()
            try:
                if frozen is not None:
                    trial = optuna.trial.Trial(study, frozen._trial_id)
                    runs = {None if k == "run" else int(k[len("run_fold"):]): v for k, v in frozen.user_attrs.items()
                            if k == "run" or k.startswith("run_fold")}
                    log(f"trial {frozen.number} resume" + (f" on GPU {runner.gpu}" if runner.gpu is not None else ""))
                    runner.run_trial(trial, search_space.values_of(frozen.params, space), resume=runs,
                                     reported_steps=set(frozen.intermediate_values))
                    continue
                trial = ctx.ask(args.trials, deadline)
                if trial is None:
                    return
                runner.run_trial(trial, search_space.suggest(trial, space))
            except Stopped:
                return

    def on_term(*_):
        raise KeyboardInterrupt
    before = signal.signal(signal.SIGTERM, on_term)       # a pod being stopped: as Ctrl-C
    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(max(1, args.jobs))]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(0.5)
    except KeyboardInterrupt:
        log("stopping: the running trials are killed and left RUNNING (continue them with --stale resume)")
        ctx.stop_all()
        for t in threads:
            t.join(60)
    finally:
        signal.signal(signal.SIGTERM, before)
    write_summary(study, study_dir, cfg, space, log)


if __name__ == "__main__":
    main()
