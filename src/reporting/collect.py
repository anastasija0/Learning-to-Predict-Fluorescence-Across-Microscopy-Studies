"""Reading a run folder, or a cross-validation folder of runs, into plain data for a report. Nothing is written.

A run folder (training.train) holds config.yaml, log.txt, metrics.csv, summary.json (when training finished),
run_info.json, split.json, eval_<checkpoint>[_val]/ (metrics.json, per_image.csv, panels/) and samples/. A CV folder
(training.cv) holds config.yaml, folds.json, cv_log.txt, logs/, its runs, and possibly eval_ensemble_<group>/. Unfinished folders are read as far as they go: a run still training has no summary.json
and no evaluation yet, and every missing file is simply absent from what is returned.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from validation.provenance import cohort

ORGANELLES = ("Nucleus", "Mitochondria", "Tubulin", "Actin")
METRICS = ("ssim", "pcc", "mae", "mse", "psnr", "ed", "cd")

_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) {1,2}(.*)$")
_EPOCH = re.compile(r"^epoch (\d+)/(\d+)\s+(.*)$")
_PAIR = re.compile(r"([A-Za-z][\w]*) (-?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?|nan|inf)(?=\s|$)")
_ORGANELLE = re.compile(r"(\w+): ssim (-?[\d.]+) pcc (-?[\d.]+)")
_RUN_NAME = re.compile(r"^(?P<arch>[A-Za-z0-9]+)_(?P<rest>.+)_fold(?P<fold>\d+)_(?P<stamp>\d{8}-\d{6})$")
_STUDY_ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+([A-Z,]+)\s+(train|val|test)\s*$")


def number(v):
    """float(v), or None for an empty, missing or unreadable value."""
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def read_yaml(path):
    try:
        return yaml.safe_load(Path(path).read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


def flat_config(cfg):
    """{key: value} of a sectioned config.yaml: each key under its own name (the first section that has it) and as
    section.key."""
    out = {}
    for section, values in (cfg or {}).items():
        if not isinstance(values, dict):
            out.setdefault(section, values)
            continue
        for k, v in values.items():
            out.setdefault(k, v)
            out[f"{section}.{k}"] = v
    return out


# ============================================================================ evaluations
@dataclass
class Eval:
    """One evaluation folder: metrics.json, its per-image rows and its saved panels."""
    path: Path
    metrics: dict
    rows: list = field(default_factory=list)
    panels: list = field(default_factory=list)

    @property
    def name(self):
        return self.path.name

    @property
    def split(self):
        s = self.metrics.get("split")
        if s:
            return "validation" if s == "val" else str(s)
        return "validation" if "_val" in self.name else "test"

    @property
    def label(self):
        return self.split

    @property
    def checkpoint(self):
        return str(self.metrics.get("checkpoint", ""))

    @property
    def cohort_id(self):
        return self.metrics.get("cohort_id") or (cohort(self.rows) if self.rows else None)

    def organelles(self):
        """{organelle: {n, ssim, pcc, mae, ed, cd, ..., base_ssim, base_pcc}}: the means over its images (per_image.csv
        where there is one, for the input-as-prediction baseline too; else metrics.json)."""
        out = {}
        by = self.metrics.get("by_organelle") or {}
        for o, v in by.items():
            out[o] = {k: v.get(k) for k in ("n", *METRICS) if k in v}
        if self.rows:
            for o, rs in group_rows(self.rows, ("organelle",)).items():
                o = o[0]
                d = out.setdefault(o, {"n": len(rs)})
                for k in ("ssim", "pcc", "mae", "ed", "cd"):
                    d.setdefault(k, mean([r.get(k) for r in rs]))
                d["base_ssim"] = mean([r.get("baseline_ssim") for r in rs])
                d["base_pcc"] = mean([r.get("baseline_pcc") for r in rs])
        if not out and self.metrics.get("model") and len(self.metrics.get("organelles", [])) == 1:
            out[self.metrics["organelles"][0]] = dict(self.metrics["model"])
        return {o: out[o] for o in sorted(out, key=organelle_order)}


def organelle_order(o):
    return (ORGANELLES.index(o), o) if o in ORGANELLES else (len(ORGANELLES), str(o))


def read_eval(path):
    path = Path(path)
    metrics = read_json(path / "metrics.json")
    if metrics is None:
        return None
    rows = []
    if (path / "per_image.csv").exists():
        with open(path / "per_image.csv", newline="") as f:
            for r in csv.DictReader(f):
                for k in list(r):
                    if k in METRICS or k.startswith("baseline_"):
                        r[k] = number(r[k])
                rows.append(r)
    panels = sorted((path / "panels").glob("*.png")) if (path / "panels").is_dir() else []
    return Eval(path, metrics, rows, panels)


def mean(values):
    vals = [v for v in values if v is not None and v == v and abs(v) != float("inf")]
    return sum(vals) / len(vals) if vals else None


def group_rows(rows, keys):
    """{(value of each key, ...): [rows]} of per-image rows."""
    out = {}
    for r in rows:
        out.setdefault(tuple(r.get(k, "") for k in keys), []).append(r)
    return out


def eval_order(e):
    """Test before validation, then by name."""
    return {"test": 0, "validation": 1}.get(e.split, 2), e.name


# ============================================================================ runs
@dataclass
class LogFacts:
    """What a run's log.txt says beyond metrics.csv."""
    start: str = ""
    end: str = ""
    done: bool = False
    epochs: dict = field(default_factory=dict)        # epoch -> {key: value} of the epoch line and its organelles
    planned_epochs: int | None = None
    highlights: list = field(default_factory=list)    # (time, text) of the lines worth showing
    studies: list = field(default_factory=list)       # (study, inputs, fovs, modality, split) of the split table
    early_stop: str = ""
    model: str = ""
    evaluating: bool = False                          # an evaluation started after the last epoch


_HIGHLIGHT = re.compile(r"^(new run|resum|rule |\d+ input slices|split|set |train[ :]|val[ :]|test[ :]|stratum|"
                        r"equivariant|model:|optimiser|lmdb:|training epochs|validation on whole|validation:|"
                        r"early stopping|evaluation \(|model +:|baseline:|leaderboard columns|boosting|done)")


def read_log(path):
    facts = LogFacts()
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return facts
    pending = None                                    # the whole-image organelle line printed before its epoch line
    last_epoch_line = -1
    for i, line in enumerate(lines):
        m = _LINE.match(line)
        if not m:
            continue
        ts, text = m.groups()
        facts.start = facts.start or ts
        facts.end = ts
        body = text.strip()
        if body.startswith("whole images:"):
            pending = {f"whole_{k}_{o}": float(v) for o, s, p in _ORGANELLE.findall(body)
                       for k, v in (("ssim", s), ("pcc", p))}
            continue
        e = _EPOCH.match(body)
        if e:
            epoch, total, rest = int(e.group(1)), int(e.group(2)), e.group(3)
            row = {k: number(v) for k, v in _PAIR.findall(rest)}
            row.update(pending or {})
            pending = None
            facts.epochs[epoch] = row                 # a resumed run repeats epochs: the last one counts
            facts.planned_epochs = total
            last_epoch_line = i
            continue
        sm = _STUDY_ROW.match(body)
        if sm:
            facts.studies.append((int(sm.group(1)), int(sm.group(2)), int(sm.group(3)), sm.group(4), sm.group(5)))
            continue
        if body.startswith("early stopping at"):
            facts.early_stop = body
        if body.startswith("model:"):
            facts.model = body[len("model:"):].strip()
        if body.startswith("evaluation (") and i > last_epoch_line >= 0:
            facts.evaluating = True
        if _HIGHLIGHT.match(body):
            facts.highlights.append((ts, text))
    facts.done = bool(lines) and lines[-1].rstrip().endswith("done")
    seen, studies = set(), []                         # a resumed run prints its split table again
    for row in facts.studies:
        if row[0] not in seen:
            seen.add(row[0])
            studies.append(row)
    facts.studies = studies
    return facts


@dataclass
class Run:
    path: Path
    summary: dict
    config: dict                                      # flat_config of config.yaml
    info: list
    log: LogFacts
    epochs: list                                      # [{epoch, lr, loss_rec, val_whole_ssim_pcc, ..., whole_ssim_<o>}]
    evals: list                                       # [Eval], test before validation
    samples: list
    split: dict = None                                # split.json: how, sets {train|val|test: inputs, fovs, studies,
                                                      # targets}, studies [{study, n_inputs, n_fov, modalities, split}]

    @property
    def name(self):
        return self.path.name

    @property
    def fold(self):
        f = self.summary.get("fold")
        if f is None:
            f = self.config.get("split.fold")
        if f is None:
            m = _RUN_NAME.match(self.name)
            f = int(m.group("fold")) if m else None
        return f

    @property
    def stage(self):
        k = self.summary.get("boost_stage")
        if k:
            return int(k)
        m = re.search(r"_boost(\d+)_", self.name)
        return int(m.group(1)) if m else 1

    @property
    def arch(self):
        return self.summary.get("arch") or self.config.get("model.arch") or (
            _RUN_NAME.match(self.name).group("arch") if _RUN_NAME.match(self.name) else "?")

    @property
    def group(self):
        """What the run is summarised with in its CV (training.cv.group_of): its architecture, and its boosting
        stage after the first."""
        return self.arch if self.stage == 1 else f"{self.arch}_boost{self.stage}"

    @property
    def planned_epochs(self):
        p = self.summary.get("epochs_planned") or self.log.planned_epochs
        if p is None:
            e, d = self.config.get("training.epochs"), self.config.get("training.epochs_decay")
            p = (e or 0) + (d or 0) or None
        return p

    @property
    def decay_start(self):
        """The last epoch at the constant learning rate (linear policy), None if unknown."""
        e = self.config.get("training.epochs")
        return int(e) if e and self.config.get("training.lr_policy", "linear") == "linear" else None

    @property
    def best(self):
        """(best epoch, best value of the selection metric) as summary.json says, else the maximum of
        val_whole_ssim_pcc (or val_ssim_pcc) over the epochs so far."""
        if self.summary.get("best_epoch") is not None:
            return int(self.summary["best_epoch"]), self.summary.get("best_value")
        key = selection_key(self.epochs)
        pts = [(r["epoch"], r[key]) for r in self.epochs if r.get(key) is not None]
        if not pts:
            return None, None
        return max(pts, key=lambda p: p[1])

    def eval(self, split="test"):
        """The run's evaluation of a split: its final one (best.pt, else latest.pt), else any of that split."""
        candidates = [e for e in self.evals if e.split == split]
        names = ("eval_best_val", "eval_latest_val", "eval_best", "eval_latest") if split == "validation" else (
            "eval_best", "eval_latest")
        for name in names:
            found = next((e for e in candidates if e.name == name), None)
            if found:
                return found
        return next(iter(candidates), None)

    @property
    def status(self):
        last = self.epochs[-1]["epoch"] if self.epochs else 0
        if self.log.done:
            return "finished"
        if self.log.evaluating:
            return f"evaluating (training stopped at epoch {last})"
        if self.epochs:
            return f"training: epoch {last} of {self.planned_epochs or '?'}"
        return "starting"

    @property
    def finished(self):
        return self.log.done

    def params(self):
        """The generator's size as the log states it ("10.20M params")."""
        for _, text in self.log.highlights:
            m = re.search(r"\(([\d.]+M) params", text)
            if m:
                return m.group(1)
        return ""


def selection_key(epochs):
    for k in ("val_whole_ssim_pcc", "val_ssim_pcc"):
        if any(r.get(k) is not None for r in epochs):
            return k
    return "val_whole_ssim_pcc"


def is_run(path):
    path = Path(path)
    return path.is_dir() and (path / "log.txt").exists() and (
        (path / "metrics.csv").exists() or (path / "summary.json").exists() or (path / "config.yaml").exists())


def read_run(path):
    path = Path(path)
    log = read_log(path / "log.txt")
    rows = {}
    if (path / "metrics.csv").exists():
        with open(path / "metrics.csv", newline="") as f:
            for r in csv.DictReader(f):
                e = number(r.get("epoch"))
                if e is None:
                    continue
                rows[int(e)] = {k: number(v) for k, v in r.items() if k}
    for e, extra in log.epochs.items():               # the loss terms and organelles only the log has
        row = rows.setdefault(e, {"epoch": float(e)})
        for k, v in extra.items():
            row.setdefault(k, v)
    epochs = []
    for e in sorted(rows):
        r = rows[e]
        r["epoch"] = e
        if r.get("val_whole_ssim_pcc") is None and r.get("val_whole_ssim") is not None and r.get("val_whole_pcc") is not None:
            r["val_whole_ssim_pcc"] = (r["val_whole_ssim"] + r["val_whole_pcc"]) / 2
        epochs.append(r)
    evals = [e for e in (read_eval(p) for p in sorted(path.glob("eval_*")) if p.is_dir()) if e]
    evals.sort(key=eval_order)
    samples = sorted((path / "samples").glob("*.png")) if (path / "samples").is_dir() else []
    return Run(path, read_json(path / "summary.json", {}) or {}, flat_config(read_yaml(path / "config.yaml")),
               read_json(path / "run_info.json", []) or [], log, epochs, evals, samples,
               read_json(path / "split.json"))


# ============================================================================ cross-validations
@dataclass
class CV:
    path: Path
    config: dict
    folds: dict                                       # folds.json: {fold: {val_studies, test_studies, ...}}
    runs: list                                        # the latest run of each (group, fold)
    superseded: list                                  # earlier attempts of the same (group, fold)
    ensembles: list                                   # [Eval] of eval_ensemble_*
    log: list                                         # cv_log.txt lines

    @property
    def name(self):
        return self.path.name

    def groups(self):
        """{group: [runs by fold]}, the architecture's own runs first, then its boosting stages."""
        out = {}
        for r in sorted(self.runs, key=lambda r: (r.stage, r.group, r.fold if r.fold is not None else -1)):
            out.setdefault(r.group, []).append(r)
        return out

    def planned_folds(self):
        """The folds the CV was started for (cv_log.txt: "unet x folds [0, 1, 2]"), else those of folds.json."""
        requested = {r.fold for r in self.runs if r.fold is not None}
        for line in self.log:
            m = re.search(r" x folds \[([\d, ]*)\]", line)
            if m:
                requested.update(int(x) for x in m.group(1).split(",") if x.strip())
        if requested:
            return sorted(requested)
        return sorted(int(k) for k in self.folds) if self.folds else []

    def test_studies(self):
        for v in self.folds.values():
            if v.get("test_studies"):
                return v["test_studies"]
        return []


def is_cv(path):
    path = Path(path)
    return path.is_dir() and ((path / "folds.json").exists() or (path / "cv_log.txt").exists())


def read_cv(path):
    path = Path(path)
    runs = [read_run(p) for p in sorted(path.iterdir()) if is_run(p)]
    runs = [r for r in runs if r.summary.get("stage") != "pretrain_refocus"]
    latest, superseded = {}, []
    for r in runs:                                    # names end in their start time: later = newer
        key = (r.group, r.fold)
        keep = latest.get(key)
        if keep is None:
            latest[key] = r
            continue
        newer, older = (r, keep) if (r.finished, r.name) >= (keep.finished, keep.name) else (keep, r)
        latest[key] = newer
        superseded.append(older)
    ensembles = [e for e in (read_eval(p) for p in sorted(path.glob("eval_ensemble_*")) if p.is_dir()) if e]
    try:
        log = (path / "cv_log.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        log = []
    return CV(path, flat_config(read_yaml(path / "config.yaml")), read_json(path / "folds.json", {}) or {},
              sorted(latest.values(), key=lambda r: (r.stage, r.fold if r.fold is not None else -1)),
              superseded, ensembles, log)
