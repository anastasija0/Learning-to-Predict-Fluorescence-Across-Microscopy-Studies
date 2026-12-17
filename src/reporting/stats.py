"""Numbers the report's tables and findings share: per-organelle means of evaluations, means over folds, per-study
means, and the leaderboard's 14 columns."""
from __future__ import annotations

from dataclasses import dataclass, field

from reporting.collect import group_rows, mean, organelle_order
from validation import leaderboard

SCORE_KEYS = ("n", "ssim", "pcc", "mae", "ed", "cd", "base_ssim", "base_pcc")


def per_study(rows, metric):
    """{(organelle, study): mean of metric} over per-image rows."""
    return {(o, int(s)): mean([r.get(metric) for r in rs]) for (o, s), rs in group_rows(rows, ("organelle", "study")).items()}


def per_group(rows, keys, metrics=("ssim", "pcc")):
    """[(group values..., n, mean of each metric)] of per-image rows grouped by keys, organelles in their order."""
    out = []
    for k, rs in group_rows(rows, keys).items():
        out.append((*k, len(rs), *[mean([r.get(m) for r in rs]) for m in metrics]))

    def order(t):
        rest = [(int(v) if str(v).lstrip("-").isdigit() else 10 ** 6, str(v)) for v in t[1:len(keys)]]
        return (organelle_order(t[0]), rest)
    return sorted(out, key=order)


def board_row(organelles):
    """{leaderboard column: value} of {organelle: {metric: value}}."""
    by = {str(o).lower(): v for o, v in organelles.items()}
    return {leaderboard.column_name(o, m): (by.get(o) or {}).get(m) for o, m in leaderboard.COLUMNS}


@dataclass
class Entry:
    """Runs summarised together: a CV's group (its architecture, or one boosting stage), or a single run."""
    label: str
    runs: list
    source: str = ""
    ensembles: dict = field(default_factory=dict)          # {"network": Eval} of the folds' ensemble

    def folds(self, split="test"):
        return sorted(r.fold for r in self.runs if r.eval(split) is not None and r.fold is not None)

    def by_fold(self, split="test"):
        """{fold: {organelle: {metric: value}}} of the runs that have that evaluation."""
        out = {}
        for r in self.runs:
            e = r.eval(split)
            if e is not None:
                out[r.fold if r.fold is not None else 0] = e.organelles()
        return out

    def mean(self, split="test", folds=None):
        """{organelle: {metric: mean over the folds (those in `folds` only, if given)}}, with "folds": the count."""
        bf = {f: v for f, v in self.by_fold(split).items() if folds is None or f in folds}
        return mean_over(bf.values())

    def rows(self, split="test", folds=None):
        """Per-image rows of every fold's evaluation, each with its fold."""
        out = []
        for r in self.runs:
            e = r.eval(split)
            if e is not None and (folds is None or r.fold in folds):
                out.extend({**row, "fold": r.fold} for row in e.rows)
        return out


def scored(entries, split="test"):
    """(the entries that have this evaluation in at least one fold, the folds all of those have)."""
    have = [e for e in entries if e.folds(split)]
    common = sorted(set.intersection(*(set(e.folds(split)) for e in have))) if have else []
    compatible = []
    for fold in common:
        ids = {r.eval(split).cohort_id for e in have for r in e.runs
               if r.fold == fold and r.eval(split)}
        if len(have) == 1 or (len(ids) == 1 and None not in ids):
            compatible.append(fold)
    return have, compatible


def mean_over(organelle_dicts):
    """The mean of several {organelle: {metric: value}} (one per fold), metric by metric."""
    dicts = list(organelle_dicts)
    out = {}
    for o in sorted({o for d in dicts for o in d}, key=organelle_order):
        vals = [d[o] for d in dicts if o in d]
        out[o] = {k: mean([v.get(k) for v in vals]) for k in SCORE_KEYS if len(vals) == len(dicts) and all(v.get(k) is not None for v in vals)}
        out[o]["folds"] = len(vals)
    return out


def spread(by_fold, organelle, metric):
    """(min, max) of a metric over the folds, None with fewer than two."""
    vals = [d[organelle].get(metric) for d in by_fold.values() if organelle in d and d[organelle].get(metric) is not None]
    return (min(vals), max(vals)) if len(vals) > 1 else None


def ssim_pcc(organelles):
    """The mean of SSIM and PCC over the organelles (the selection metric's form)."""
    vals = [v for d in organelles.values() for v in (d.get("ssim"), d.get("pcc")) if v is not None]
    return sum(vals) / len(vals) if vals else None
