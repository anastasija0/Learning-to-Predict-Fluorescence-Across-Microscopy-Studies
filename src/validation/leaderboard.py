"""The Light My Cells 2 leaderboard: what is ranked, and our runs ranked the same way.

The challenge ranks every team on 14 columns, each a metric of one organelle averaged over the test images, and
orders the teams by their Mean Position over the 14 (the leaderboard's table):

    nucleus       SSIM  MAE  PCC  E_dist  C_dist
    mitochondria  MAE  PCC  SSIM  E_dist  C_dist
    actin         PCC  SSIM
    tubulin       PCC  SSIM

so nucleus and mitochondria are 10 of the 14 positions, and the distances (MAE, E_dist, C_dist) 6 of them. Every
metric is the organisers' (validation.metrics.compute_official: each image normalised by its own percentiles
2 / 99.8; SSIM with their data range).

    python -m validation.leaderboard runs/cv_a runs/cv_b runs/<run>/eval_best ...

ranks the given evaluations as the challenge ranks teams: each column's position among them (1 = best), and their
Mean Position. An argument is an evaluation folder (or its metrics.json), a run folder (its eval_best), or a
cross-validation folder: each of its ensembles (eval_ensemble_<arch>) and, per architecture, the mean of its folds'
runs. Compare evaluations of the same test images only (the same split and eval settings): the table warns where the
numbers of images differ.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from validation.metrics import HIGHER_IS_BETTER, summarize_by
from validation.provenance import cohort, digest, restore_file_ids, saved_cohort

NAMES = {"ssim": "SSIM", "pcc": "PCC", "mae": "MAE", "ed": "E_dist", "cd": "C_dist"}
COLUMNS = (("nucleus", "ssim"), ("nucleus", "mae"), ("nucleus", "pcc"), ("nucleus", "ed"), ("nucleus", "cd"),
           ("mitochondria", "mae"), ("mitochondria", "pcc"), ("mitochondria", "ssim"), ("mitochondria", "ed"),
           ("mitochondria", "cd"),
           ("actin", "pcc"), ("actin", "ssim"),
           ("tubulin", "pcc"), ("tubulin", "ssim"))


def column_name(organelle, metric):
    return f"{organelle}.{NAMES[metric]}"


def organelle_metrics(organelle):
    """The metrics the leaderboard ranks for one organelle (any case): SSIM and PCC, and for nucleus and
    mitochondria also MAE, E_dist and C_dist; () for an organelle it doesn't rank."""
    o = str(organelle).lower()
    return tuple(m for org, m in COLUMNS if org == o)


def columns(result):
    """{column name: mean over the images} of an evaluation's metrics.json (dict), in the leaderboard's order; None
    where the evaluation has no such organelle or metric."""
    by = {str(k).lower(): v for k, v in (result.get("by_organelle") or {}).items()}
    if not by and len(result.get("organelles", [])) == 1:              # a single-organelle run: "model" is it
        by = {result["organelles"][0].lower(): result.get("model", {})}
    return {column_name(o, m): (by.get(o) or {}).get(m) for o, m in COLUMNS}


def counts(result):
    """{organelle: number of images} of an evaluation."""
    by = {str(k).lower(): v for k, v in (result.get("by_organelle") or {}).items()}
    return {o: (by.get(o) or {}).get("n") for o in dict.fromkeys(o for o, _ in COLUMNS)}


def positions(table):
    """{entry: {column: position}} and {entry: mean position} of rows {entry: {column: value}}: per column, 1 for the
    best value (ties share the best position, as competition ranking), only columns with a finite value for every
    entry are ranked. The mean uses the same denominator for all entries."""
    pos = {e: {} for e in table}
    for o, m in COLUMNS:
        c = column_name(o, m)
        vals = {e: row[c] for e, row in table.items() if row.get(c) is not None and math.isfinite(row[c])}
        if len(vals) != len(table):
            continue
        higher = HIGHER_IS_BETTER[m]
        for e, v in vals.items():                          # equal to 1e-12 is a tie (means of the same numbers)
            pos[e][c] = 1 + sum(1 for w in vals.values()
                                if not math.isclose(w, v, rel_tol=1e-12, abs_tol=1e-15) and (w > v if higher else w < v))
    mean = {e: (sum(p.values()) / len(p) if p else float("nan")) for e, p in pos.items()}
    return pos, mean


def _load(path):
    path = Path(path)
    result = json.loads(path.read_text())
    if path.name == "metrics.json":
        result["cohort_id"] = saved_cohort(result, path.parent)
        if "fold_ids" not in result:
            summary = path.parent.parent / "summary.json"
            if summary.exists():
                fold = json.loads(summary.read_text()).get("fold")
                result["fold_ids"] = [] if fold is None else [fold]
            elif path.parent.name.startswith("eval_ensemble_"):
                result["fold_ids"] = None
    return result


def comparable(results):
    if any(not r.get("cohort_id") or r.get("fold_ids", []) is None for r in results):
        return False
    return len({(r["cohort_id"], tuple(sorted(r.get("fold_ids", [])))) for r in results}) == 1


def _eval_dir(run):
    for name in ("eval_best", "eval_latest"):
        if (run / name / "metrics.json").exists():
            return run / name
    return None


def _fold_mean(results):
    """One result whose by_organelle is the mean over results (folds) of their per-organelle means; n = the
    smallest n of a fold (they evaluate the same test images)."""
    by = {}
    for o, _ in COLUMNS:
        rows = [r for r in ({str(k).lower(): v for k, v in (res.get("by_organelle") or {}).items()}.get(o)
                            for res in results) if r]
        if len(rows) != len(results):
            continue
        keys = set.intersection(*(set(r) for r in rows))
        by[o] = {k: sum(r[k] for r in rows) / len(rows) for k in keys if k != "n"
                 and all(isinstance(r[k], (int, float)) for r in rows)}
        by[o]["n"] = min(r.get("n", 0) for r in rows)
    return {"by_organelle": by, "folds": len(results), "cohort_id": results[0]["cohort_id"]}


def validation_entries(path):
    """Pool validation rows from distinct folds, weighting each scored image equally."""
    path = Path(path)
    groups = {}
    for summary in sorted(path.glob("*/summary.json")):
        run = summary.parent
        meta = json.loads(summary.read_text())
        fold = meta.get("fold")
        if fold is None or meta.get("stage") == "pretrain_refocus":
            continue
        for checkpoint in ("best", "latest"):
            folder = run / f"eval_{checkpoint}_val"
            if (folder / "metrics.json").is_file():
                break
        else:
            continue
        result = _load(folder / "metrics.json")
        if result.get("split") != "val" or result.get("fold_ids") != [fold]:
            raise ValueError(f"{folder}: expected validation results from fold {fold}")
        with (folder / "per_image.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"{folder}: empty validation scores")
        restore_file_ids(rows, run / "split_images.json")
        stage = meta.get("boost_stage") or 1
        arch = meta["arch"] if stage == 1 else f"{meta['arch']}_boost{stage}"
        folds = groups.setdefault(arch, {})
        if fold in folds:
            raise ValueError(f"{path}: multiple validation runs for {arch} fold {fold}")
        folds[fold] = rows

    out = []
    for arch, folds in groups.items():
        ids = sorted(folds)
        rows, seen = [], set()
        for fold in ids:
            inputs = {r["input_id"] or (r["source"], r["key"]) for r in folds[fold]}
            pairs = [(r["source"], r["key"], r["organelle"]) for r in folds[fold]]
            if seen.intersection(inputs) or len(pairs) != len(set(pairs)):
                raise ValueError(f"{path}: overlapping validation examples in {arch} fold {fold}")
            seen.update(inputs)
            rows.extend(folds[fold])
        verified = all(r["input_id"] and r["target_id"] for r in rows)
        cohort_id = digest([(k, cohort(folds[k])) for k in ids]) if verified else None
        out.append((f"{path.name}/{arch} (validation folds {','.join(map(str, ids))})",
                    {"fold_ids": ids, "cohort_id": cohort_id,
                     "by_organelle": summarize_by(rows, "organelle")}))
    return out


def entries(path):
    """[(label, metrics.json dict)] of one command-line argument (see the module docstring)."""
    path = Path(path)
    if path.is_file():
        return [(str(path.parent), _load(path))]
    if (path / "metrics.json").exists():
        return [(str(path), _load(path / "metrics.json"))]
    if (path / "summary.json").exists():                                  # a run folder
        e = _eval_dir(path)
        return [(f"{path} ({e.name})", _load(e / "metrics.json"))] if e else []
    out = []
    for p in sorted(path.glob("eval_ensemble_*/metrics.json")):
        out.append((f"{path.name}/{p.parent.name}", _load(p)))
    folds = {}
    for run in sorted(q for q in path.iterdir() if q.is_dir() and (q / "summary.json").exists()):
        summary = _load(run / "summary.json")
        if summary.get("stage") == "pretrain_refocus":                   # as training.cv.is_pretrain
            continue
        e = _eval_dir(run)
        if e is None:
            continue
        k = summary.get("boost_stage") or 1
        arch = summary.get("arch", "?") if k == 1 else f"{summary.get('arch', '?')}_boost{k}"
        fold = summary.get("fold")
        result = _load(e / "metrics.json")
        if fold is None:
            out.append((f"{path.name}/{run.name}", result))
        else:
            folds.setdefault(arch, {})[fold] = result
    for arch, by_fold in sorted(folds.items()):
        ids = sorted(by_fold)
        results = [by_fold[k] for k in ids]
        if len({r.get("cohort_id") for r in results}) == 1 and results[0].get("cohort_id"):
            out.append((f"{path.name}/{arch} (mean of {len(ids)} folds)", {**_fold_mean(results), "fold_ids": ids}))
        else:
            out.extend((f"{path.name}/{arch} fold {k}", {**by_fold[k], "fold_ids": [k]}) for k in ids)
    return out


def _fmt(v, metric):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.4f}" if metric in ("ssim", "pcc", "cd") else f"{v:.4g}"


def report(items, out=None):
    """Print the 14 columns of each (label, result), each column's positions among them and the Mean Position."""
    out = out or sys.stdout
    table = {label: columns(result) for label, result in items}
    pos, mean = positions(table)
    width = max(12, *(len(label) for label in table))
    heads = [column_name(o, m) for o, m in COLUMNS]
    print(f"{'':{width}}  " + "  ".join(f"{h:>15}" for h in heads), file=out)
    for label, row in table.items():
        print(f"{label:{width}}  " + "  ".join(f"{_fmt(row[h], m):>15}" for h, (_, m) in zip(heads, COLUMNS)),
              file=out)
    if len(table) > 1:
        ns = {label: counts(result) for label, result in items}
        for o in dict.fromkeys(o for o, _ in COLUMNS):
            seen = {ns[label][o] for label in ns if ns[label][o] is not None}
            if len(seen) > 1:
                print(f"warning: {o} was scored on different numbers of images ({sorted(seen)}): compare evaluations "
                      "of the same test images", file=out)
        if not comparable([result for _, result in items]):
            print("Mean Position unavailable: the image cohort, folds and processing mode must match.", file=out)
            return {label: {} for label in table}, {label: float("nan") for label in table}
        observed = len(next(iter(pos.values())))
        if not observed:
            print("Mean Position unavailable: no shared finite columns.", file=out)
            return pos, mean
        print(f"\npositions (1 = best of these {len(table)}), over {observed} of {len(COLUMNS)} common columns:", file=out)
        print(f"{'':{width}}  {'Mean Position':>13}  " + "  ".join(f"{h:>15}" for h in heads), file=out)
        for label in sorted(table, key=lambda e: mean[e]):
            print(f"{label:{width}}  {mean[label]:>13.2f}  "
                  + "  ".join(f"{pos[label].get(h, '-'):>15}" for h in heads), file=out)
    return pos, mean


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rank evaluations as the Light My Cells 2 leaderboard ranks teams "
                                                 "(see the module docstring).")
    parser.add_argument("paths", nargs="+", help="evaluation folders or metrics.json, run folders, CV folders")
    parser.add_argument("--validation", action="store_true", help="pool the per-image out-of-fold scores of CV folders")
    args = parser.parse_args(argv)
    read = validation_entries if args.validation else entries
    items = [item for p in args.paths for item in read(p)]
    if not items:
        raise SystemExit("no evaluation found in " + ", ".join(args.paths))
    report(items)


if __name__ == "__main__":
    main()
