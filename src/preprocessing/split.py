"""Split the pairs into train / val / test, stratified, without leaks; pick the ones available on this machine.

Config section `split:`

    ratios: {train: 0.7, val: 0.15, test: 0.15}
    group_by: study            # the unit kept whole: never in two sets
    stratify_by: [modality]    # strata, each split by the ratios on its own
    balance: sqrt_images       # what the ratios count: images | sqrt_images | fovs | groups
    pin: {train: [25, 26]}     # groups placed first, outside the ratios
    shuffle: true              # random assignment (seeded by seed)
    seed: 42

1. Every pair belongs to a group (group_by: study, fov, microscope, cell_line or any SQL expression over the
   train_pairs view). A group goes to one set whole. Z-slices of one field of view are near copies, so a group
   must keep each field of view together; grouping by study also keeps a microscope and its cells out of the
   sets the model is scored on (finer groups give optimistic scores).
2. Groups are sorted into strata by the stratify_by predicates (a group's stratum: the most common among its
   pairs). Strata with fewer groups than there are sets are pooled into one.
3. Pinned groups go to their set first and don't count toward the ratios (e.g. LMC1's studies 25 and 26, 78% of
   its images, which no ratio counted in images can place well).
4. In each stratum, groups are assigned one by one to the set furthest below its share of the stratum (ratios,
   counted in images, sqrt(images) as study_balance: sqrt samples, fields of view or groups). Largest group first is the deterministic split (what earlier
   versions did); with shuffle, many random orders are tried and one of those closest to the ratios is drawn.
So every set gets each stratum in about the same proportion.

Also: split.file (reuse an earlier run's split.json), split.val_studies / test_studies (by hand). Without a
split section the ratios are [1 - val_frac, val_frac, 0], by study, largest first: the split of earlier versions.

K-fold cross-validation (split.folds: K, split.fold: k): the test set is made exactly as above (so it is the same
with and without folds), then the groups of train + val that aren't pinned are dealt into K folds of equal share,
stratum by stratum, the same way (to the fold furthest below 1/K). Fold k is the validation set, the other folds and
the pinned groups train. Groups never cross folds, so a fold's validation scores are on unseen groups, as before.
training.cv trains every fold.

Run on its own to see the split, without training:
    python -m preprocessing.split --config configs/pix2pix_baseline/nucleus.yaml --dataset S-BIAD1047
"""
from __future__ import annotations

import json
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from catalog.db import DATASETS, dataset_name
from preprocessing.pairs import (Sample, available, dataset_summary, drop_by_rules, find_pairs, group_samples, near_focus,
                                 select_z, spread_subset)
from training import config as config_mod

SETS = ("train", "val", "test")
TRIES = 300                     # random orders tried per stratum (shuffle)
TOLERANCE = 0.02                # orders this close to the best (sum of |share - ratio|) are drawn from
POOLED = ("(small strata)",)


def _order(value):
    """Sort key for group / stratum values of any type (numbers first, then text, None last)."""
    if isinstance(value, tuple):
        return tuple(_order(v) for v in value)
    if value is None:
        return (2, "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, value)
    return (1, str(value))


def _text(stratum):
    return " / ".join("unknown" if v is None else str(v) for v in stratum) or "all"


# ============================================================================ groups and strata
def group_table(pairs, group_by="study", stratified=True):
    """{group: {n_inputs, fovs, studies, modalities, stratum}}; a group must keep each field of view together.
    Without stratify_by (stratified=False) every group is in one stratum, whatever the pairs carry."""
    table, fov_group = {}, {}
    for p in pairs:
        g = p.group if p.group is not None else ("(none)" if group_by != "study" else p.study)
        fov = (p.source, p.study, p.set_no)
        if fov_group.setdefault(fov, g) != g:
            raise SystemExit(f"split group_by {group_by!r} puts the slices of field of view Study_{p.study}/image_"
                             f"{p.set_no} in several groups ({fov_group[fov]!r}, {g!r}): its z-slices are near "
                             "copies, a group must keep each field of view together (e.g. study or fov)")
        e = table.setdefault(g, {"n_inputs": 0, "fovs": set(), "studies": set(), "modalities": set(),
                                 "strata": Counter(), "pins": set()})
        e["pins"].update(s for pair in getattr(p, "pairs", (p,)) for s in getattr(pair, "pinned", ()))
        e["n_inputs"] += 1
        e["fovs"].add(fov)
        e["studies"].add(p.study)
        e["modalities"].add(p.modality)
        e["strata"][p.stratum if stratified else ()] += 1
    for e in table.values():
        e["stratum"] = max(e["strata"].items(), key=lambda kv: (kv[1], _order(kv[0])))[0]
    return table


def size(entry, balance):
    return {"images": entry["n_inputs"], "sqrt_images": entry["n_inputs"] ** 0.5, "fovs": len(entry["fovs"]),
            "groups": 1}[balance]


def assign_groups(groups, sizes, ratios, shuffle, rng):
    """{group: set} for the groups of one stratum, and its deviation from the ratios (sum of |share - ratio|).
    ratios: {set: share}, in order (ties go to the first); the sets can be anything, e.g. folds 0..K-1."""
    names = list(ratios)
    active = [s for s in names if ratios[s] > 0]

    def greedy(order):
        total = sum(sizes[g] for g in order) or 1
        want = {s: ratios[s] * total for s in active}
        have = dict.fromkeys(active, 0.0)
        out = {}
        for g in order:                           # to the set furthest below its share; ties: train, val, test
            side = max(active, key=lambda s: (want[s] - have[s], -names.index(s)))
            out[g] = side
            have[side] += sizes[g]
        return sum(abs(have[s] / total - ratios[s]) for s in active), out

    base = sorted(groups, key=lambda g: (-sizes[g], _order(g)))      # largest first: the deterministic split
    candidates = [greedy(base)]
    if shuffle and len(base) > 1:
        for _ in range(TRIES):
            order = base[:]
            rng.shuffle(order)
            candidates.append(greedy(order))
        best = min(dev for dev, _ in candidates)
        candidates = [c for c in candidates if c[0] <= best + TOLERANCE]
        return candidates[rng.randrange(len(candidates))]
    return candidates[0]


def stratified(table, cfg, log=print):
    """{group: set} for every group, stratum by stratum, and {stratum: [groups]} (after pooling)."""
    ratios, active = cfg.ratios, [s for s in SETS if cfg.ratios[s] > 0]
    pinned, absent = {}, []
    for s, spec in (cfg.split_pin or {}).items():
        groups = sorted((g for g, e in table.items() if s in e["pins"]), key=_order) if isinstance(spec, dict) else spec
        if isinstance(spec, dict) and not groups:
            log(f"split: pin {s} {spec} matches no group")
        for g in groups:
            if g not in table:                    # e.g. a study this dataset / catalog doesn't have
                absent.append(g)
                continue
            if pinned.setdefault(g, s) != s:
                raise SystemExit(f"split pin: group {g!r} pinned to {pinned[g]} and {s}")
    if absent:
        log(f"split: pinned {cfg.split_group_by} {sorted(absent, key=_order)} not in the data, ignored")
    if pinned:
        log("split: pinned " + "; ".join(f"{s} {sorted((g for g in pinned if pinned[g] == s), key=_order)}"
                                         for s in SETS if s in pinned.values()))
    strata = defaultdict(list)
    for g, e in table.items():
        if g not in pinned:
            strata[e["stratum"]].append(g)
    small = [s for s, gs in strata.items() if len(gs) < len(active)]
    if small and len(strata) > 1:
        log(f"split: strata with fewer than {len(active)} groups pooled together: "
            + ", ".join(_text(s) for s in sorted(small, key=_order)))
        for s in small:
            strata[POOLED] += strata.pop(s)
    rng = random.Random(cfg.split_seed)
    assign = dict(pinned)
    for stratum in sorted(strata, key=_order):
        groups = strata[stratum]
        _, out = assign_groups(groups, {g: size(table[g], cfg.split_balance) for g in groups}, ratios,
                               cfg.split_shuffle, rng)
        assign.update(out)
    empty = [s for s in active if s not in assign.values()]
    if empty:
        raise SystemExit(f"could not split: {len(table)} groups ({cfg.split_group_by}) leave {empty} empty; use finer "
                         "groups (e.g. group_by: fov), fewer strata or other ratios, or pick studies by hand")
    return assign, dict(strata)


def deal_folds(table, side, strata, cfg, log=print):
    """{group: fold} for the groups of train + val that aren't pinned: K folds of equal share (counted as the
    ratios are), stratum by stratum; strata with fewer than K groups are pooled."""
    k = cfg.split_folds
    shares = {f: 1.0 / k for f in range(k)}
    by = defaultdict(list)
    for stratum, groups in strata.items():
        for g in groups:
            if side[g] != "test":
                by[stratum].append(g)
    small = [s for s, gs in by.items() if len(gs) < k]
    if small and len(by) > 1:
        log(f"split: strata with fewer than {k} groups pooled for the folds: "
            + ", ".join(_text(s) for s in sorted(small, key=_order)))
        for s in small:
            by[POOLED] = by.get(POOLED, []) + by.pop(s)
    n = sum(len(gs) for gs in by.values())
    if n < k:
        raise SystemExit(f"could not make {k} folds: only {n} groups ({cfg.split_group_by}) outside the test set and "
                         "the pins; use fewer folds (e.g. --split-folds 3: leave-one-study-out for 3 studies) or "
                         "finer groups (--split-group-by fov)")
    rng = random.Random(f"{cfg.split_seed}-folds")
    fold = {}
    for stratum in sorted(by, key=_order):
        groups = by[stratum]
        _, out = assign_groups(groups, {g: size(table[g], cfg.split_balance) for g in groups}, shares,
                               cfg.split_shuffle, rng)
        fold.update(out)
    empty = [f for f in range(k) if f not in fold.values()]
    if empty:
        raise SystemExit(f"could not make {k} folds: folds {empty} got no group; use fewer folds or finer groups")
    return fold


# ============================================================================ the split
def make_split(cfg, pairs, log=print, *, replay_partition=False):
    """{'train': [...], 'val': [...], 'test': [...]} of all pairs, plus a report (what split.json stores)."""
    table = group_table(pairs, cfg.split_group_by, bool(cfg.split_stratify_by))
    strata, folds = None, None
    if cfg.split_file:
        saved = json.loads(Path(cfg.split_file).read_text())
        reconstruct = cfg.split_folds and not replay_partition
        if reconstruct and (saved.get("folds") != cfg.split_folds or not saved.get("groups")
                                or saved.get("group_by") != cfg.split_group_by):
            raise SystemExit(f"{cfg.split_file}: need saved group assignments for {cfg.split_folds} folds")
        if "groups" in saved and saved.get("group_by") == cfg.split_group_by:
            by_group = {g["group"]: g["split"] for g in saved["groups"]}
            if len(by_group) != len(saved["groups"]) or set(by_group.values()) - set(SETS):
                raise SystemExit(f"{cfg.split_file}: duplicate groups or unknown split names")
            missing = [g for g in table if g not in by_group]
            if missing:
                raise SystemExit(f"{cfg.split_file} doesn't place groups {sorted(missing, key=_order)[:20]}")
            side = {g: by_group[g] for g in table}
            if reconstruct:
                folds = {g["group"]: g["fold"] for g in saved["groups"] if g.get("fold") is not None}
                if set(folds.values()) != set(range(cfg.split_folds)):
                    raise SystemExit(f"{cfg.split_file}: incomplete fold assignments")
                train_pin = (saved.get("pin") or {}).get("train", [])
                for group in table:
                    pinned = "train" in table[group]["pins"] if isinstance(train_pin, dict) else group in train_pin
                    if group in folds:
                        if side[group] == "test":
                            raise SystemExit(f"{cfg.split_file}: test group {group} has a validation fold")
                        side[group] = "val" if folds[group] == cfg.split_fold else "train"
                    elif side[group] != "test" and not (side[group] == "train" and pinned):
                        raise SystemExit(f"{cfg.split_file}: group {group} has no assigned fold")
        else:                                     # an older split.json: by study
            by_study = {int(s["study"]): s["split"] for s in saved["studies"]}
            missing = sorted({p.study for p in pairs} - set(by_study))
            if missing:
                raise SystemExit(f"{cfg.split_file} doesn't place studies {missing}")
            if "mixed" in by_study.values():
                raise SystemExit(f"{cfg.split_file} has studies in several sets: reuse it with the same group_by")
            side = None
        how = f"from {cfg.split_file}"
    elif cfg.val_studies or cfg.test_studies:
        present = {p.study for p in pairs}
        unknown = (set(cfg.val_studies) | set(cfg.test_studies)) - present
        if unknown:
            raise SystemExit(f"val/test studies {sorted(unknown)} have no {'/'.join(cfg.organelles)} pairs")
        by_study = {s: "test" if s in cfg.test_studies else "val" if s in cfg.val_studies else "train"
                    for s in present}
        side, how = None, "studies picked by hand"
    else:
        side, strata = stratified(table, cfg, log)
        if cfg.split_folds:
            folds = deal_folds(table, side, strata, cfg, log)
            for g in table:
                if side[g] != "test":
                    side[g] = "val" if folds.get(g) == cfg.split_fold else "train"
        r = cfg.ratios
        how = (f"by {cfg.split_group_by}" + (f", stratified by {', '.join(cfg.split_stratify_by)}"
                                              if cfg.split_stratify_by else "")
               + (f", pinned {cfg.split_pin}" if cfg.split_pin else "")
               + f", {' / '.join(f'{s} {r[s]:g}' for s in SETS if r[s] > 0)} of {cfg.split_balance}, "
               + (f"shuffled (seed {cfg.split_seed})" if cfg.split_shuffle else "largest first")
               + (f"; fold {cfg.split_fold} of {cfg.split_folds} is val" if cfg.split_folds else ""))

    def group_of(p):
        return p.group if p.group is not None else ("(none)" if cfg.split_group_by != "study" else p.study)

    which = (lambda p: side[group_of(p)]) if side is not None else (lambda p: by_study[p.study])
    split = {s: [p for p in pairs if which(p) == s] for s in SETS}
    if not split["train"] or not split["val"]:
        raise SystemExit("could not split: train or val is empty (need more groups, or set the studies by hand)")
    rep = report(cfg, pairs, split, table, side, strata, how)
    if folds is not None:
        rep.update(folds=cfg.split_folds, fold=cfg.split_fold)
        for g in rep.get("groups", []):
            g["fold"] = folds.get(g["group"])
    return split, rep


def report(cfg, pairs, split, table, side, strata, how):
    total = len(pairs)
    where = {id(p): s for s in SETS for p in split[s]}
    per_study = defaultdict(lambda: {"n_inputs": 0, "fovs": set(), "modalities": set(), "sets": set()})
    for p in pairs:
        e = per_study[p.study]
        e["n_inputs"] += 1
        e["fovs"].add(p.set_no)
        e["modalities"].add(p.modality)
        e["sets"].add(where[id(p)])
    studies = [dict(study=s, n_inputs=e["n_inputs"], n_fov=len(e["fovs"]), modalities=",".join(sorted(e["modalities"])),
                    split=next(iter(e["sets"])) if len(e["sets"]) == 1 else "mixed")
               for s, e in sorted(per_study.items(), key=lambda kv: (-kv[1]["n_inputs"], kv[0]))]
    sets = {}
    for s in SETS:
        ps = split[s]
        sets[s] = {"inputs": len(ps), "share": round(len(ps) / total, 4),
                   "fovs": len({(p.source, p.study, p.set_no) for p in ps}),
                   "studies": sorted({p.study for p in ps}),
                   "groups": len({g for g in table if side and side[g] == s}) if side else None,
                   "targets": {o: sum(o in getattr(p, "organelles", ()) for p in ps) for o in cfg.organelles}}
    out = {
        "how": how, "organelles": cfg.organelles, "index": cfg.index,
        **({"dataset": cfg.dataset} if cfg.dataset else {}),
        "ratios": cfg.ratios, "group_by": cfg.split_group_by, "stratify_by": cfg.split_stratify_by,
        "balance": cfg.split_balance, "pin": cfg.split_pin, "shuffle": cfg.split_shuffle, "seed": cfg.split_seed,
        "n_inputs": total, "shares": {s: sets[s]["share"] for s in SETS}, "val_frac": sets["val"]["share"],
        "sets": sets,
        "train_studies": sets["train"]["studies"], "val_studies": sets["val"]["studies"],
        "test_studies": sets["test"]["studies"],
        "studies": studies,
    }
    if side:
        out["groups"] = [dict(group=g, stratum=_text(table[g]["stratum"]), n_inputs=table[g]["n_inputs"],
                              n_fov=len(table[g]["fovs"]), studies=sorted(table[g]["studies"]), split=side[g])
                         for g in sorted(table, key=lambda g: (-table[g]["n_inputs"], _order(g)))]
    if strata:
        out["strata"] = {}
        for stratum, groups in sorted(strata.items(), key=lambda kv: _order(kv[0])):
            inputs = sum(table[g]["n_inputs"] for g in groups) or 1
            out["strata"][_text(stratum)] = {
                s: {"groups": sum(side[g] == s for g in groups),
                    "share": round(sum(table[g]["n_inputs"] for g in groups if side[g] == s) / inputs, 4)}
                for s in SETS}
    return out


def choose_dataset(cfg, ask=input, interactive=None):
    """Make sure the run has a dataset (index=db): asked in a terminal, else an error naming the choices."""
    if cfg.index != "db" or cfg.dataset:
        return cfg.dataset
    counts, names = dataset_summary(cfg), list(DATASETS)
    lines = [f"{name:<11} {DATASETS[name]}: {counts[name][0]} input images in {counts[name][1]} studies"
             for name in names]
    if not (sys.stdin.isatty() if interactive is None else interactive):
        raise SystemExit("Choose the dataset to train on with --dataset (or dataset: in the YAML):\n"
                         + "\n".join(f"  {line}" for line in lines))
    print("Which dataset do you want to train on?")
    for i, line in enumerate(lines, 1):
        print(f"  {i}) {line}")
    for _ in range(3):
        try:
            answer = ask(f"dataset [1-{len(names)}, or its name] (next time: --dataset NAME): ").strip()
        except EOFError:
            break
        name = names[int(answer) - 1] if answer.isdigit() and 1 <= int(answer) <= len(names) else dataset_name(answer)
        if name:
            cfg.dataset = name
            return name
        print(f"  {answer!r} is none of them")
    raise SystemExit("no dataset chosen")


def print_report(report, log=print):
    if report.get("dataset"):
        log(f"dataset {report['dataset']}: {DATASETS.get(report['dataset'], '')}")
    log(f"split ({report['how']}): {report['n_inputs']} input images")
    active = [s for s in SETS if report["sets"][s]["inputs"]]
    log(f"  {'set':<6} {'groups':>6} {'studies':>7} {'fovs':>6} {'inputs':>7}  share of images")
    for s in active:
        e = report["sets"][s]
        groups = "" if e["groups"] is None else e["groups"]
        log(f"  {s:<6} {groups:>6} {len(e['studies']):>7} {e['fovs']:>6} {e['inputs']:>7}  {e['share']:.1%}")
    if len(report.get("organelles") or []) > 1:
        for s in active:
            log(f"  {s} targets: " + ", ".join(f"{o} {n}" for o, n in report["sets"][s]["targets"].items()))
    for stratum, by_set in (report.get("strata") or {}).items():
        log(f"  stratum {stratum}: " + " | ".join(f"{s} {by_set[s]['groups']} groups ({by_set[s]['share']:.0%})"
                                                  for s in active))
    log(f"  {'study':>5} {'inputs':>7} {'fov':>5} {'modality':>8}  split")
    for s in report["studies"]:
        log(f"  {s['study']:>5} {s['n_inputs']:>7} {s['n_fov']:>5} {s['modalities']:>8}  {s['split']}")
    for s in active:
        log(f"  {s} studies: {report['sets'][s]['studies']}")


class Manifest:
    """What the filters after the split leave out of each set, target by target, and why (split_images.json)."""

    def __init__(self):
        self.left = {s: [] for s in SETS}

    def step(self, name, before, after, reason):
        """Record what went from `before` to `after` in set `name`; reason: text, or a function of the pair."""
        kept = {s.key: set(s.organelles) for s in after}
        for sample in before:
            have = kept.get(sample.key, set())
            for p in sample.pairs:
                if p.organelle not in have:
                    self.left[name].append({"key": sample.key, "organelle": p.organelle,
                                            "reason": reason(p) if callable(reason) else reason})


def filter_sets(cfg, split, log=print, manifest=None, local_only=True):
    """The split's sets after the preprocessing rules (drop_from), the z selection and the defocus limit (train),
    and, with local_only, without what isn't on this machine; each step recorded in `manifest`."""
    def track(name, before, after, reason):
        if manifest is not None:
            manifest.step(name, before, after, reason)
        return after

    sets = {}
    for name in SETS:
        ps = split[name]
        ps = track(name, ps, drop_by_rules(ps, name, log), lambda p, name=name: "rule " + ", ".join(
            f"'{rule}'" for s, rule in p.dropped_by if s == name))
        if name == "train":
            ps = track(name, ps, select_z(ps, cfg.z_mode), f"z_mode {cfg.z_mode}: another slice of its stack is used")
            if cfg.max_defocus_um:
                ps = track(name, ps, near_focus(ps, cfg.max_defocus_um, log, "train"),
                           f"more than {cfg.max_defocus_um:g} µm from its target's focal plane")
        if local_only and ps:
            ps = track(name, ps, available(ps, log, name), "not on this machine")
        sets[name] = ps
    return sets


def scored(cfg, sets):
    """{'validation': keys of the val images validated every epoch, 'evaluated': keys of the images of the final
    evaluation} (the same choice training makes)."""
    final = sets["test"] or sets["val"]
    return {"validation": {s.key for s in spread_subset(select_z(sets["val"], cfg.z_mode), cfg.val_pairs, cfg.seed)},
            "evaluated": {s.key for s in spread_subset(select_z(final, cfg.eval_z_mode), cfg.eval_pairs, cfg.seed)}}


def write_manifest(path, cfg, rep, sets, manifest):
    """split_images.json: every input image of train / val / test with its targets, what the filters left out and
    why. One image per line, so it reads and diffs well."""
    marks = scored(cfg, sets)

    def entry(s, name):
        e = {"key": s.key, "study": s.study, "fov": s.set_no, "modality": s.modality, "z": s.z, "input": s.input_id,
             "targets": {p.organelle: p.target_id for p in s.pairs}, "local": s.available}
        if name == "val":
            e["validation"] = s.key in marks["validation"]
        e["evaluated"] = s.key in marks["evaluated"]
        return e

    head = {
        "dataset": cfg.dataset, "organelles": cfg.organelles, "split": rep["how"],
        "about": {
            "train / val / test": "the input images each set uses (one per z-slice), with the target of each organelle",
            "input, targets": "<source>/<path in the source>, as in the catalog",
            "local": "the input and its targets are on the machine that wrote this file",
            "validation": f"one of the {cfg.val_pairs} val images whose patches are scored every epoch",
            "evaluated": f"one of the {cfg.eval_pairs} images (z_mode {cfg.eval_z_mode}) of the final evaluation",
            "left_out": "images (or one of their targets) assigned to a set but not used, and why"},
        "counts": {s: {"inputs": len(sets[s]),
                       "targets": {o: sum(o in x.organelles for x in sets[s]) for o in cfg.organelles},
                       "left_out": len(manifest.left[s])} for s in SETS},
    }
    lines = ["{"] + [f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}," for k, v in head.items()]

    def block(name, items, indent, last):
        out = [f'{" " * indent}"{name}": [']
        out += [f'{" " * (indent + 1)}{json.dumps(x, ensure_ascii=False)}{"," if i < len(items) - 1 else ""}'
                for i, x in enumerate(items)]
        return out + [f'{" " * indent}]' + ("" if last else ",")]

    for s in SETS:
        lines += block(s, [entry(x, s) for x in sets[s]], 1, False)
    lines.append(' "left_out": {')
    for i, s in enumerate(SETS):
        lines += block(s, manifest.left[s], 2, i == len(SETS) - 1)
    lines += [" }", "}"]
    Path(path).write_text("\n".join(lines) + "\n")


def load_splits(cfg, log=print, manifest=None, *, required=SETS, exact_manifest=False):
    """Everything training needs: available train / val / test samples (an input slice and its targets) and the
    split report. The split is made from all samples first, so the filters below (and more images being
    downloaded) don't move groups between sets. What the filters leave out goes into `manifest`."""
    samples = group_samples(find_pairs(cfg, log), cfg.organelles)
    if cfg.split_file and Path(cfg.split_file).name == "split.json":
        images = Path(cfg.split_file).with_name("split_images.json")
        partition = json.loads(Path(cfg.split_file).read_text())
        same_fold = not cfg.split_folds or (partition.get("folds"), partition.get("fold")) == (
            cfg.split_folds, cfg.split_fold)
        if images.exists() and (exact_manifest or same_fold):
            saved = json.loads(images.read_text())
            lookup = {(s.input_id or s.key): s for s in samples}
            needed = set(required)
            if "final" in needed:
                needed.add("test" if saved["test"] else "val")
            restored = {}
            for name in SETS:
                restored[name] = []
                if name not in needed:
                    continue
                for entry in saved[name]:
                    sample = lookup.get(entry["input"] or entry["key"])
                    targets = entry["targets"]
                    pairs = tuple(p for p in sample.pairs if p.available and p.organelle in targets
                                  and p.target_id == targets[p.organelle]) if sample else ()
                    if len(pairs) != len(targets):
                        raise SystemExit(f"{images}: cannot restore {name} image {entry['key']} and its saved targets")
                    restored[name].append(Sample(pairs))
            log(f"restored exact {', '.join(s for s in SETS if s in needed)} images from {images}")
            return restored["train"], restored["val"], restored["test"], json.loads(Path(cfg.split_file).read_text())
    if len(cfg.organelles) > 1:
        have = {o: sum(o in s.organelles for s in samples) for o in cfg.organelles}
        log(f"{len(samples)} input slices; with a target of " + ", ".join(f"{o}: {n}" for o, n in have.items()))
    split, rep = make_split(cfg, samples, log, replay_partition=exact_manifest)
    print_report(rep, log)
    if len(cfg.organelles) > 1:
        for s in SETS:
            missing = [o for o, n in rep["sets"][s]["targets"].items() if split[s] and not n]
            if missing:
                what = "the model can't learn" if s == "train" else f"no {s} score for"
                log(f"WARNING: {s} has no {', '.join(missing)} target: {what} "
                    f"{'it' if len(missing) == 1 else 'them'} (another split.seed may place one there)")
    sets = filter_sets(cfg, split, log, manifest)
    if not sets["train"] or not sets["val"]:
        raise SystemExit("no train or no validation images available locally: check --data-root (and that the "
                         "studies are downloaded), or the split")
    log(f"train: {len(sets['train'])} input slices (z_mode={cfg.z_mode}) | val: {len(sets['val'])} | "
        f"test: {len(sets['test'])} (all slices)")
    return sets["train"], sets["val"], sets["test"], rep


def print_metadata(pairs, log=print):
    """What the catalog tells about the pairs: best focus, defocus, pixel sizes, labels."""
    n = len(pairs)
    known = sum(p.input_best_z is not None for p in pairs)
    defocus = [abs(p.defocus_um) for p in pairs if p.defocus_um is not None]
    log(f"metadata of the {n} pairs:")
    log(f"  best focus of the input stack known: {known} ({known / n:.0%}); defocus from the target's plane "
        f"known: {len(defocus)} ({len(defocus) / n:.0%})"
        + (f", median {sorted(defocus)[len(defocus) // 2]:.2f} µm" if defocus else ""))
    sizes = sorted({round(p.pixel_size, 4) for p in pairs if p.pixel_size})
    if sizes:
        log(f"  pixel sizes: {len(sizes)} values, {sizes[0]}-{sizes[-1]} µm")
    stored = sum(p.input_range is not None and p.target_range is not None for p in pairs)
    log(f"  stored percentiles for input and target: {stored} ({stored / n:.0%})")
    labels = defaultdict(int)
    for p in pairs:
        labels[p.label or "unknown"] += 1
    log(f"  target labels: {dict(sorted(labels.items(), key=lambda kv: -kv[1]))}")


def show_values(cfg, name):
    """Every value of a name (a field, a family, or SQL) in the dataset, with its studies and input images."""
    from catalog import db as catalog_db
    from preprocessing import rules as rules_mod
    names = rules_mod.Names(cfg.families)
    db = cfg.resolve(cfg.db_path)
    catalog_db.connect(db).close()                         # views up to date
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rules_mod.install(con)
    marks = ", ".join("?" * len(cfg.organelles))
    try:
        rows = con.execute(f"""SELECT ({names.sql(name)}) AS v, count(DISTINCT study_no), count(DISTINCT input_file_id),
                                      group_concat(DISTINCT study_no)
                               FROM train_pairs WHERE source_id = ? AND lower(organelle) IN ({marks})
                               GROUP BY v ORDER BY 3 DESC""",
                           (cfg.dataset, *[o.lower() for o in cfg.organelles])).fetchall()
    except sqlite3.Error as e:
        raise SystemExit(f"--values {name}: {e}; names: {', '.join(names.known)}") from None
    finally:
        con.close()
    print(f"{name} in {cfg.dataset} ({', '.join(cfg.organelles)}): {len(rows)} values")
    print(f"  {'value':<40} {'studies':>7} {'inputs':>7}  study numbers")
    for value, studies, inputs, which in rows:
        nums = ",".join(sorted((which or "").split(","), key=lambda x: int(x) if x.isdigit() else 0))
        print(f"  {'unknown' if value is None else str(value):<40} {studies:>7} {inputs:>7}  {nums}")


def main():
    parser = config_mod.build_parser("Split the dataset (train / val / test) as the config says, without training.")
    parser.add_argument("--save", help="write the split report (split.json) here")
    parser.add_argument("--images", metavar="FILE", help="write every image of train / val / test, and what was left "
                                                         "out and why, to this JSON file (split_images.json)")
    parser.add_argument("--values", metavar="NAME", help="list the values of a field or family (cell_type, vendor, "
                                                         "label_kind, label, microscope, ...) instead, to write matches")
    args = parser.parse_args()
    cfg = config_mod.from_args(args)
    choose_dataset(cfg)
    if args.values:
        return show_values(cfg, args.values)
    pairs = find_pairs(cfg)
    split, rep = make_split(cfg, group_samples(pairs, cfg.organelles))
    print_report(rep)
    manifest = Manifest()
    sets = filter_sets(cfg, split, lambda *_: None, manifest, local_only=False)
    for name in SETS:
        if split[name]:
            print(f"{name}: {len(sets[name])} input slices{f' with z_mode={cfg.z_mode}' if name == 'train' else ''}, "
                  f"{sum(s.available for s in sets[name])} available locally")
    if args.images:
        write_manifest(args.images, cfg, rep, sets, manifest)
        print("saved", args.images, "(every image of each set, and what was left out and why)")
    if cfg.index == "db":
        print_metadata(pairs)
    if args.save:
        Path(args.save).write_text(json.dumps(rep, indent=1))
        print("saved", args.save)


if __name__ == "__main__":
    main()
