"""Find the (transmitted-light input, fluorescence target) pairs of the dataset, with their metadata.

A pair is one input z-slice (image_X_BF_z3.ome.tiff) with the target of the same field of view. The dataset can be
indexed two ways:

  index=db      the catalog (data/lmc.db), view train_pairs (src/catalog/views.sql). Knows every file of the
                dataset, downloaded or not, and what training uses of the metadata: best focus, defocus, pixel
                size, optics, label, cell line, stored percentiles. A run is on one dataset (cfg.dataset):
                S-BIAD1047 = Light My Cells 1, single best-focus targets; LMC_2026 = Light My Cells 2, target
                z-stacks, of which the slice at the organelle's best focus is the target.
  index=folder  scan the data_root folders for files named as in the archive
                (Study_N/image_X_<BF|PC|DIC>_z<k>.ome.tiff, single best-focus targets: LMC1); no metadata.

A data_root folder named after a dataset (.../S-BIAD1047, .../LMC_2026) is only searched for that dataset's files:
LMC2 has LMC1's studies under the same file names, and a run must not read the other dataset's copies.

A Sample is one input slice with the targets it has (one Pair per organelle of cfg.organelles that its field of
view has): what one multi-output model learns from. Most fields of view have only some of the four targets.

Splitting the samples into train / val / test is in split.py.
"""
from __future__ import annotations

import json
import random
import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from catalog import db as catalog_db
from catalog import focus
from catalog.naming import STUDY, parse
from preprocessing import metadata as metadata_mod
from preprocessing import rules as rules_mod

TIFF_SUFFIXES = (".tif", ".tiff")
STORED = {1.0: "p1", 2.0: "p2", 50.0: "p50", 99.0: "p99", 99.8: "p99_8"}   # percentiles the catalog has


@dataclass(frozen=True)
class Pair:
    """One input slice and one target (organelle)."""
    study: int
    set_no: int                       # the X of image_X: one field of view
    modality: str                     # BF | PC | DIC
    z: int
    input: str                        # local path ('' if the file isn't available locally)
    target: str
    sharpness: float | None = None    # normalised variance of the input slice (a focus proxy), None if unknown
    source: str = ""
    input_id: str = ""                # '<source>/<rel_path>': the same on every machine (cache keys)
    target_id: str = ""
    target_z: int | None = None       # slice of an LMC2 target z-stack; None = a single best-focus image
    input_best_z: int | None = None   # best focus of the transmitted-light stack (organisers' table)
    defocus_um: float | None = None   # distance (µm) of the input slice from the target's focal plane
    pixel_size: float | None = None   # µm per pixel
    objective_mag: float | None = None
    objective_na: float | None = None
    immersion: str | None = None
    microscope: str | None = None
    label: str | None = None          # target fluorophore, cleaned: hoechst, dapi, sir dna-647, h2b-gfp, ...
    cell_line: str | None = None
    input_range: tuple | None = None  # stored (p_lo, p_hi) for norm_lo / norm_hi; None = compute from the image
    target_range: tuple | None = None
    weight: float = 1.0               # training sampling weight from the preprocessing rules
    drop_from: tuple = ()             # sets the rules remove it from after the split
    dropped_by: tuple = ()            # ((set, rule name), ...): which rule removes it from which set
    overrides: tuple = ()             # ((setting, value), ...) the rules set for this pair
    group: object = None              # the split unit it belongs to (split.group_by)
    stratum: tuple = ()               # its values of split.stratify_by
    organelle: str = ""               # the target's organelle
    extra: tuple = ()                 # ((family, value), ...): cell_type, vendor, label_kind, the config's families
    pinned: tuple = ()                # sets whose pin condition it matches (split.pin: {test: {vendor: zeiss}})
    z_step: float | None = None       # µm between the input stack's slices (catalog), None if unknown
    meta: tuple = ()                  # ((feature, raw value), ...): the input's metadata of model.meta_features
                                      # that the fields above don't carry (file_meta: detector, exposure, ...)

    @property
    def key(self):
        return f"Study_{self.study}/image_{self.set_no}_{self.modality}_z{self.z}"

    @property
    def available(self):
        return bool(self.input) and bool(self.target)


# ============================================================================ indexing
def _local_path(rel_path, location, roots):
    """Where a file is on this machine, or '' if it isn't here. Each root is tried as the source's folder
    (root/rel_path) and as a folder of study folders (root/Study_N/...); then the catalog's location."""
    parts = PurePosixPath(rel_path).parts
    study_at = next((i for i, p in enumerate(parts[:-1]) if STUDY.match(p)), None)   # not 'Study_78.zip'
    candidates = []
    for root in roots:
        root = Path(root)
        candidates.append(root / rel_path)
        if study_at is not None:
            candidates.append(root.joinpath(*parts[study_at:]))
    if location and ":" not in location[2:]:              # skip rclone remotes ("google_drive:...")
        candidates.append(Path(location))
    return next((str(p) for p in candidates if p.is_file()), "")


def roots_for(dataset, roots):
    """The data_root folders that may hold a dataset's files: one named after a dataset only serves that one."""
    return [r for r in roots if Path(r).name not in catalog_db.DATASETS or Path(r).name == dataset]


def dataset_summary(cfg):
    """{dataset: (input images, studies)} listed in the catalog, for every dataset a run can be on."""
    counts = {name: (0, 0) for name in catalog_db.DATASETS}
    db = cfg.resolve(cfg.db_path)
    if db.exists():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            for source, n, studies in con.execute("""SELECT source_id, count(*), count(DISTINCT study_pk) FROM files
                                                     WHERE role = 'input' GROUP BY source_id"""):
                if source in counts:
                    counts[source] = (n, studies)
        finally:
            con.close()
    return counts


def _range(row, prefix, lo_col, hi_col):
    if not (lo_col and hi_col) or row[f"{prefix}_{lo_col}"] is None or row[f"{prefix}_{hi_col}"] is None:
        return None
    return float(row[f"{prefix}_{lo_col}"]), float(row[f"{prefix}_{hi_col}"])


def _none_if_blank(value):
    return value if value not in ("", None) else None


def pairs_from_db(cfg, log=print):
    if not cfg.dataset:
        raise SystemExit(f"no dataset chosen: --dataset {' or '.join(catalog_db.DATASETS)}")
    db = cfg.resolve(cfg.db_path)
    if not db.exists():
        raise SystemExit(f"database {db} not found (index=db). Build it with the scraper, or use --index folder")
    try:
        con = catalog_db.connect(db)                      # brings tables and views up to date
    except sqlite3.OperationalError as e:
        raise SystemExit(f"can't open {db} for writing ({e}): training updates its views and focus table") from e
    try:
        focus.sync(con, log)
    finally:
        con.close()
    names = rules_mod.Names(cfg.families)
    rules = rules_mod.parse(cfg.rules, names)
    pins = rules_mod.pin_conditions(cfg.split_pin, names)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)  # the config's SQL can only read
    con.row_factory = sqlite3.Row
    rules_mod.install(con)
    try:
        rules_mod.check(con, rules, cfg.split_group_by, cfg.split_stratify_by, names, pins)
        extra = ", ".join(rules_mod.columns(rules, cfg.split_group_by, cfg.split_stratify_by, names, pins))
        marks = ", ".join("?" * len(cfg.organelles))
        rows = con.execute(f"SELECT *, {extra} FROM train_pairs WHERE lower(organelle) IN ({marks}) AND source_id = ?",
                           (*[o.lower() for o in cfg.organelles], cfg.dataset)).fetchall()
        meta_cols = metadata_mod.catalog_columns(cfg.meta_features)
        file_meta = {}                                    # input file id -> its file_meta values (model.meta_features)
        if meta_cols:
            cols = ", ".join(f"m.{col}" for _, col in meta_cols)
            file_meta = {r[0]: r[1:] for r in con.execute(
                f"SELECT m.file_id, {cols} FROM file_meta m JOIN files f ON f.file_id = m.file_id "
                "WHERE f.role = 'input' AND f.source_id = ?", (cfg.dataset,))}
    finally:
        con.close()
    if not rows:
        raise SystemExit(f"no {'/'.join(cfg.organelles)} pairs in dataset {cfg.dataset} ({db})")

    roots = roots_for(cfg.dataset, [str(cfg.resolve(r)) for r in cfg.data_root])
    located = {}                                          # many slices share a target: look it up once
    matched, excluded = Counter(), 0

    def where(source, rel, location):
        if (source, rel) not in located:
            located[(source, rel)] = _local_path(rel, location, roots)
        return located[(source, rel)]

    pairs = []
    for r in rows:
        source = r["source_id"]
        fx = rules_mod.effect(rules, r)
        matched.update(fx.matched)
        if fx.exclude:
            excluded += 1
            continue
        lo_col = STORED.get(float(fx.overrides.get("norm_lo", cfg.norm_lo)))
        hi_col = STORED.get(float(fx.overrides.get("norm_hi", cfg.norm_hi)))
        pairs.append(Pair(
            study=r["study_no"], set_no=r["set_no"], modality=r["modality"], z=r["z"],
            input=where(source, r["input_rel"], r["input_location"]),
            target=where(source, r["target_rel"], r["target_location"]),
            sharpness=r["input_sharpness"], source=source,
            input_id=f"{source}/{r['input_rel']}", target_id=f"{source}/{r['target_rel']}",
            target_z=r["target_z"], input_best_z=r["input_best_z"], defocus_um=r["defocus_um"],
            pixel_size=r["pixel_size"], objective_mag=r["objective_mag"], objective_na=r["objective_na"],
            immersion=_none_if_blank(r["immersion"]), microscope=_none_if_blank(r["microscope_model"]),
            label=_none_if_blank(r["label"]), cell_line=_none_if_blank(r["cell_line"]),
            input_range=_range(r, "input", lo_col, hi_col), target_range=_range(r, "target", lo_col, hi_col),
            weight=fx.weight, drop_from=tuple(sorted(fx.drop_from)), dropped_by=tuple(fx.dropped_by),
            overrides=tuple(sorted(fx.overrides.items())),
            group=r["split_group"], stratum=tuple(r[f"stratum_{j}"] for j in range(len(cfg.split_stratify_by))),
            organelle=r["organelle"], extra=tuple((f, r[f"family_{k}"]) for k, f in enumerate(names.families)),
            pinned=tuple(s for s in pins if r[f"pin_{s}"]), z_step=r["z_step"],
            meta=tuple(zip((n for n, _ in meta_cols), file_meta.get(r["input_file_id"], (None,) * len(meta_cols))))))
    for i, rule in enumerate(rules):
        what = ("excluded" if rule.exclude else
                ", ".join(filter(None, [f"dropped from {'/'.join(rule.drop_from)}" if rule.drop_from else "",
                                        f"weight x{rule.weight:g}" if rule.weight != 1 else "",
                                        ", ".join(f"{k}={v}" for k, v in rule.overrides)])))
        log(f"rule '{rule.name}': {matched[i]} of {len(rows)} pairs match ({what})")
    if excluded:
        log(f"rules: {excluded} pairs excluded before the split, {len(pairs)} left")
    if not pairs:
        raise SystemExit("the rules excluded every pair")
    return pairs


def _attributes(key):
    """A split key without a catalog (index=folder): only study, fov, modality."""
    if key not in rules_mod.ATTRIBUTES:
        raise SystemExit(f"split key {key!r} needs --index db; without the catalog: {list(rules_mod.ATTRIBUTES)}")
    return rules_mod.ATTRIBUTES[key]


def pairs_from_folder(cfg, log=print):
    if not cfg.data_root:
        raise SystemExit("index=folder needs --data-root")
    if cfg.dataset == "LMC_2026":
        raise SystemExit("LMC_2026 needs --index db: its targets are z-stacks, and their best focus is in the catalog")
    roots = [cfg.resolve(r) for r in roots_for(cfg.dataset, cfg.data_root)] if cfg.dataset else \
        [cfg.resolve(r) for r in cfg.data_root]
    wanted = {o.lower(): o for o in cfg.organelles}
    owner, targets, inputs = {}, {}, []                  # a field of view comes from the first root with its targets
    for root in roots:
        found = []
        for p in root.rglob("*"):
            if not (p.is_file() and p.name.lower().endswith(TIFF_SUFFIXES)):
                continue
            rel = p.relative_to(root).as_posix()
            info = parse(rel)
            if info["study"] is None or info["image"] is None:
                continue
            fov = (info["study"], info["image"])
            if info["role"] == "input":
                found.append((info, p, rel))
            elif info["role"] == "target" and info["z"] is None and info["organelle"].lower() in wanted:
                if owner.setdefault(fov, root) == root:
                    targets[(fov, wanted[info["organelle"].lower()])] = (str(p), rel)
        inputs += [(i, p, rel) for i, p, rel in found if owner.get((i["study"], i["image"])) == root]
    group_by = _attributes(cfg.split_group_by)
    strata = [_attributes(s) for s in cfg.split_stratify_by]
    names = {"study": "study", "set_no": "image", "modality": "modality"}

    def value(info, attrs):
        v = tuple(info[names[a]] for a in attrs)
        return v[0] if len(v) == 1 else "/".join(map(str, v))

    pairs = [Pair(study=i["study"], set_no=i["image"], modality=i["modality"], z=i["z"], input=str(p),
                  target=targets[((i["study"], i["image"]), o)][0], input_id=rel,
                  target_id=targets[((i["study"], i["image"]), o)][1],
                  group=value(i, group_by), stratum=tuple(value(i, s) for s in strata), organelle=o)
             for i, p, rel in inputs for o in cfg.organelles if ((i["study"], i["image"]), o) in targets]
    if not pairs:
        raise SystemExit(f"no {'/'.join(cfg.organelles)} pairs found under {cfg.data_root}")
    return pairs


def find_pairs(cfg, log=print):
    """Every pair of the dataset (filtered by studies / modalities), available locally or not."""
    pairs = pairs_from_db(cfg, log) if cfg.index == "db" else pairs_from_folder(cfg, log)
    if cfg.studies:
        pairs = [p for p in pairs if p.study in set(cfg.studies)]
    if cfg.modalities:
        pairs = [p for p in pairs if p.modality.upper() in set(cfg.modalities)]
    if not pairs:
        raise SystemExit("no pairs left after the studies / modalities filters")
    order = {o: i for i, o in enumerate(cfg.organelles)}
    return sorted(pairs, key=lambda p: (p.study, p.set_no, p.modality, p.z, order.get(p.organelle, 0)))


# ============================================================================ samples: an input and its targets
INPUT_FIELDS = frozenset({"study", "set_no", "modality", "z", "input", "sharpness", "source", "input_id",
                          "input_best_z", "pixel_size", "objective_mag", "objective_na", "immersion", "microscope",
                          "cell_line", "input_range", "group", "stratum", "key", "overrides", "z_step", "meta"})


@dataclass(frozen=True)
class Sample:
    """One input slice and the targets it has: one Pair per organelle present, in the order of cfg.organelles.
    Its input's attributes (study, z, input, pixel_size, group, ...) are those of its pairs; settings the rules
    give the input itself (pixel_size_um, augment, its normalisation) are those of its first pair."""
    pairs: tuple

    def __getattr__(self, name):
        if name in INPUT_FIELDS:
            return getattr(self.pairs[0], name)
        raise AttributeError(name)

    @property
    def organelles(self):
        return tuple(p.organelle for p in self.pairs)

    @property
    def label(self):
        return "+".join(sorted({p.label or "unknown" for p in self.pairs}))

    @property
    def weight(self):
        """Training sampling weight: the mean of its targets' rule weights."""
        return sum(p.weight for p in self.pairs) / len(self.pairs)

    @property
    def available(self):
        return bool(self.pairs[0].input) and any(p.target for p in self.pairs)


def value_of(item, name):
    """A field of a pair or sample (study, modality, label, ...) or one of its families (cell_type, vendor, ...);
    for a sample, the values of its targets joined by '+' where they differ."""
    if hasattr(item, "pairs"):
        if name in INPUT_FIELDS or name in ("label", "weight", "organelles"):
            return getattr(item, name)
        values = sorted({str(value_of(p, name)) for p in item.pairs})
        return values[0] if len(values) == 1 else "+".join(values)
    families = dict(getattr(item, "extra", ()))
    return families[name] if name in families else getattr(item, name, None)


def group_samples(pairs, organelles):
    """The pairs grouped by input slice, in the order of `organelles`; samples sorted like the pairs."""
    order = {o: i for i, o in enumerate(organelles)}
    by_input = {}
    for p in pairs:
        by_input.setdefault((p.source, p.input_id or p.input), []).append(p)
    samples = [Sample(tuple(sorted(ps, key=lambda p: order.get(p.organelle, len(order))))) for ps in by_input.values()]
    return sorted(samples, key=lambda s: (s.study, s.set_no, s.modality, s.z))


def _filter_targets(samples, keep):
    """Samples with only the targets keep(pair) accepts; samples left without any are dropped."""
    out = []
    for s in samples:
        pairs = tuple(p for p in s.pairs if keep(p))
        if pairs:
            out.append(s if len(pairs) == len(s.pairs) else Sample(pairs))
    return out


# ============================================================================ selecting samples
def select_z(pairs, mode):
    """all: every slice | middle: the middle slice of each stack | best: the stack's best focus from the
    organisers' table, else the sharpest slice (highest normalised variance), else the middle one."""
    if mode == "all":
        return list(pairs)
    stacks = defaultdict(list)
    for p in pairs:
        stacks[(p.study, p.set_no, p.modality)].append(p)
    chosen = []
    for stack in stacks.values():
        stack.sort(key=lambda p: p.z)
        if mode == "best":
            official = next((p for p in stack if p.input_best_z is not None and p.z == p.input_best_z), None)
            if official is not None:
                chosen.append(official)
                continue
            if all(p.sharpness is not None for p in stack):
                chosen.append(max(stack, key=lambda p: p.sharpness))
                continue
        chosen.append(stack[len(stack) // 2])
    return sorted(chosen, key=lambda p: (p.study, p.set_no, p.modality, p.z))


def near_focus(samples, max_um, log=print, name="train"):
    """Only the targets whose focal plane is within max_um of the input slice (targets of unknown focus are kept;
    a sample keeps the others when one is too far)."""
    n = sum(len(s.pairs) for s in samples)
    kept = _filter_targets(samples, lambda p: p.defocus_um is None or abs(p.defocus_um) <= max_um)
    unknown = sum(p.defocus_um is None for s in samples for p in s.pairs)
    log(f"{name}: {sum(len(s.pairs) for s in kept)}/{n} targets within {max_um:g} µm of their focus, "
        f"{len(kept)}/{len(samples)} input slices left" + (f" ({unknown} targets of unknown focus kept)" if unknown else ""))
    return kept


def drop_by_rules(samples, name, log=print):
    """Without the targets the preprocessing rules remove from this set (drop_from)."""
    kept = _filter_targets(samples, lambda p: name not in p.drop_from)
    dropped = Counter(p.study for s in samples for p in s.pairs if name in p.drop_from)
    if dropped:
        log(f"{name}: rules dropped {sum(dropped.values())} pairs, per study: {dict(sorted(dropped.items()))}")
    return kept


def available(samples, log=print, name=""):
    """Only the samples whose input and at least one target are on this machine (targets that aren't are left
    out), with a per-study note of what is missing."""
    ok = _filter_targets([s for s in samples if s.pairs[0].input], lambda p: bool(p.target))
    if len(ok) < len(samples):
        missing = Counter(s.study for s in samples if not s.available)
        log(f"{name}: {len(ok)}/{len(samples)} input slices available locally; missing per study: "
            f"{dict(sorted(missing.items()))}")
    return ok


def spread_subset(pairs, n, seed):
    """n pairs spread over all studies (round robin), the same ones every time for a given seed."""
    if n <= 0 or n >= len(pairs):
        return list(pairs)
    by_study = defaultdict(list)
    for p in pairs:
        by_study[p.study].append(p)
    rng = random.Random(seed)
    queues = []
    for s in sorted(by_study):
        group = by_study[s][:]
        rng.shuffle(group)
        queues.append(group)
    out = []
    while len(out) < n:
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop())
    return out


def save_pairs(pairs, path):
    Path(path).write_text(json.dumps([asdict(p) for p in pairs]))
