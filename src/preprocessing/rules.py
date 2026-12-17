"""Conditions on the catalog's metadata: preprocessing rules, names to split by, and simple matching.

Names: study, fov, modality, organelle, label, cell_line, microscope, magnification, immersion, pixel_size_band,
and families, which turn messy text into a few clean groups:
    cell_type   from cell_line:  HeLa, U2OS, MDCK, T24, Hep3B, C4-2B, muscle fibre, colon, fibroblast, myoblast
    vendor      from microscope: Nikon, Zeiss, Leica, Olympus, DeltaVision, home-made
    label_kind  from label:      fluorescent protein, antibody, dye
A config can add or replace families (preprocessing: families:), each a field and patterns:
    families:
      cell_group: {from: cell_line, epithelial: "hela|mdck|t24", liver: hep3b}
A value no pattern matches stays as it is; unknown stays unknown. See them with
    python -m preprocessing.split --config ... --values cell_type

Matching, {name: pattern}: a pattern is a case-insensitive regular expression found anywhere in the value, so a
plain word works ({vendor: zeiss} matches 'Inverted Zeiss Axio Observer'); a list matches any of its values;
numbers match exactly ({study: [25, 26]}); several names must all match. Used by `match:` in rules and by the
split's pins (pin: {test: {vendor: zeiss}}).

Preprocessing rules (config section `preprocessing:`, key `rules:`) say what to do with the pairs a condition
matches, given as `match:` or as an SQL `where:` (or both, which must both hold):

      - name: hoechst only
        match: {label: hoechst}
        exclude: true

    rules:
      - name: dark frames out                        # shown in the log
        where: input_std = 0 OR input_p99_8 - input_p1 < 25
        drop_from: [train, val, test]                # after the split, so the split doesn't move
      - name: fluorescent-protein nuclei are dimmer
        where: label IN ('h2b-gfp', 'mcherry-h2b')
        fg_thresh: 0.08                              # other preprocessing settings for these pairs
      - where: abs(defocus_um) > 3
        weight: 0.5                                  # sampled half as often in training

`where` is an SQL expression over the columns of the train_pairs view (src/catalog/views.sql), one row per
(input slice, target) pair:
    study_no, set_no, modality, z, organelle, target_z            what the pair is
    label, cell_line, microscope_model, objective_mag, objective_na, immersion
    pixel_size (µm), z_step (µm), width, height
    input_best_z, target_best_z, n_z, defocus_um                  focus (organisers' table)
    input_sharpness                                               normalised variance of the input slice
    input_std, input_p1, input_p2, input_p50, input_p99, input_p99_8 (and target_...)   intensity statistics
    has_nucleus, has_mito, has_tubulin, has_actin                 which targets the field of view has
plus REGEXP (label REGEXP 'gfp|cherry') and the names above. An unknown (NULL) value doesn't match. Rules apply
in order: a later rule's setting wins, weights multiply. The conditions run on a read-only connection, one
expression each.

Actions:
    exclude: true              not part of the dataset at all (before the split: changes what the split sees)
    drop_from: [train, ...]    removed from these sets after the split
    weight: w                  training sampling weight multiplied by w
    norm_lo, norm_hi, fg_thresh, min_fg, pixel_size_um, augment: that preprocessing setting for these pairs
"""
from __future__ import annotations

import functools
import re
import sqlite3
from dataclasses import dataclass, field

SETS = ("train", "val", "test")
OVERRIDES = {"norm_lo": float, "norm_hi": float, "fg_thresh": float, "min_fg": float, "pixel_size_um": float,
             "augment": bool}
ACTIONS = {"exclude": bool, "drop_from": list, "weight": float}
KEYS = {"name", "where", "match", *ACTIONS, *OVERRIDES}

# names accepted wherever a field is (group_by, stratify_by, match, families' from), besides SQL over train_pairs
NAMES = {
    "study": "study_no",
    "fov": "study_no || '/' || set_no",
    "modality": "modality",
    "organelle": "organelle",
    "source": "source_id",
    "label": "label",
    "cell_line": "cell_line",
    "microscope": "microscope_model",
    "magnification": "objective_mag",
    "immersion": "immersion",
    "pixel_size_band": "CASE WHEN pixel_size IS NULL THEN NULL WHEN pixel_size < 0.07 THEN '<0.07um' "
                       "WHEN pixel_size < 0.12 THEN '0.07-0.12um' ELSE '>=0.12um' END",
}
EXPRESSIONS = NAMES                                       # earlier name
# messy text -> a few groups: {family: pattern, ...}, the first pattern found wins (see the module docstring)
FAMILIES = {
    "cell_type": {"from": "cell_line", "HeLa": "hela", "U2OS": "u2os", "MDCK": "mdck", "T24": r"\bt24\b",
                  "Hep3B": "hep3b", "C4-2B": "c4-2b|lncap", "muscle fibre": "muscle", "colon": "colon",
                  "fibroblast": "fibroblast", "myoblast": "myoblast"},
    "vendor": {"from": "microscope", "Nikon": "nikon", "Zeiss": "zeiss", "Leica": "leica", "Olympus": "olympus",
               "DeltaVision": "deltavision|omx-v", "home-made": "home.?made"},
    "label_kind": {"from": "label", "fluorescent protein": "gfp|cherry|h2b", "antibody": "alexa|alexfluor|abcam",
                   "dye": "."},
}
ATTRIBUTES = {"study": ("study",), "fov": ("study", "set_no"), "modality": ("modality",)}   # without a catalog


@functools.lru_cache(maxsize=1024)
def _compiled(pattern):
    return re.compile(pattern, re.IGNORECASE)


def regexp(pattern, value):
    """SQLite's `value REGEXP pattern`: the pattern found anywhere in the value, ignoring case."""
    return value is not None and _compiled(pattern).search(str(value)) is not None


def install(con):
    """Give a connection the REGEXP operator."""
    con.create_function("regexp", 2, regexp, deterministic=True)


def _literal(text):
    return "'" + str(text).replace("'", "''") + "'"


def check_families(families):
    """SystemExit on a malformed `families:` setting."""
    if not isinstance(families, dict):
        raise SystemExit("families: a mapping of names to {from: <field>, <group>: <pattern>, ...}")
    for name, spec in families.items():
        if name in NAMES:
            raise SystemExit(f"families: {name} is already a field; give the family another name")
        if not isinstance(spec, dict) or not isinstance(spec.get("from"), str) or len(spec) < 2:
            raise SystemExit(f"families: {name} needs from: <field> and at least one <group>: <pattern>")
        for group, pattern in spec.items():
            if group != "from":
                try:
                    _compiled(str(pattern))
                except re.error as e:
                    raise SystemExit(f"families: {name}.{group}: pattern {pattern!r} is not a regular expression: "
                                     f"{e}") from None


class Names:
    """SQL for names (fields, built-in and the config's families), and for {name: pattern} matches."""

    def __init__(self, families=None):
        self.families = {**FAMILIES, **(families or {})}

    @property
    def known(self):
        return sorted({*NAMES, *self.families})

    def sql(self, name_or_sql):
        key = str(name_or_sql).strip()
        if key in self.families:
            spec = self.families[key]
            base = NAMES.get(spec["from"], spec["from"])
            whens = " ".join(f"WHEN ({base}) REGEXP {_literal(pattern)} THEN {_literal(group)}"
                             for group, pattern in spec.items() if group != "from")
            return f"CASE WHEN ({base}) IS NULL THEN NULL {whens} ELSE ({base}) END"
        return NAMES.get(key, key)

    def match(self, spec):
        """SQL condition for {name: pattern | number | [any of these]}; every name must match."""
        if not isinstance(spec, dict) or not spec:
            raise SystemExit(f"match: a mapping of names to patterns, e.g. {{label: hoechst}}; got {spec!r}")
        parts = []
        for key, value in spec.items():
            expr = self.sql(key)
            anyof = []
            for v in value if isinstance(value, list) else [value]:
                if isinstance(v, bool):
                    anyof.append(f"({expr}) = {int(v)}")
                elif isinstance(v, (int, float)):
                    anyof.append(f"({expr}) = {v}")
                else:
                    try:
                        _compiled(str(v))
                    except re.error as e:
                        raise SystemExit(f"match {key}: {v!r} is not a regular expression: {e}") from None
                    anyof.append(f"({expr}) REGEXP {_literal(v)}")
            if not anyof:
                raise SystemExit(f"match {key}: no value to match")
            parts.append("(" + " OR ".join(anyof) + ")")
        return " AND ".join(parts)


@dataclass(frozen=True)
class Rule:
    name: str
    where: str
    exclude: bool = False
    drop_from: tuple = ()
    weight: float = 1.0
    overrides: tuple = ()                 # ((setting, value), ...)


@dataclass
class Effect:
    """What the rules make of one pair."""
    exclude: bool = False
    drop_from: set = field(default_factory=set)
    weight: float = 1.0
    overrides: dict = field(default_factory=dict)
    matched: list = field(default_factory=list)
    dropped_by: list = field(default_factory=list)    # (set, rule name) of each drop_from that applies


def parse(raw, names=None):
    """[Rule] from the config's list of dicts; SystemExit on anything malformed."""
    if not raw:
        return []
    if not isinstance(raw, list):
        raise SystemExit("rules must be a list of {match: ... or where: ..., <action>: ...}")
    names = names or Names()
    rules = []
    for i, r in enumerate(raw, 1):
        label = f"rule {i}" + (f" ({r.get('name')})" if isinstance(r, dict) and r.get("name") else "")
        if not isinstance(r, dict) or not (str(r.get("where") or "").strip() or r.get("match")):
            raise SystemExit(f"{label}: needs a condition: match: {{name: pattern}} or where: <SQL>")
        unknown = set(r) - KEYS
        if unknown:
            raise SystemExit(f"{label}: unknown keys {sorted(unknown)}; actions are {sorted(ACTIONS)}, settings "
                             f"{sorted(OVERRIDES)}")
        drop = r.get("drop_from") or []
        drop = [drop] if isinstance(drop, str) else list(drop)
        if set(drop) - set(SETS):
            raise SystemExit(f"{label}: drop_from takes {list(SETS)}")
        overrides = []
        for key, kind in OVERRIDES.items():
            if key in r:
                if kind is bool and not isinstance(r[key], bool):
                    raise SystemExit(f"{label}: {key} must be true or false")
                try:
                    overrides.append((key, kind(r[key])))
                except (TypeError, ValueError):
                    raise SystemExit(f"{label}: {key} must be a number") from None
        try:
            weight = float(r.get("weight", 1.0))
        except (TypeError, ValueError):
            raise SystemExit(f"{label}: weight must be a number") from None
        if weight < 0:
            raise SystemExit(f"{label}: weight must be >= 0")
        conditions = [str(r.get("where") or "").strip()] + ([names.match(r["match"])] if r.get("match") else [])
        where = " AND ".join(f"({c})" for c in conditions if c)
        rule = Rule(name=str(r.get("name") or f"rule {i}"), where=where,
                    exclude=bool(r.get("exclude", False)), drop_from=tuple(drop), weight=weight,
                    overrides=tuple(overrides))
        if not (rule.exclude or rule.drop_from or "weight" in r or rule.overrides):
            raise SystemExit(f"{label}: does nothing; give an action ({sorted(ACTIONS)}) or a setting")
        rules.append(rule)
    return rules


def expression(name_or_sql, names=None):
    """SQL for a name (study, fov, cell_type, ...) or an SQL expression as given."""
    return (names or Names()).sql(name_or_sql)


def pin_conditions(pin, names):
    """{set: SQL} for the pins given as matches ({test: {vendor: zeiss}}); pins given as lists are groups."""
    return {s: names.match(spec) for s, spec in (pin or {}).items() if isinstance(spec, dict)}


def columns(rules, group_by, stratify_by, names=None, pins=None):
    """The extra SELECT columns: rule_<i> (0/1), split_group, stratum_<j>, family_<k> (each family's value),
    pin_<set> (0/1)."""
    names = names or Names()
    cols = [f"CASE WHEN ({r.where}) THEN 1 ELSE 0 END AS rule_{i}" for i, r in enumerate(rules)]
    cols.append(f"({names.sql(group_by)}) AS split_group")
    cols += [f"({names.sql(s)}) AS stratum_{j}" for j, s in enumerate(stratify_by)]
    cols += [f"({names.sql(f)}) AS family_{k}" for k, f in enumerate(names.families)]
    cols += [f"CASE WHEN ({sql}) THEN 1 ELSE 0 END AS pin_{s}" for s, sql in (pins or {}).items()]
    return cols


def check(con, rules, group_by, stratify_by, names=None, pins=None):
    """Compile every expression alone against train_pairs, so an error names the rule / key it comes from."""
    names = names or Names()
    parts = [(f"rule '{r.name}'", f"CASE WHEN ({r.where}) THEN 1 ELSE 0 END") for r in rules]
    parts += [(f"split group_by '{group_by}'", names.sql(group_by))]
    parts += [(f"split stratify_by '{s}'", names.sql(s)) for s in stratify_by]
    parts += [(f"family '{f}'", names.sql(f)) for f in names.families]
    parts += [(f"split pin {s}", sql) for s, sql in (pins or {}).items()]
    for what, sql in parts:
        try:
            con.execute(f"SELECT {sql} FROM train_pairs LIMIT 0")
        except sqlite3.Error as e:
            raise SystemExit(f"{what}: {e} (in: {sql})") from None


def effect(rules, row):
    """Apply the rules, in order, to one row of the query built with columns()."""
    out = Effect()
    for i, r in enumerate(rules):
        if not row[f"rule_{i}"]:
            continue
        out.matched.append(i)
        out.exclude = out.exclude or r.exclude
        out.drop_from.update(r.drop_from)
        out.dropped_by += [(s, r.name) for s in r.drop_from]
        out.weight *= r.weight
        out.overrides.update(r.overrides)
    return out
