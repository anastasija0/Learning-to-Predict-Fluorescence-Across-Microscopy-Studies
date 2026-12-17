"""The settings a hyperparameter search (training.hpo) varies: those marked `opt` in the config.

In any config file (a section file, an organelle file, a single YAML), a setting's value can be an `opt` marker
instead of a value:

    lr: opt                          the built-in range of the setting (DEFAULTS below)
    lr: opt(1.0e-5, 1.0e-3, log)     a range of your own: floats (log scale) ...
    epochs: opt(10, 60, step=10)     ... or integers (both bounds written without a point), with a step
    ngf: opt[32, 48, 64]             a choice among values (numbers, true / false, words)
    meta_features: opt[pixel_size, objective_na, modality]   a list setting: each item in or out

A bool or a setting with a fixed set of values (norm, optimizer, ...) needs no range: `opt` tries them all. A later
file wins as usual: an organelle file can fix a setting the experiment's files mark `opt`, and a flag
(--lr 0.0002) fixes it too. training.train and training.cv refuse a config with `opt` left in it.

Not searchable: what defines the data and the objective (run, data, split and evaluation sections, seed,
best_metric, the validation sets), paths and bookkeeping. See FORBIDDEN.
"""
from __future__ import annotations

import math
import re
import typing
from dataclasses import dataclass, field

MARK = re.compile(r"^\s*opt\s*(?:\((?P<range>.*)\)|\[(?P<choices>.*)\])?\s*$", re.S)


@dataclass(frozen=True)
class Dist:
    """How one setting is searched: float / int range, a choice, or a subset of a list."""
    kind: str                         # float | int | categorical | subset
    low: float | None = None
    high: float | None = None
    log: bool = False
    step: float | None = None
    choices: tuple = field(default_factory=tuple)

    def text(self):
        if self.kind in ("float", "int"):
            extra = (", log" if self.log else "") + (f", step={self.step:g}" if self.step else "")
            return f"{self.kind} {self.low:g} .. {self.high:g}{extra}"
        if self.kind == "subset":
            return "each of [" + ", ".join(map(str, self.choices)) + "] in or out"
        return "one of [" + ", ".join(map(str, self.choices)) + "]"

    def as_dict(self):
        out = {"kind": self.kind}
        if self.kind in ("float", "int"):
            out.update(low=self.low, high=self.high, log=self.log, **({"step": self.step} if self.step else {}))
        else:
            out["choices"] = list(self.choices)
        return out

    @classmethod
    def from_dict(cls, d):
        return cls(d["kind"], d.get("low"), d.get("high"), bool(d.get("log", False)), d.get("step"),
                   tuple(d.get("choices", ())))


def f(low, high, log=False, step=None):
    return Dist("float", float(low), float(high), log, step)


def i(low, high, log=False, step=None):
    return Dist("int", int(low), int(high), log, step)


def c(*choices):
    return Dist("categorical", choices=tuple(choices))


# What `opt` alone means for each setting. Bools and settings with a fixed set of values need no entry (all of
# them are tried); anything else without one needs a range in the file.
DEFAULTS = {
    # training
    "lr": f(2e-5, 1e-3, log=True),
    "lr_d": f(2e-5, 2e-3, log=True),
    "beta1": f(0.3, 0.9),
    "weight_decay": f(1e-6, 1e-2, log=True),
    "plateau_factor": f(0.2, 0.7),
    "plateau_patience": i(3, 15),
    "epochs": i(10, 100, step=10),
    "epochs_decay": i(10, 100, step=10),
    "batch_images": c(4, 8, 16, 32),
    "early_stop_patience": i(3, 15),
    "early_stop_smooth": f(0.0, 0.8),
    # preprocessing
    "patches_per_image": c(1, 2, 4),
    "fg_thresh": f(0.05, 0.3),
    "min_fg": f(0.005, 0.1, log=True),
    "max_defocus_um": c(0.0, 1.0, 2.0, 3.0, 5.0),
    "aug_p": f(0.2, 0.8),
    "aug_scale": f(0.0, 0.5),
    "aug_blur": f(0.0, 2.0),
    "aug_contrast": f(0.0, 0.5),
    "aug_brightness": f(0.0, 0.15),
    "aug_gamma": f(0.0, 0.5),
    "aug_noise": f(0.0, 0.05),
    # model
    "ngf": c(32, 48, 64, 96),
    "ndf": c(32, 64, 96),
    "d_layers": i(2, 4),
    "lambda_l1": f(10.0, 300.0, log=True),
    "loss_l1": f(0.0, 1.0),
    "loss_l2": f(0.0, 1.0),
    "loss_ssim": f(0.0, 1.0),
    "loss_pcc": f(0.0, 1.0),
    "eq_kernel": c(3, 5),
    "eq_fields": c(8, 12, 16, 24),
    "eq_d_fields": c(8, 16, 24),
    "meta_hidden": c(16, 32, 64, 128),
    "meta_drop": f(0.0, 0.5),
    "meta_features": Dist("subset", choices=("modality", "pixel_size", "z_step", "objective_mag", "objective_na",
                                             "immersion", "refractive_index", "sharpness")),
    # boosting
    "boost_shrinkage": f(0.1, 1.0),
    # refocusing
    "refocus_inv_frac": f(0.0, 0.5),
    "refocus_omega_min": f(0.02, 0.5, log=True),
    "refocus_omega_max": f(1.0, 10.0, log=True),
    "refocus_p0": f(0.0, 0.3),
    "refocus_teacher_forcing_steps": i(0, 20000, step=1000),
    "refocus_lambda_refocus": f(10.0, 300.0, log=True),
    "refocus_w_ssim": f(0.0, 2.0),
    "refocus_lambda_focus": f(0.1, 10.0, log=True),
    "refocus_lambda_cons": f(0.0, 1.0),
    "refocus_bf_width": f(0.25, 1.0),
    "refocus_focus_hidden": c(32, 64, 128),
    "refocus_unit_scale_init": f(0.1, 1.0, log=True),
    "refocus_pad_frac": f(0.0, 0.25),
    "refocus_spectral_hidden": c(8, 16, 32),
    "refocus_alpha_jitter": f(0.0, 0.3),
}

SAME_DATA = "the trials must train and validate on the same data to be comparable"
FORBIDDEN = {
    **{s: SAME_DATA for s in ("seed", "studies", "modalities", "z_mode", "norm_from_catalog", "pixel_size_um",
                              "rules", "families", "dataset", "organelles", "index")},
    **{s: "it defines the objective (the validation metric and images every trial is scored on)"
       for s in ("best_metric", "val_whole", "val_pairs", "val_tiles_per_image", "val_every")},
    **{s: "a path or bookkeeping, not a hyperparameter"
       for s in ("run_name", "out_dir", "db_path", "data_root", "lmdb_path", "lmdb_readahead", "cache_dir",
                 "device", "num_workers", "max_bad_files", "n_samples", "keep_every", "init_from", "meta_encoder",
                 "boost_prev", "boost_stages", "stage", "data_backend")},
}
FORBIDDEN_SECTIONS = {
    "split": SAME_DATA,
    "evaluation": "evaluation settings don't change training: try them on a trained run (training.train "
                  "--eval-only)",
}


def is_marker(value):
    return isinstance(value, str) and MARK.match(value) is not None


def _atom(text):
    """A value written inside opt(...) / opt[...]: int, float, bool or word."""
    t = text.strip().strip("'\"")
    if re.fullmatch(r"[+-]?\d+", t):
        return int(t)
    try:
        return float(t)
    except ValueError:
        pass
    if t.lower() in ("true", "false"):
        return t.lower() == "true"
    if t.lower() in ("null", "none", "~"):
        return None
    return t


def _field_info(name):
    from training import config as config_mod
    section, key = config_mod.FLAT[name]
    return section, config_mod.SECTION_MODELS[section].model_fields[key]


def _implicit(name):
    """The search of a bare `opt` for a setting without a DEFAULTS entry: all values of a bool or a Literal."""
    _, info = _field_info(name)
    ann = info.annotation
    if ann is bool:
        return c(False, True)
    if typing.get_origin(ann) is typing.Literal:
        return c(*typing.get_args(ann))
    return None


def parse(name, value, source="config"):
    """The Dist of an `opt` marker for setting `name` (None if `value` isn't one)."""
    if not is_marker(value):
        return None
    from training import config as config_mod
    if name not in config_mod.FLAT:
        raise SystemExit(f"{source}: unknown setting {name}")
    section, info = _field_info(name)
    why = FORBIDDEN.get(name) or FORBIDDEN_SECTIONS.get(section)
    if why:
        raise SystemExit(f"{source}: {name} can't be optimised: {why}")
    m = MARK.match(value)
    is_list = typing.get_origin(info.annotation) is list
    if m["range"] is None and m["choices"] is None:          # bare opt
        dist = DEFAULTS.get(name) or _implicit(name)
        if dist is None:
            raise SystemExit(f"{source}: {name}: opt has no built-in range for it: write opt(low, high) or "
                             f"opt[a, b, ...]")
        return dist
    if m["choices"] is not None:
        items = [_atom(t) for t in m["choices"].split(",") if t.strip()]
        if not items:
            raise SystemExit(f"{source}: {name}: opt[...] needs at least one value")
        if len(set(map(repr, items))) != len(items):
            raise SystemExit(f"{source}: {name}: opt[...] lists a value twice")
        return Dist("subset" if is_list else "categorical", choices=tuple(items))
    if is_list:
        raise SystemExit(f"{source}: {name} is a list: search which items it has with opt[a, b, ...]")
    parts = [t.strip() for t in m["range"].split(",") if t.strip()]
    if len(parts) < 2:
        raise SystemExit(f"{source}: {name}: opt(low, high[, log][, step=s]), got {value!r}")
    low, high = _atom(parts[0]), _atom(parts[1])
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (low, high)):
        raise SystemExit(f"{source}: {name}: the bounds of opt(low, high) must be numbers, got {value!r}")
    log, step = False, None
    for extra in parts[2:]:
        if extra.lower() == "log":
            log = True
        elif extra.lower().startswith("step="):
            step = _atom(extra.split("=", 1)[1])
            if not isinstance(step, (int, float)) or isinstance(step, bool) or step <= 0:
                raise SystemExit(f"{source}: {name}: step must be a number > 0, got {extra!r}")
        else:
            raise SystemExit(f"{source}: {name}: opt(...) understands log and step=s, not {extra!r}")
    if not low < high:
        raise SystemExit(f"{source}: {name}: opt(low, high) needs low < high, got {value!r}")
    if log and low <= 0:
        raise SystemExit(f"{source}: {name}: a log range needs low > 0, got {value!r}")
    if log and step:
        raise SystemExit(f"{source}: {name}: a range is either log or stepped, not both")
    as_int = isinstance(low, int) and isinstance(high, int) and (step is None or isinstance(step, int))
    if info.annotation is int and not as_int:
        raise SystemExit(f"{source}: {name} is an integer: write its bounds without a point, e.g. opt(8, 32)")
    return Dist("int" if as_int else "float", low, high, log, step)


def extract(values, source="config"):
    """(values without the opt markers, {name: Dist} of the markers)."""
    space, clean = {}, {}
    for name, value in values.items():
        dist = parse(name, value, source)
        if dist is None:
            clean[name] = value
        else:
            space[name] = dist
    return clean, space


def defaults(names, source="--opt"):
    """{name: Dist} of the built-in searches of these settings (--opt lr ngf)."""
    return {n: parse(n, "opt", source) for n in names}


def check(space, cfg):
    """Fail early when a value of the search isn't a valid setting of this config (e.g. ngf: opt[0, 64])."""
    for name, dist in space.items():
        if dist.kind == "subset":
            probes = [list(dist.choices)]
        elif dist.kind == "categorical":
            probes = list(dist.choices)
        else:
            probes = [dist.low, dist.high]
        for v in probes:
            try:
                cfg.replace(**{name: v})
            except SystemExit as e:
                raise SystemExit(f"opt {name}: {v!r} isn't a valid value here ({e})") from None


def suggest(trial, space):
    """{name: value} of an Optuna trial for every searched setting."""
    out = {}
    for name, d in space.items():
        if d.kind == "float":
            out[name] = trial.suggest_float(name, d.low, d.high, log=d.log, step=d.step)
        elif d.kind == "int":
            out[name] = trial.suggest_int(name, int(d.low), int(d.high), log=d.log, step=int(d.step or 1))
        elif d.kind == "categorical":
            out[name] = trial.suggest_categorical(name, list(d.choices))
        else:
            out[name] = [item for item in d.choices if trial.suggest_categorical(f"{name}.{item}", [True, False])]
    return out


def values_of(params, space):
    """{name: value} from a finished trial's params (subsets are stored item by item)."""
    out = {}
    for name, d in space.items():
        if d.kind == "subset":
            out[name] = [item for item in d.choices if params.get(f"{name}.{item}")]
        elif name in params:
            out[name] = params[name]
    return out


def dump(space):
    return {name: d.as_dict() for name, d in space.items()}


def load(data):
    return {name: Dist.from_dict(d) for name, d in (data or {}).items()}


def describe(space):
    return [f"{name}: {d.text()}" for name, d in space.items()]


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
