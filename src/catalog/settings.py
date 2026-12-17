"""Machine-specific settings: where the catalog, the images and the outputs are on this machine.

They come from environment variables, or from the repository's .env file (KEY="value" lines, ${VAR} expanded,
bash-compatible, so scripts can `source` it too). A variable set in the environment wins over .env, so one command
can override it: `LMC_DB_PATH=data/lmc.db python3 -m catalog.db`. LMC_ENV_FILE picks another file
(relative to the repository), or none at all with LMC_ENV_FILE=none.

    LMC_DB_PATH      the catalog (SQLite)                       default <repo>/data/lmc.db
    LMC_DATA_ROOTS   image folders for training, ':'-separated  default none (the catalog's stored locations)
    LMC_CACHE_DIR    training caches (tile index)               default <repo>/data/cache
    LMC_RUNS_DIR     training runs                              default <repo>/runs
    LMC_LMDB_PATH    the tiled LMDB store (data_backend: lmdb)  default <repo>/data/lmc.lmdb
    LMC_MODELS_DIR   pretrained encoders (validation/vit.py)    default <repo>/data/models
    LMC_STAGING      the scraper's temporary downloads          default <repo>/data/staging
    LMC_REMOTE       rclone destination of the scraper          default gdrive:LightMyCells
    LMC2_ZIPS        Light My Cells 2 zips and unzipped images  default <repo>/data/LMC_2026
    LMC_TORCH_HOME   downloaded network weights (LPIPS's VGG16)  default $TORCH_HOME or ~/.cache/torch

Relative paths are relative to the repository. See .env.example.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # the repository (src/catalog/settings.py -> repo root)
_loaded = None


def _parse_value(raw):
    """(value, expand ${VAR}?) of what follows KEY=. Quoted values may be followed by a # comment."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        rest = raw[end + 1:].strip() if end > 0 else None
        if rest is None or (rest and not rest.startswith("#")):
            raise ValueError("unclosed quote, or text after the closing quote")
        return raw[1:end], raw[0] == '"'                # 'single quotes': taken literally
    return raw.split(" #", 1)[0].strip(), True          # unquoted: an inline comment ends it


def load_env():
    """Read the .env file into os.environ once (variables already set keep their value). Returns its path."""
    global _loaded
    if _loaded is not None:
        return _loaded or None
    name = os.environ.get("LMC_ENV_FILE", ".env")
    path = None if name.strip().lower() in ("", "none", "0", "false") else Path(name)
    if path is not None and not path.is_absolute():
        path = ROOT / path
    if path is None or not path.is_file():
        _loaded = ""
        return None
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, sep, raw = line.partition("=")
        key = key.strip()
        if not sep or not key.replace("_", "").isalnum():
            raise SystemExit(f"{path}:{number}: expected KEY=value, got {line!r}")
        try:
            value, expand = _parse_value(raw)
        except ValueError as e:
            raise SystemExit(f"{path}:{number}: {e}: {line!r}") from None
        if expand:
            value = os.path.expanduser(os.path.expandvars(value))
        os.environ.setdefault(key, value)
    _loaded = str(path)
    return path


def get(name, default=None):
    load_env()
    value = os.environ.get(name, "")
    return value if value.strip() else default


def path(name, default):
    """A path setting as a Path; relative ones are relative to the repository."""
    p = Path(get(name, str(default)))
    return p if p.is_absolute() else ROOT / p


def paths(name):
    """A ':'-separated list of folders (like PATH), as strings; empty entries are skipped."""
    return [p for p in (get(name, "") or "").split(os.pathsep) if p.strip()]


load_env()
