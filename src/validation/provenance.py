"""Identities shared by evaluation, reporting and ensemble export."""
import csv
import hashlib
import json
import math
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def cohort(rows):
    keys = ("source", "study", "key", "modality", "z", "organelle", "input_id", "target_id")
    return digest(sorted(tuple(str(row.get(k, "")) for k in keys) for row in rows))


def restore_file_ids(rows, manifest):
    """Recover archived validation file identities and cross-check newer score exports."""
    saved = {}
    if manifest.is_file():
        for entry in json.loads(manifest.read_text())["val"]:
            for organelle, target in entry["targets"].items():
                key = entry["key"], organelle
                if key in saved:
                    raise ValueError(f"{manifest}: ambiguous validation entry {key}")
                saved[key] = entry.get("input"), target
    for row in rows:
        key = row["key"], row["organelle"]
        archived = saved.get(key, (None, None))
        for name, value in zip(("input_id", "target_id"), archived):
            if value and row.get(name) and row[name] != value:
                raise ValueError(f"{manifest}: {name} differs for {key}")
            row[name] = row.get(name) or value or ""


def saved_cohort(result, directory):
    if result.get("cohort_id"):
        return result["cohort_id"]
    path = Path(directory) / "per_image.csv"
    if path.exists():
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if rows:
            return cohort(rows)
    return None


def ensemble_id(folds, checkpoint_ids):
    return digest(sorted(zip(folds, checkpoint_ids)))


def json_metrics(values):
    """JSON has no infinity. psnr_perfect retains the number of exact predictions."""
    if isinstance(values, dict):
        return {k: json_metrics(v) for k, v in values.items()}
    if isinstance(values, float) and not math.isfinite(values):
        return None
    return values


def checkpoint_path(run, checkpoint):
    return Path(run) / "checkpoints" / f"{checkpoint}.pt" if checkpoint in ("best", "latest") else Path(checkpoint)
