"""training.hpo: trials of an Optuna study, each a training run, from the `opt` settings of a config."""
import csv
import json
import shutil
import sys

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("skimage")
optuna = pytest.importorskip("optuna")

from tests.test_training import TINY  # noqa: E402


def hpo(*argv):
    from training import hpo as hpo_mod
    old, sys.argv = sys.argv, ["hpo", *argv]
    try:
        return hpo_mod.main()
    finally:
        sys.argv = old


def test_a_small_search(tmp_path, catalog_db):
    db = tmp_path / "h.db"
    shutil.copy(catalog_db, db)
    settings = {**TINY, "run_name": "srch", "index": "db", "db_path": str(db), "out_dir": str(tmp_path / "runs"),
                "cache_dir": str(tmp_path / "cache"), "dataset": "S-BIAD1047", "val_studies": [2], "arch": "unet",
                "epochs": 2, "lr": "opt", "ngf": "opt[4, 8]"}
    config = tmp_path / "srch.yaml"
    config.write_text(yaml.safe_dump(settings))

    from training import train
    old, sys.argv = sys.argv, ["train", "--config", str(config)]
    try:
        with pytest.raises(SystemExit, match="training.hpo"):       # training refuses `opt`
            train.main()
    finally:
        sys.argv = old

    hpo("--config", str(config), "--trials", "3", "--jobs", "2", "--poll", "0.2", "--opt", "loss_ssim",
        "--pruner", "none", "--startup-trials", "2")
    study_dir = next((tmp_path / "runs").glob("hpo_srch_lmc1_*"))
    rows = list(csv.DictReader(open(study_dir / "trials.csv")))
    assert len(rows) == 3 and all(r["state"] == "COMPLETE" for r in rows), rows
    assert {"lr", "ngf", "loss_ssim", "val_ssim"} <= set(rows[0])
    best = json.loads((study_dir / "best.json").read_text())
    assert set(best["values"]) == {"lr", "ngf", "loss_ssim"} and best["objective"] == "val_ssim"
    runs = sorted((study_dir / "trials").glob("unet_srch_t*"))
    assert len(runs) == 3 and not list(runs[0].glob("eval_*"))         # trials never score the test set
    assert not (runs[0] / "checkpoints" / "latest.pt").exists() and (runs[0] / "checkpoints" / "best.pt").exists()

    from training import config as C
    import argparse
    ns = argparse.Namespace(**{f.name: None for f in C.fields(C.Config)}, config=str(study_dir / "best.yaml"))
    cfg = C.from_args(ns)                                              # best.yaml is an ordinary config
    assert cfg.ngf == best["values"]["ngf"] and abs(cfg.lr - best["values"]["lr"]) < 1e-12

    hpo("--study-dir", str(study_dir), "--trials", "4", "--poll", "0.2")    # join: one more trial
    rows = list(csv.DictReader(open(study_dir / "trials.csv")))
    assert len(rows) == 4 and rows[3]["lr"] not in {r["lr"] for r in rows[:3]}   # not a replay of the first
    with pytest.raises(SystemExit, match="can't change"):
        hpo("--study-dir", str(study_dir), "--epochs", "5")
    with pytest.raises(SystemExit, match="other settings"):
        hpo("--config", str(config), "--study-dir", str(study_dir), "--epochs", "1", "--opt", "loss_ssim")
    hpo("--summarize", str(study_dir))
    assert "best: trial" in (study_dir / "hpo_log.txt").read_text(encoding="utf-8")


def test_pruning_stops_a_trial_and_kills_its_run(tmp_path, catalog_db, monkeypatch):
    """A pruned trial's training process is stopped while it trains, and the trial is PRUNED."""
    from training import hpo as hpo_mod
    real = hpo_mod.open_study

    def always_prune(*a, **k):                                       # every validation is below the threshold
        study = real(*a, **k)
        study.pruner = optuna.pruners.ThresholdPruner(lower=2.0, n_warmup_steps=0)
        return study
    monkeypatch.setattr(hpo_mod, "open_study", always_prune)
    db = tmp_path / "h.db"
    shutil.copy(catalog_db, db)
    settings = {**TINY, "run_name": "prn", "index": "db", "db_path": str(db), "out_dir": str(tmp_path / "runs"),
                "cache_dir": str(tmp_path / "cache"), "dataset": "S-BIAD1047", "val_studies": [2], "arch": "unet",
                "epochs": 50, "epochs_decay": 0, "lr_policy": "constant", "lr": "opt"}
    config = tmp_path / "prn.yaml"
    config.write_text(yaml.safe_dump(settings))
    hpo("--config", str(config), "--trials", "1", "--poll", "0.05")
    study_dir = next((tmp_path / "runs").glob("hpo_prn_lmc1_*"))
    rows = list(csv.DictReader(open(study_dir / "trials.csv")))
    assert [r["state"] for r in rows] == ["PRUNED"]
    run = next((study_dir / "trials").glob("unet_prn_t0000_*"))
    epochs = len(list(csv.DictReader(open(run / "metrics.csv"))))
    assert 1 <= epochs < 50 and not (run / "log.txt").read_text().rstrip().endswith("done")   # killed early
    assert "pruned at epoch" in (study_dir / "hpo_log.txt").read_text(encoding="utf-8")
