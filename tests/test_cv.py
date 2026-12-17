"""training.cv: every (architecture, fold) trained in parallel processes, then summarised and ensembled."""
import csv
import json
import sys

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("skimage")
pytest.importorskip("matplotlib")

from tests.test_training import TINY  # noqa: E402


def cv(*argv):
    from training import cv as cv_mod
    old, sys.argv = sys.argv, ["cv", *argv]
    try:
        return cv_mod.main()
    finally:
        sys.argv = old


def test_writers_with_the_same_pid_each_get_a_temporary_file_of_their_own(tmp_path, monkeypatch):
    """The jobs of a CV run in pods of their own, which share the disk but each count process ids from 1: two jobs
    were both pid 45 and wrote .config.yaml.45.tmp at once, and the second rename found its file gone. Threads
    share one pid too, so 8 of them writing one file reproduce it (with pid names, 7 of the 8 fail)."""
    import os
    import threading
    from training import cv as cv_mod
    monkeypatch.setattr(os, "getpid", lambda: 45)
    path = tmp_path / "config.yaml"
    texts = [f"writer {i}\n" * 2000 for i in range(8)]
    errors, start = [], threading.Barrier(len(texts))

    def write(text):
        start.wait()
        try:
            for _ in range(25):
                cv_mod.atomic_write(path, text)
        except OSError as e:
            errors.append(e)

    threads = [threading.Thread(target=write, args=(t,)) for t in texts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert path.read_text() in texts                      # one writer's file, whole
    assert not list(tmp_path.glob(".*.tmp"))
    assert len({cv_mod.temp_path(path) for _ in range(100)}) == 100


def test_two_folds_of_both_models_in_parallel(tmp_path, catalog_db):
    import shutil
    db = tmp_path / "cv.db"
    shutil.copy(catalog_db, db)
    settings = {**TINY, "run_name": "tiny", "index": "db", "db_path": str(db), "out_dir": str(tmp_path / "runs"),
                "cache_dir": str(tmp_path / "cache"), "dataset": "S-BIAD1047", "split_group_by": "fov",
                "split_ratios": [0.5, 0.25, 0.25], "split_balance": "groups", "split_shuffle": True}
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump(settings))
    cv("--config", str(config), "--folds", "2", "--archs", "pix2pix", "unet", "--jobs", "2")
    cv_dir = next((tmp_path / "runs").glob("cv_tiny_lmc1_2fold_*"))
    runs = sorted(p.name.rsplit("_", 1)[0] for p in cv_dir.iterdir() if (p / "summary.json").exists())
    assert runs == ["pix2pix_tiny_lmc1_fold0", "pix2pix_tiny_lmc1_fold1", "unet_tiny_lmc1_fold0",
                    "unet_tiny_lmc1_fold1"]
    folds = json.loads((cv_dir / "folds.json").read_text())
    assert set(folds) == {"0", "1"} and not set(folds["0"]["val_groups"]) & set(folds["1"]["val_groups"])
    assert folds["0"]["test_studies"] == folds["1"]["test_studies"]
    rows = list(csv.DictReader(open(cv_dir / "cv_summary.csv")))
    assert len(rows) == 4 and {"test_ssim", "val_ssim", "best_epoch"} <= set(rows[0])
    summary = json.loads((cv_dir / "cv_summary.json").read_text())
    assert summary["by_arch"]["unet"]["test_ssim"]["n"] == 2 and summary["by_arch"]["pix2pix"]["folds"] == [0, 1]
    assert any(k.startswith("test_ssim: pix2pix - unet") for k in summary["paired"])
    for run in (p for p in cv_dir.iterdir() if (p / "summary.json").exists()):   # each fold also scores its val
        assert json.loads((run / "eval_best_val" / "metrics.json").read_text())["split"] == "val"
    same = ("--config", str(config), "--folds", "2", "--archs", "pix2pix", "unet", "--jobs", "2", "--cv-dir", str(cv_dir))
    cv(*same)                                                           # again: everything is done, nothing reruns
    log = (cv_dir / "cv_log.txt").read_text(encoding="utf-8")
    assert log.count("skip ") == 4 and len(list(cv_dir.glob("unet_tiny_lmc1_fold1_*"))) == 1
    stopped = next(cv_dir.glob("unet_tiny_lmc1_fold1_*")) / "log.txt"   # as if the pod had stopped it
    lines = stopped.read_text(encoding="utf-8").splitlines()
    stopped.write_text("".join(line + "\n" for line in lines[:-1]), encoding="utf-8")   # without its last "done"
    cv(*same)
    log = (cv_dir / "cv_log.txt").read_text(encoding="utf-8")
    assert "resume unet_fold1" in log and len(list(cv_dir.glob("unet_tiny_lmc1_fold1_*"))) == 1
    assert stopped.read_text(encoding="utf-8").rstrip().endswith("done")
    with pytest.raises(SystemExit, match="other settings"):            # joining a CV needs the same settings
        cv(*same, "--epochs", "3")
    summary_1 = next(cv_dir.glob("unet_tiny_lmc1_fold1_*")) / "summary.json"
    summary_1.rename(summary_1.with_suffix(".hidden"))                 # as if fold 1 were still training
    cv("--ensemble", str(cv_dir), "--archs", "unet")
    assert not (cv_dir / "eval_ensemble_unet").exists()
    assert "only folds [0] of 2 are finished" in (cv_dir / "cv_log.txt").read_text(encoding="utf-8")
    cv("--ensemble", str(cv_dir), "--archs", "unet", "--partial")     # fold 1 is still training: not yet
    assert not (cv_dir / "eval_ensemble_unet").exists()
    assert "unet_tiny_lmc1_fold1_" in (cv_dir / "cv_log.txt").read_text(encoding="utf-8").splitlines()[-1]
    summary_1.with_suffix(".hidden").rename(summary_1)
    cv("--ensemble", str(cv_dir), "--archs", "unet")
    ens = json.loads((cv_dir / "eval_ensemble_unet" / "metrics.json").read_text())
    assert ens["split"] == "test" and "ensemble of 2 unet folds" in ens["checkpoint"]
    assert not list(cv_dir.glob(".*.tmp"))                              # atomic writes leave nothing behind
    from training.cv import ensemble, still_training
    assert still_training(cv_dir, "unet") == [] and still_training(cv_dir, "unet_boost2") == []
    for f in ("fold0", "fold1"):                                       # as if the CV had 3 folds, the third untrained
        cfg_file = next(cv_dir.glob(f"unet_tiny_lmc1_{f}_*")) / "config.yaml"
        data = yaml.safe_load(cfg_file.read_text())
        data["split"]["folds"] = 3
        cfg_file.write_text(yaml.safe_dump(data))
    import shutil as sh
    sh.move(cv_dir / "eval_ensemble_unet", tmp_path / "ens_all")
    lines = []
    ensemble(cv_dir, ["unet"], lines.append)
    assert not (cv_dir / "eval_ensemble_unet").exists() and "only folds [0, 1] of 3" in lines[-1]
    ensemble(cv_dir, ["unet"], lines.append, partial=True)
    assert "the ensemble of the finished folds" in "".join(lines)
    ens = json.loads((cv_dir / "eval_ensemble_unet" / "metrics.json").read_text())
    assert "ensemble of 2 unet folds" in ens["checkpoint"]
    for f in ("fold0", "fold1"):
        cfg_file = next(cv_dir.glob(f"unet_tiny_lmc1_{f}_*")) / "config.yaml"
        data = yaml.safe_load(cfg_file.read_text())
        data["split"]["folds"] = 2
        cfg_file.write_text(yaml.safe_dump(data))

    cv("--ensemble", str(cv_dir), "--archs", "unet", "--eval-z-mode", "all", "--eval-pairs", "3")   # other images
    other = json.loads((cv_dir / "eval_ensemble_unet_all3" / "metrics.json").read_text())
    assert other["z_mode"] == "all" and other["model"]["n"] <= 3 * 4
    assert sorted(p.name for p in cv_dir.glob("eval_ensemble_*")) == ["eval_ensemble_unet", "eval_ensemble_unet_all3"]


def test_refocus_folds_pretrain_then_train_joint(tmp_path, catalog_db):
    """--pretrain: each fold's joint run starts from that fold's pretraining."""
    import shutil
    pytest.importorskip("escnn")
    db = tmp_path / "cv.db"
    shutil.copy(catalog_db, db)
    base = {**TINY, "index": "db", "db_path": str(db), "out_dir": str(tmp_path / "runs"),
            "cache_dir": str(tmp_path / "cache"), "dataset": "S-BIAD1047", "split_group_by": "fov",
            "split_ratios": [0.5, 0.25, 0.25], "split_balance": "groups", "split_shuffle": True,
            "organelles": ["Nucleus", "Mitochondria"], "equivariant": True, "refocus_enabled": True,
            "patch_size": 33, "eq_fields": 2, "eq_d_fields": 2, "refocus_val_stacks": 1, "refocus_val_slices": 2,
            "eval_pairs": 2, "eval_whole": True, "val_whole": 2}
    joint, pre = tmp_path / "joint.yaml", tmp_path / "pretrain.yaml"
    joint.write_text(yaml.safe_dump({**base, "run_name": "rjoint", "stage": "joint"}))
    pre.write_text(yaml.safe_dump({**base, "run_name": "rpre", "stage": "pretrain_refocus"}))
    args = ("--config", str(joint), "--pretrain", str(pre), "--folds", "2", "--jobs", "2")
    cv(*args)
    cv_dir = next((tmp_path / "runs").glob("cv_rjoint_lmc1_2fold_*"))
    assert (cv_dir / "config_pretrain.yaml").exists()
    for fold in (0, 1):
        pre_run = next(cv_dir.glob(f"pix2pix_rpre_lmc1_fold{fold}_*"))
        joint_run = next(cv_dir.glob(f"pix2pix_rjoint_lmc1_fold{fold}_*"))
        assert f"generator initialised from {pre_run}" in (joint_run / "log.txt").read_text()
        assert (joint_run / "eval_best" / "metrics.json").exists() and not (pre_run / "eval_best").exists()
    rows = list(csv.DictReader(open(cv_dir / "cv_summary.csv")))
    assert sorted(r["fold"] for r in rows) == ["0", "1"] and all("rjoint" in r["run"] for r in rows)
    cv(*args, "--cv-dir", str(cv_dir))                                  # again: everything is done
    assert (cv_dir / "cv_log.txt").read_text(encoding="utf-8").count("skip ") == 2
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump({**base, "run_name": "rpre", "stage": "pretrain_refocus", "split_seed": 7}))
    with pytest.raises(SystemExit, match="split the data alike"):
        cv("--config", str(joint), "--pretrain", str(other), "--folds", "2")
