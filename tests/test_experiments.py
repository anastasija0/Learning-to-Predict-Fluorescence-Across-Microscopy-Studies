"""Experiment folders: configs/<experiment>/{preprocessing,split,model,training,validation,evaluation}.yaml plus one
file per organelle."""
import argparse
from pathlib import Path

import pytest
import yaml

from training import config as C

CONFIGS = Path(C.ROOT) / "configs"
EXPERIMENTS = sorted(p.parent for p in CONFIGS.glob("*/preprocessing.yaml") if (p.parent / "nucleus.yaml").exists())
STAGED = sorted(p.parent for p in CONFIGS.glob("*/refocus.yaml"))   # run files per training stage, not organelle


def args_for(config, **flags):
    ns = argparse.Namespace(**{f.name: None for f in C.fields(C.Config)}, config=str(config))
    for k, v in flags.items():
        setattr(ns, k, v)
    return ns


@pytest.mark.parametrize("experiment", EXPERIMENTS, ids=lambda p: p.name)
def test_every_experiment_has_its_parts_and_organelles(experiment):
    for part in C.SECTION_FILES:
        assert (experiment / f"{part}.yaml").is_file()
    for organelle in C.ORGANELLES:
        cfg = C.from_args(args_for(experiment / f"{organelle.lower()}.yaml"))     # loads and passes every check
        assert cfg.organelles == [organelle] and organelle.lower() in cfg.run_name
        assert cfg.rules and cfg.rules[0]["name"] == "blank images and dark frames"   # the experiment's rules
        assert C.from_args(args_for(experiment, organelle=organelle)) == cfg      # the folder + --organelle
    every = C.from_args(args_for(experiment / "all.yaml"))                         # one model for all four
    assert every.organelles == list(C.ORGANELLES) and every.rules[0]["name"] == "blank images and dark frames"


@pytest.mark.parametrize("experiment", STAGED, ids=lambda p: p.name)
def test_every_staged_experiment_loads(experiment):
    for part in C.SECTION_FILES:
        assert (experiment / f"{part}.yaml").is_file()
    runs = sorted(p for p in experiment.glob("*.yaml") if p.stem not in C.SECTION_FILES + C.OPTIONAL_SECTION_FILES)
    assert runs
    stages = set()
    for run in runs:
        cfg = C.from_args(args_for(run))                                          # loads and passes every check
        assert cfg.refocus_enabled and cfg.rules[0]["name"] == "blank images and dark frames"
        stages.add(cfg.stage)
    assert stages == set(C.STAGES)


def test_baseline_values():
    base = CONFIGS / "pix2pix_baseline"
    nucleus = C.from_args(args_for(base / "nucleus.yaml"))
    assert nucleus.split_pin == {"train": [25, 26]} and nucleus.ratios == {"train": 0.7, "val": 0.15, "test": 0.15}
    assert (nucleus.patch_size, nucleus.lambda_l1, nucleus.epochs, nucleus.best_metric) == (256, 100.0, 100, "ssim")
    assert C.from_args(args_for(base / "mitochondria.yaml")).split_pin == {"train": [25, 27]}
    fov = C.from_args(args_for(base / "nucleus_fov.yaml"))                 # the other split: by field of view
    assert (fov.split_group_by, fov.split_stratify_by, fov.split_pin) == ("fov", ["study"], {})
    actin = C.from_args(args_for(base / "actin.yaml"))
    assert actin.ratios["test"] == 0 and actin.split_balance == "groups" and actin.split_stratify_by == []


@pytest.fixture
def experiment(tmp_path):
    exp = tmp_path / "exp"
    exp.mkdir()
    for part in C.SECTION_FILES:
        (exp / f"{part}.yaml").write_text("{}\n")
    (exp / "preprocessing.yaml").write_text(yaml.safe_dump({"patch_size": 128, "train_tile": 256, "rules": [
        {"name": "shared", "where": "input_std = 0", "drop_from": ["train"]}]}))
    (exp / "training.yaml").write_text(yaml.safe_dump({"training": {"epochs": 7, "seed": 3}}))   # wrapped: also fine
    (exp / "split.yaml").write_text(yaml.safe_dump({"ratios": [0.8, 0.1, 0.1], "pin": {"train": [25]}}))
    (exp / "tubulin.yaml").write_text(yaml.safe_dump({
        "run": {"run_name": "t"}, "data": {"organelles": ["Tubulin"]},
        "preprocessing": {"patch_size": 64, "rules": [{"name": "own", "where": "label = 'x'", "exclude": True}]},
        "split": {"pin": {}}}))
    return exp


def test_organelle_file_wins_and_rules_add_up(experiment):
    cfg = C.from_args(args_for(experiment / "tubulin.yaml"))
    assert (cfg.patch_size, cfg.train_tile, cfg.epochs, cfg.seed) == (64, 256, 7, 3)
    assert [r["name"] for r in cfg.rules] == ["shared", "own"]
    assert cfg.split_pin == {} and cfg.ratios["train"] == 0.8
    assert C.from_args(args_for(experiment / "tubulin.yaml", epochs=2)).epochs == 2      # flags still win


def test_mistakes(experiment):
    with pytest.raises(SystemExit, match="--organelle"):
        C.from_args(args_for(experiment))                                         # folder without organelle
    with pytest.raises(SystemExit, match="no actin.yaml"):
        C.from_args(args_for(experiment, organelle="Actin"))
    with pytest.raises(SystemExit, match="one part of the experiment"):
        C.from_args(args_for(experiment / "split.yaml"))
    with pytest.raises(SystemExit, match="Tubulin file"):
        C.from_args(args_for(experiment / "tubulin.yaml", organelle="Actin"))
    (experiment / "model.yaml").write_text("epochs: 3\n")
    with pytest.raises(SystemExit, match="belongs in section training"):
        C.from_args(args_for(experiment / "tubulin.yaml"))
    (experiment / "model.yaml").unlink()
    with pytest.raises(SystemExit, match="lacks model.yaml"):
        C.from_args(args_for(experiment / "tubulin.yaml"))


def test_a_runs_config_is_the_merged_whole(experiment, tmp_path):
    cfg = C.from_args(args_for(experiment / "tubulin.yaml"))
    C.save(cfg, tmp_path / "config.yaml")
    assert C.load(tmp_path / "config.yaml") == cfg
