"""Config files in sections: reading, writing, mistakes, older files."""
import argparse

import pytest
import yaml

from training import config as C

SECTIONED = """
run: {run_name: x}
data: {organelle: Mitochondria, z_mode: best}
preprocessing:
  norm_hi: 99.0
  rules:
    - {name: dim, where: "label = 'dapi'", fg_thresh: 0.1}
split:
  ratios: {train: 0.7, val: 0.2, test: 0.1}
  group_by: study
  stratify_by: [modality, pixel_size_band]
  balance: groups
  shuffle: true
training: {epochs: 3}
"""


def args_for(path, **flags):
    ns = argparse.Namespace(**{f.name: None for f in C.fields(C.Config)}, config=str(path))
    for k, v in flags.items():
        setattr(ns, k, v)
    return ns


def test_sections_are_read(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text(SECTIONED)
    cfg = C.from_args(args_for(f))
    assert (cfg.organelles, cfg.z_mode, cfg.norm_hi, cfg.epochs) == (["Mitochondria"], "best", 99.0, 3)
    assert cfg.ratios == {"train": 0.7, "val": 0.2, "test": 0.1} and cfg.split_balance == "groups"
    assert cfg.split_stratify_by == ["modality", "pixel_size_band"] and cfg.split_shuffle
    assert cfg.rules[0]["fg_thresh"] == 0.1
    assert C.from_args(args_for(f, epochs=9, split_ratios=["0.8", "0.1", "0.1"])).ratios["train"] == 0.8   # flags win


def test_saved_config_round_trips(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text(SECTIONED)
    cfg = C.from_args(args_for(f))
    C.save(cfg, tmp_path / "config.yaml")
    written = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert list(written) == list(C.SECTIONS) and written["split"]["ratios"] == {"train": 0.7, "val": 0.2, "test": 0.1}
    assert C.load(tmp_path / "config.yaml") == cfg


def test_mistakes_are_named(tmp_path):
    f = tmp_path / "c.yaml"
    for text, msg in [("training: {organelles: [Actin]}", "belongs in section data"),
                      ("data: {organelles: [Golgi]}", "organelles: one or more of"),
                      ("split: {ratio: [0.8, 0.2]}", "unknown setting split.ratio"),
                      ("split: {ratios: [0.8, 0.3, 0.1]}", "adding up to 1"),
                      ("split: {ratios: {train: 1.0}}", "train and val"),
                      ("split: {balance: pixels}", "split_balance"),
                      ("preprocessing: {rules: [{where: '1'}]}", "does nothing"),
                      ("colour: red", "unknown setting colour"),
                      ("preprocessing: {flatfield: 0.125, input_background: poly}", "choose one"),
                      ("preprocessing: {target_variance: true, lmsf_target: true}\ndata: {data_backend: lmdb}",
                       "one at a time"),
                      ("preprocessing: {segmentation_mask: true}", "need data_backend lmdb"),
                      ("preprocessing: {segmentation_mask: true, input_background: poly}\ndata: {data_backend: lmdb}",
                       "uncorrected input"),
                      ("model: {l1_mode: foreground, loss_l1: 0, loss_ssim: 1}", "loss_l1 must be > 0"),
                      ("preprocessing: {elastic_prob: 1.5}", "elastic_prob")]:
        f.write_text(text)
        with pytest.raises(SystemExit, match=msg):
            C.from_args(args_for(f))


def test_flat_files_of_older_runs_load(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text(yaml.safe_dump({"source_id": "S-BIAD1047", "val_frac": 0.25, "epochs": 2,
                                 "drop_flat_images": True, "min_dynamic_range": 30}))
    cfg = C.load(f)
    assert cfg.dataset == "S-BIAD1047" and cfg.ratios == {"train": 0.75, "val": 0.25, "test": 0.0}
    assert len(cfg.rules) == 1 and "< 30" in cfg.rules[0]["where"]          # the old switch, as a rule


def test_retired_settings_of_older_runs_are_skipped(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text(SECTIONED + "postprocessing: {tta: false, sigma: []}\npost_gamma: [1.0]\n")
    assert C.load(f).run_name == "x"                   # an older run's config.yaml still loads
    f.write_text(SECTIONED + "colours: {red: 1}\n")
    with pytest.raises(SystemExit, match="unknown setting"):   # anything else unknown is still a mistake
        C.load(f)


def test_rules_are_not_a_flag():
    assert "--rules" not in C.build_parser().format_help()
