"""Pairs from the catalog: the dataset choice, metadata, z selection, filters, settings of older runs."""
import argparse
import shutil

import pytest
import yaml

from preprocessing import pairs as P
from preprocessing.split import choose_dataset
from training import config as config_mod


def make_cfg(tmp_path, catalog_db, **over):
    path = tmp_path / "c.db"
    if not path.exists():
        shutil.copy(catalog_db, path)
    args = argparse.Namespace(**{f.name: None for f in config_mod.fields(config_mod.Config)}, config=None)
    cfg = config_mod.from_args(args)
    cfg.db_path, cfg.dataset = str(path), "S-BIAD1047"
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def quiet(*_):
    pass


def test_each_dataset_gives_only_its_own_pairs(tmp_path, catalog_db):
    lmc1 = P.find_pairs(make_cfg(tmp_path, catalog_db, dataset="S-BIAD1047"), quiet)
    lmc2 = P.find_pairs(make_cfg(tmp_path, catalog_db, dataset="LMC_2026"), quiet)
    assert {p.source for p in lmc1} == {"S-BIAD1047"} and {p.study for p in lmc1} == {1, 2, 3, 4}
    assert {p.source for p in lmc2} == {"LMC_2026"} and {p.study for p in lmc2} == {1, 31, 32}
    assert all(p.target_z is None for p in lmc1) and all(p.target_z is not None for p in lmc2)


def test_no_dataset_no_pairs(tmp_path, catalog_db):
    with pytest.raises(SystemExit, match="no dataset chosen"):
        P.find_pairs(make_cfg(tmp_path, catalog_db, dataset=""), quiet)


def test_a_folder_named_after_the_other_dataset_is_not_searched(tmp_path):
    lmc2_copy = tmp_path / "data" / "LMC_2026" / "Study_25" / "image_413_BF_z3.ome.tiff"   # same name as LMC1's
    lmc2_copy.parent.mkdir(parents=True)
    lmc2_copy.write_bytes(b"x")
    (tmp_path / "data" / "S-BIAD1047").mkdir()
    roots = [str(tmp_path / "data" / "S-BIAD1047"), str(tmp_path / "data" / "LMC_2026"), str(tmp_path / "other")]
    rel = "Files/Images/Study_25/image_413_BF_z3.ome.tiff"
    assert P.roots_for("S-BIAD1047", roots) == [roots[0], roots[2]]
    assert P._local_path(rel, None, P.roots_for("S-BIAD1047", roots)) == ""          # not LMC2's copy
    assert P._local_path(rel, None, roots) == str(lmc2_copy)                          # what happened before


def test_choose_dataset(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, dataset="")
    with pytest.raises(SystemExit) as e:                  # in the background: an error naming the choices
        choose_dataset(cfg, interactive=False)
    assert "S-BIAD1047" in str(e.value) and "LMC_2026" in str(e.value) and "--dataset" in str(e.value)
    answers = iter(["7", "lmc2"])                         # in a terminal: asked (a wrong answer is asked again)
    assert choose_dataset(cfg, ask=lambda _: next(answers), interactive=True) == "LMC_2026" == cfg.dataset
    cfg.dataset = ""
    assert choose_dataset(cfg, ask=lambda _: "1", interactive=True) == "S-BIAD1047"
    cfg.dataset = "LMC_2026"
    assert choose_dataset(cfg, ask=lambda _: pytest.fail("asked"), interactive=True) == "LMC_2026"


def test_pairs_carry_metadata_and_stored_percentiles(tmp_path, catalog_db):
    pairs = P.find_pairs(make_cfg(tmp_path, catalog_db), quiet)
    p = next(p for p in pairs if (p.study, p.set_no, p.z) == (2, 3, 1))
    assert p.available and p.pixel_size == 0.065 and p.label == "dapi" and p.cell_line == "U2OS"
    assert p.microscope == "Scope 2" and p.input_range and p.target_range
    assert p.target_id == "S-BIAD1047/Files/Images/Study_2/image_3_Nucleus.ome.tiff"
    cfg = make_cfg(tmp_path, catalog_db, norm_lo=0.5)       # no stored 0.5 percentile: computed instead
    assert all(q.input_range is None for q in P.find_pairs(cfg, quiet))


def test_local_path_finds_lmc2_files_under_a_data_root(tmp_path):
    f = tmp_path / "LMC_2026" / "Study_31" / "image_100_BF_z0.ome.tiff"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    rel = "Study_31.zip/Study_31/image_100_BF_z0.ome.tiff"           # the first 'Study_' part is the zip
    assert P._local_path(rel, "/elsewhere/missing.tiff", [str(tmp_path / "LMC_2026")]) == str(f)
    assert P._local_path(rel, "google_drive:folder/x.tiff", []) == ""


def test_select_z_best_uses_the_official_focus(tmp_path, catalog_db):
    pairs = P.find_pairs(make_cfg(tmp_path, catalog_db), quiet)
    best = {(p.study, p.set_no): p.z for p in P.select_z(pairs, "best")}
    assert best[(1, 0)] == 2 and best[(1, 1)] == 3        # from the table (BF_best_z)
    sharpest = max((p for p in pairs if (p.study, p.set_no) == (4, 10)), key=lambda p: p.sharpness).z
    assert best[(4, 10)] == sharpest                      # placeholder zeros: the sharpest slice instead
    sharpest = max((p for p in pairs if (p.study, p.set_no) == (2, 3)), key=lambda p: p.sharpness).z
    assert best[(2, 3)] == sharpest                       # no table for the study: the sharpest slice


def test_filters(tmp_path, catalog_db):
    rules = [{"name": "blank", "where": "input_std = 0 OR input_p99_8 - input_p1 < 25", "drop_from": ["train", "val"]}]
    pairs = P.find_pairs(make_cfg(tmp_path, catalog_db, rules=rules), quiet)
    flagged = [p for p in pairs if p.drop_from]
    assert [(p.study, p.set_no, p.z) for p in flagged] == [(4, 9, 0)] and flagged[0].drop_from == ("train", "val")
    samples = P.group_samples(pairs, ["Nucleus"])
    assert len(P.drop_by_rules(samples, "train", quiet)) == len(samples) - 1
    assert len(P.drop_by_rules(samples, "test", quiet)) == len(samples)
    near = P.near_focus(samples, 0.5, quiet)
    kept = [p for s in near for p in s.pairs]
    assert all(p.defocus_um is None or abs(p.defocus_um) <= 0.5 for p in kept)
    assert any(p.defocus_um is None for p in kept) and len(near) < len(samples)


def test_config_of_an_older_run_still_loads(tmp_path):
    old = {"run_name": "x", "source_id": "S-BIAD1047", "data_root": "/scratch/me/S-BIAD1047", "organelle": "Nucleus"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(old))
    cfg = config_mod.load(path)
    assert cfg.dataset == "S-BIAD1047" and cfg.data_root == ["/scratch/me/S-BIAD1047"]
    path.write_text(yaml.safe_dump({**old, "data_root": ""}))
    assert config_mod.load(path).data_root == []
    path.write_text(yaml.safe_dump({"sources": ["LMC_2026"]}))
    assert config_mod.load(path).dataset == "LMC_2026"
    path.write_text(yaml.safe_dump({"sources": ["S-BIAD1047", "LMC_2026"]}))
    with pytest.raises(SystemExit, match="one dataset"):
        config_mod.load(path)


def test_dataset_names(tmp_path):
    args = argparse.Namespace(**{f.name: None for f in config_mod.fields(config_mod.Config)}, config=None)
    args.dataset = "lmc2"
    assert config_mod.from_args(args).dataset == "LMC_2026"
    args.dataset = "s-biad1047"
    assert config_mod.from_args(args).dataset == "S-BIAD1047"
    args.dataset = "LMC3"
    with pytest.raises(SystemExit, match="not one of"):
        config_mod.from_args(args)


def test_config_rejects_unknown_groups(tmp_path):
    args = argparse.Namespace(**{f.name: None for f in config_mod.fields(config_mod.Config)}, config=None)
    args.balance_by = ["colour"]
    with pytest.raises(SystemExit):
        config_mod.from_args(args)
