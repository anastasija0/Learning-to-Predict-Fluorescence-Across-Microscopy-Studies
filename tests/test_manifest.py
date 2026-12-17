"""split_images.json: every image of train / val / test, what was scored, and what was left out and why."""
import json
import subprocess
import sys

import pytest

from preprocessing import pairs as P
from preprocessing.split import SETS, Manifest, filter_sets, make_split, write_manifest
from training import config as C
from tests.test_pairs import make_cfg, quiet

BLANK = [{"name": "blank", "where": "input_std = 0", "drop_from": ["train", "val", "test"]}]


def manifest_of(tmp_path, catalog_db, **over):
    cfg = make_cfg(tmp_path, catalog_db, **over)
    samples = P.group_samples(P.find_pairs(cfg, quiet), cfg.organelles)
    split, rep = make_split(cfg, samples, quiet)
    m = Manifest()
    sets = filter_sets(cfg, split, quiet, m, local_only=True)
    write_manifest(tmp_path / "split_images.json", cfg, rep, sets, m)
    return json.loads((tmp_path / "split_images.json").read_text()), sets


def test_every_image_once_with_its_targets(tmp_path, catalog_db):
    m, sets = manifest_of(tmp_path, catalog_db, val_studies=[2], test_studies=[3], rules=BLANK)
    keys = [e["key"] for s in SETS for e in m[s]]
    assert len(keys) == len(set(keys)) == sum(len(sets[s]) for s in SETS)
    assert {e["study"] for e in m["val"]} == {2} and {e["study"] for e in m["test"]} == {3}
    e = m["val"][0]
    assert e["input"].startswith("S-BIAD1047/Files/Images/Study_2/") and set(e["targets"]) == {"Nucleus"}
    assert e["local"] is True and "validation" in e and "evaluated" in e
    assert m["counts"]["train"]["inputs"] == len(m["train"]) and m["counts"]["train"]["left_out"] == 1


def test_left_out_with_reasons(tmp_path, catalog_db):
    m, _ = manifest_of(tmp_path, catalog_db, val_studies=[2], test_studies=[3], rules=BLANK, z_mode="best")
    reasons = {e["reason"] for e in m["left_out"]["train"]}
    assert "rule 'blank'" in reasons and any(r.startswith("z_mode best") for r in reasons)
    blank = next(e for e in m["left_out"]["train"] if e["reason"] == "rule 'blank'")
    assert blank["key"] == "Study_4/image_9_BF_z0" and blank["organelle"] == "Nucleus"
    assert len(m["train"]) == 6                                         # one slice per stack: 6 fields of view
    assert not m["left_out"]["val"]                                     # val keeps every slice


def test_one_target_left_out(tmp_path, catalog_db):
    rule = [{"name": "no mito in train", "match": {"organelle": "mitochondria"}, "drop_from": ["train"]}]
    m, _ = manifest_of(tmp_path, catalog_db, organelles=["Nucleus", "Mitochondria"], val_studies=[2],
                       test_studies=[3], rules=rule)
    gone = m["left_out"]["train"]
    assert gone and {e["organelle"] for e in gone} == {"Mitochondria"}
    kept = {e["key"]: e for e in m["train"]}
    assert all(set(kept[e["key"]]["targets"]) == {"Nucleus"} for e in gone)   # the image stays, with its nucleus


def test_scored_images(tmp_path, catalog_db):
    m, _ = manifest_of(tmp_path, catalog_db, val_studies=[2], test_studies=[3], val_pairs=2, eval_pairs=3,
                       eval_z_mode="middle")
    assert sum(e["validation"] for e in m["val"]) == 2 and sum(e["evaluated"] for e in m["test"]) == 3
    assert not any(e["evaluated"] for e in m["val"])                    # with a test set, it is the one evaluated


def test_the_splitter_writes_it(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db)
    out = tmp_path / "images.json"
    run = subprocess.run([sys.executable, "-m", "preprocessing.split", "--db-path", cfg.db_path, "--dataset", "lmc1",
                          "--val-studies", "2", "--test-studies", "3", "--images", str(out)],
                         capture_output=True, text=True,
                         env={"PYTHONPATH": str(C.ROOT / "src"), "LMC_ENV_FILE": "none", "PATH": ""})
    assert run.returncode == 0, run.stderr
    m = json.loads(out.read_text())
    assert {e["study"] for e in m["test"]} == {3} and m["dataset"] == "S-BIAD1047"


def test_a_training_run_writes_it(tmp_path, catalog_db):
    pytest.importorskip("torch")
    from tests.test_training import run
    out = run(tmp_path, catalog_db, "manifest", "--dataset", "lmc1", val_studies=[2], test_studies=[3], rules=BLANK)
    m = json.loads((out / "split_images.json").read_text())
    split = json.loads((out / "split.json").read_text())
    for s in SETS:
        assert sorted({e["study"] for e in m[s]}) == split["sets"][s]["studies"]
    assert m["left_out"]["train"][0]["reason"] == "rule 'blank'"
