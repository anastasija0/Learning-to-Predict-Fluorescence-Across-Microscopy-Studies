"""Names, families and simple matching: cell_type / vendor / label_kind, own families, match in rules and pins."""
import argparse
import subprocess
import sys

import pytest

from preprocessing import pairs as P
from preprocessing import rules as R
from preprocessing.split import make_split
from training import config as C
from tests.test_pairs import make_cfg, quiet


def test_regexp_ignores_case_and_finds_anywhere():
    assert R.regexp("zeiss", "Inverted Zeiss Axio Observer") and R.regexp("^hela", "HeLa Cells")
    assert not R.regexp("^hela", "U2OS") and not R.regexp("x", None)


def test_built_in_families(tmp_path, catalog_db):
    pairs = P.find_pairs(make_cfg(tmp_path, catalog_db, organelles=["Nucleus", "Mitochondria"]), quiet)
    fam = {(p.study, p.organelle): dict(p.extra) for p in pairs}
    assert fam[(1, "Nucleus")]["cell_type"] == "HeLa" and fam[(2, "Nucleus")]["cell_type"] == "U2OS"
    assert fam[(2, "Nucleus")]["label_kind"] == "dye"                           # DAPI
    assert fam[(1, "Mitochondria")]["label_kind"] == "dye"                      # MitoTracker
    assert fam[(4, "Nucleus")]["vendor"] == "Scope 4"                           # no pattern: the value itself
    lmc2 = P.find_pairs(make_cfg(tmp_path, catalog_db, dataset="LMC_2026"), quiet)
    assert {dict(p.extra)["label_kind"] for p in lmc2 if p.study == 31} == {"fluorescent protein"}   # H2B-GFP


def test_match_in_rules(tmp_path, catalog_db):
    rules = [{"name": "dapi or sir", "match": {"label": ["dapi", "^sir"]}, "weight": 3},
             {"name": "U2OS study 2 only", "match": {"cell_type": "u2os", "study": 2}, "fg_thresh": 0.05},
             {"name": "both", "match": {"label": "hoechst"}, "where": "z = 0", "drop_from": ["train"]}]
    pairs = P.find_pairs(make_cfg(tmp_path, catalog_db, rules=rules), quiet)
    assert {p.study for p in pairs if p.weight == 3} == {2, 4}                  # DAPI, SiR-DNA
    assert {p.study for p in pairs if p.overrides} == {2}
    assert {(p.label, p.z) for p in pairs if p.drop_from} == {("hoechst", 0)}


def test_pin_by_match(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, split_ratios=[0.5, 0.5, 0.0], split_pin={"test": {"cell_type": "u2os"}},
                   split_balance="groups")
    split, rep = make_split(cfg, P.group_samples(P.find_pairs(cfg, quiet), ["Nucleus"]), quiet)
    assert rep["sets"]["test"]["studies"] == [2] and 2 not in rep["sets"]["train"]["studies"]


def test_own_families_and_grouping_by_them(tmp_path, catalog_db):
    families = {"cell_group": {"from": "cell_line", "epithelial": "hela|mdck", "bone": "u2os"}}
    cfg = make_cfg(tmp_path, catalog_db, families=families, split_stratify_by=["cell_group"],
                   balance_by=["cell_group"])
    pairs = P.find_pairs(cfg, quiet)
    assert {dict(p.extra)["cell_group"] for p in pairs} == {"epithelial", "bone"}
    samples = P.group_samples(pairs, ["Nucleus"])
    assert {P.value_of(s, "cell_group") for s in samples} == {"epithelial", "bone"}
    assert {s.stratum for s in samples} == {("epithelial",), ("bone",)}


def args_for(**over):
    ns = argparse.Namespace(**{f.name: None for f in C.fields(C.Config)}, config=None)
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def test_config_checks(tmp_path):
    for families, msg in [({"label": {"from": "label", "x": "y"}}, "already a field"),
                          ({"g": {"x": "y"}}, "needs from"), ({"g": {"from": "label", "x": "(("}}, "regular expression")]:
        f = tmp_path / "c.yaml"
        f.write_text(f"preprocessing: {{families: {families!r}}}".replace("'", '"'))
        with pytest.raises(SystemExit, match=msg):
            C.from_args(argparse.Namespace(**{**vars(args_for()), "config": str(f)}))
    cfg = C.from_args(args_for(balance_by=["cell_type"], eval_group_by=["vendor", "study"]))
    assert cfg.balance_by == ["cell_type"]
    with pytest.raises(SystemExit, match="balance_by"):
        C.from_args(args_for(balance_by=["colour"]))


def test_values_listing(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db)
    out = subprocess.run([sys.executable, "-m", "preprocessing.split", "--db-path", cfg.db_path, "--dataset", "lmc1",
                          "--values", "cell_type"], capture_output=True, text=True,
                         env={"PYTHONPATH": str(C.ROOT / "src"), "LMC_ENV_FILE": "none", "PATH": ""})
    assert out.returncode == 0, out.stderr
    assert "HeLa" in out.stdout and "U2OS" in out.stdout and "MDCK" in out.stdout
