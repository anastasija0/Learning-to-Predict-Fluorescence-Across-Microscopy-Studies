"""Preprocessing rules: parsing, what they do to the pairs, and that their SQL can only read."""
import shutil
import sqlite3

import pytest

from preprocessing import pairs as P
from preprocessing import rules as R
from tests.conftest import MITO_FOVS
from tests.test_pairs import make_cfg, quiet


def test_parse_checks_rules():
    ok = R.parse([{"where": "label = 'dapi'", "fg_thresh": 0.1, "weight": 2, "drop_from": "train"}])
    assert ok[0].overrides == (("fg_thresh", 0.1),) and ok[0].weight == 2.0 and ok[0].drop_from == ("train",)
    for bad, msg in [([{"exclude": True}], "where"), ([{"where": "1", "colour": 3}], "unknown keys"),
                     ([{"where": "1", "drop_from": ["holdout"]}], "drop_from"), ([{"where": "1"}], "does nothing"),
                     ([{"where": "1", "augment": "no"}], "true or false"), ([{"where": "1", "weight": -1}], ">= 0"),
                     ({"where": "1"}, "list")]:
        with pytest.raises(SystemExit, match=msg):
            R.parse(bad)


def test_rules_act_on_the_pairs_they_match(tmp_path, catalog_db):
    rules = [
        {"name": "no DIC", "where": "modality = 'DIC'", "exclude": True},
        {"name": "dim labels", "where": "label = 'dapi'", "fg_thresh": 0.05, "norm_hi": 99.0},
        {"name": "far from focus", "where": "abs(defocus_um) > 0.6", "weight": 0.5},
        {"name": "and further", "where": "abs(defocus_um) > 1.2", "weight": 0.5, "augment": False},
        {"name": "contains nuclei", "where": "has_nucleus AND NOT has_mito", "drop_from": ["test"]},
    ]
    log = []
    pairs = P.find_pairs(make_cfg(tmp_path, catalog_db, rules=rules), log.append)
    assert not any(p.modality == "DIC" for p in pairs)                       # study 3 excluded
    dapi = next(p for p in pairs if p.label == "dapi")
    assert dict(dapi.overrides) == {"fg_thresh": 0.05, "norm_hi": 99.0}
    p99 = {p.key: p for p in P.find_pairs(make_cfg(tmp_path, catalog_db, norm_hi=99.0), quiet)}
    assert dapi.input_range == p99[dapi.key].input_range                    # the stored p1 / p99, not p99.8
    assert dapi.input_range != next(p for p in P.find_pairs(make_cfg(tmp_path, catalog_db), quiet)
                                    if p.key == dapi.key).input_range
    by_defocus = {round(p.defocus_um, 2): p for p in pairs if p.study == 1 and p.set_no == 0}
    assert by_defocus[0.5].weight == 1.0 and by_defocus[1.0].weight == 0.5 and by_defocus[1.5].weight == 0.25
    assert dict(by_defocus[1.5].overrides) == {"augment": False}
    assert all(p.drop_from == (() if p.set_no in MITO_FOVS else ("test",)) for p in pairs)   # FOVs with mito: kept
    assert all(p.weight == 1.0 for p in pairs if p.defocus_um is None)      # unknown (NULL) never matches
    assert any("rule 'no DIC'" in line and "excluded" in line for line in log)


def test_an_sql_error_names_its_rule(tmp_path, catalog_db):
    with pytest.raises(SystemExit, match="rule 'typo'.*no such column"):
        P.find_pairs(make_cfg(tmp_path, catalog_db, rules=[{"name": "typo", "where": "lable = 1", "weight": 2}]), quiet)


def test_rules_cannot_write(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, rules=[{"name": "sneaky", "where": "1); DELETE FROM files; --", "weight": 2}])
    with pytest.raises(SystemExit):
        P.find_pairs(cfg, quiet)
    con = sqlite3.connect(cfg.db_path)
    assert con.execute("SELECT count(*) FROM files").fetchone()[0] > 0
    con.close()


def test_rule_settings_reach_the_tile_index(tmp_path, catalog_db):
    from preprocessing import tiles
    shutil.copy(catalog_db, tmp_path / "c.db")
    plain = make_cfg(tmp_path, catalog_db, train_tile=64, train_stride=64, patch_size=32, num_workers=0,
                     cache_dir=str(tmp_path / "cache"))
    strict = make_cfg(tmp_path, catalog_db, train_tile=64, train_stride=64, patch_size=32, num_workers=0,
                      cache_dir=str(tmp_path / "cache"),
                      rules=[{"where": "study_no = 1", "fg_thresh": 0.99, "min_fg": 0.9}])
    p1 = [p for p in P.find_pairs(plain, quiet) if p.study == 1][:1]
    p2 = [p for p in P.find_pairs(strict, quiet) if p.study == 1][:1]
    assert tiles.tile_key(p1[0], plain) != tiles.tile_key(p2[0], strict)
    i1, i2 = tiles.build_tile_index(p1, plain, quiet), tiles.build_tile_index(p2, strict, quiet)
    assert tiles.keep_with_tiles(p1, i1, plain, quiet) and not tiles.keep_with_tiles(p2, i2, strict, quiet)
