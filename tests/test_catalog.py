"""The catalog: view upgrades, the focus table, the train_pairs view."""
import shutil
import sqlite3

from catalog import db, focus
from tests.conftest import SHARPEST_102, TARGET_BEST


def rows(con, sql, *args):
    con.row_factory = sqlite3.Row
    return [dict(r) for r in con.execute(sql, args)]


def test_views_of_an_old_database_are_replaced(catalog_db, tmp_path):
    path = tmp_path / "old.db"
    shutil.copy(catalog_db, path)
    con = sqlite3.connect(path)                           # as an old version left it: other views, no hash
    con.execute("DROP VIEW train_pairs")
    con.execute("CREATE VIEW pairs AS SELECT 1 AS old")
    con.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    con.execute("DELETE FROM meta WHERE key = 'views_hash'")
    con.commit()
    con.close()
    con = db.connect(path)
    views = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'view'")}
    assert "train_pairs" in views and "pairs" not in views
    assert db.meta(con, "schema_version") == db.SCHEMA_VERSION
    con.close()


def test_focus_parse_cleans_values():
    text = "image_id\tNucleus_best_z\tBF_best_z\tDIC_best_z\tnZ\n7\t3.0\t\t9\t5\n8\t4\t1\t2\t5\n"
    parsed = {(r[1], r[2]): r[3:] for r in focus.clean(focus.parse(12, text))}
    assert parsed[(7, "Nucleus")] == (3, 5)               # '3.0' -> 3
    assert parsed[(7, "BF")] == (None, 5)                 # empty -> unknown
    assert parsed[(7, "DIC")] == (None, 5)                # 9 is outside a 5-slice stack -> unknown
    assert parsed[(8, "DIC")] == (2, 5)


def test_focus_placeholder_zeros_are_unknown():
    text = "image_id\tBF_best_z\tNucleus_best_z\tnZ\n1\t0\t2\t9\n2\t0\t0\t9\n3\t0.0\t4\t9\n"
    parsed = {(r[1], r[2]): r[3] for r in focus.clean(focus.parse(46, text))}
    assert [parsed[(i, "BF")] for i in (1, 2, 3)] == [None, None, None]   # every BF value 0: a placeholder
    assert parsed[(2, "Nucleus")] == 0                                     # a real 0 among other values


def test_focus_sync_fills_the_table_once(catalog_db, tmp_path):
    path = tmp_path / "c.db"
    shutil.copy(catalog_db, path)
    con = db.connect(path)
    n = focus.sync(con, log=lambda *_: None)
    assert n > 0 and focus.sync(con, log=lambda *_: (_ for _ in ()).throw(AssertionError("rebuilt"))) == n
    got = {(r["study_no"], r["set_no"], r["channel"]): r["best_z"] for r in rows(con, "SELECT * FROM focus")}
    assert got[(1, 0, "BF")] == 2 and got[(31, 101, "Nucleus")] == 3
    assert got[(4, 9, "BF")] is None                      # placeholder zeros
    con.close()


def test_train_pairs_picks_the_target_slice_at_best_focus(catalog_db, tmp_path):
    path = tmp_path / "c.db"
    shutil.copy(catalog_db, path)
    con = db.connect(path)
    focus.sync(con, log=lambda *_: None)
    lmc2 = rows(con, "SELECT * FROM train_pairs WHERE source_id = 'LMC_2026' AND study_no = 31 AND organelle = 'Nucleus'")
    by_fov = {}
    for r in lmc2:
        by_fov.setdefault(r["set_no"], set()).add(r["target_z"])
    assert by_fov == {100: {TARGET_BEST[100]}, 101: {TARGET_BEST[101]}, 102: {SHARPEST_102}}   # 102: sharpest
    r = next(r for r in lmc2 if r["set_no"] == 101 and r["z"] == 0)
    assert r["defocus_um"] == (0 - 3) * 0.25 and r["label"] == "h2b-gfp" and r["cell_line"] == "U2OS"
    lmc1 = rows(con, "SELECT * FROM train_pairs WHERE source_id = 'S-BIAD1047' AND study_no = 1 AND set_no = 0 "
                     "AND organelle = 'Nucleus'")
    tubulin = rows(con, "SELECT DISTINCT target_z FROM train_pairs WHERE organelle = 'Tubulin'")
    assert tubulin == [{"target_z": 4}]                   # no focus table entry: its sharpest slice
    assert len(lmc1) == 5 and all(r["target_z"] is None for r in lmc1)
    assert {r["label"] for r in lmc1} == {"hoechst"}       # 'Hoechst ' cleaned
    assert sorted(r["defocus_um"] for r in lmc1) == [(z - 1) * 0.5 for z in range(5)]
    con.close()


def test_catalog_view_has_focus_and_dz(catalog_db, tmp_path):
    path = tmp_path / "c.db"
    shutil.copy(catalog_db, path)
    con = db.connect(path)
    focus.sync(con, log=lambda *_: None)
    r = rows(con, "SELECT * FROM catalog WHERE rel_path LIKE '%Study_1/image_0_BF_z4%'")[0]
    assert (r["focus_z"], r["dz"]) == (2, 2)
    con.close()
