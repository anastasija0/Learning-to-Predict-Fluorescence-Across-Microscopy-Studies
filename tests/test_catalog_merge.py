"""Merging catalogs (catalog/merge.py): catalogs filled on different machines, with overlapping files, become one."""
import os
import shutil
import sqlite3

import pytest

from catalog import db, focus, merge

SHIFT = 100_000


def quiet(*_):
    pass


def _copy(src, dst):
    shutil.copy(src, dst)
    return dst


def _exec(path, *sql):
    con = sqlite3.connect(path)
    for statement in sql:
        con.execute(statement)
    con.commit()
    con.close()


def _drop_files(path, where):
    """Delete the files matching `where` and what belongs to them."""
    ids = f"(SELECT file_id FROM files WHERE {where})"
    _exec(path, *[f"DELETE FROM {t} WHERE file_id IN {ids}" for t in merge.PER_FILE],
          f"DELETE FROM files WHERE {where}")


def _shift_ids(path, by=SHIFT):
    """Every id + by, as in a catalog filled in another order."""
    _exec(path,
          f"UPDATE files SET file_id = file_id + {by}, set_pk = set_pk + {by}, study_pk = study_pk + {by}",
          *[f"UPDATE {t} SET file_id = file_id + {by}" for t in merge.PER_FILE],
          f"UPDATE studies SET study_pk = study_pk + {by}",
          f"UPDATE acquisition_sets SET set_pk = set_pk + {by}, study_pk = study_pk + {by}")


def _ids(path):
    con = sqlite3.connect(path)
    ids = {(s, r): i for i, s, r in con.execute("SELECT file_id, source_id, rel_path FROM files")}
    con.close()
    return ids


def content(path):
    """What a catalog holds, without its ids: per file (source, path) its row, study, field of view, metadata,
    annotations and text; its studies, fields of view and sources."""
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row

    def without(row, *cols):
        return {k: row[k] for k in row.keys() if k not in cols}

    meta = {r["file_id"]: without(r, "file_id") for r in con.execute("SELECT * FROM file_meta")}
    aux = dict(con.execute("SELECT file_id, content FROM aux_content").fetchall())
    notes = {}
    for r in con.execute("SELECT file_id, kind, key, value FROM file_annotations ORDER BY rowid"):
        notes.setdefault(r[0], []).append(tuple(r)[1:])
    files = {(r["source_id"], r["rel_path"]): (without(r, "file_id", "set_pk", "study_pk"), meta.get(r["file_id"]),
                                               notes.get(r["file_id"], []), aux.get(r["file_id"]))
             for r in con.execute("""SELECT f.*, st.study_no, a.set_no FROM files f
                                     LEFT JOIN studies st ON st.study_pk = f.study_pk
                                     LEFT JOIN acquisition_sets a ON a.set_pk = f.set_pk""")}
    out = {"files": files,
           "sets": {tuple(r) for r in con.execute("""SELECT a.source_id, a.set_no, st.study_no, a.split
                                                     FROM acquisition_sets a
                                                     LEFT JOIN studies st ON st.study_pk = a.study_pk""")},
           "studies": {tuple(r) for r in con.execute("SELECT source_id, study_no, component_accno FROM studies")},
           "sources": {tuple(r) for r in con.execute("SELECT source_id, kind, base FROM sources")}}
    con.close()
    return out


def derived(path):
    """(focus rows, train_pairs rows) as training sees them."""
    con = db.connect(path)
    focus.sync(con, log=quiet)
    rows = ({tuple(r) for r in con.execute("SELECT * FROM focus")},
            con.execute("SELECT count(*) FROM train_pairs").fetchone()[0])
    con.close()
    return rows


def test_two_catalogs_with_overlapping_files_merge_into_the_whole(catalog_db, tmp_path):
    a = _copy(catalog_db, tmp_path / "a.db")              # LMC2 only, some of its inputs failed
    _drop_files(a, "source_id = 'S-BIAD1047'")
    _exec(a, "DELETE FROM acquisition_sets WHERE source_id = 'S-BIAD1047'",
          "DELETE FROM studies WHERE source_id = 'S-BIAD1047'", "DELETE FROM sources WHERE source_id = 'S-BIAD1047'")
    failed = "SELECT file_id FROM files WHERE source_id = 'LMC_2026' AND role = 'input' AND z_index = 0"
    _exec(a, f"DELETE FROM file_meta WHERE file_id IN ({failed})",
          f"DELETE FROM file_annotations WHERE file_id IN ({failed})",
          f"UPDATE files SET status = 'failed', attempts = 3, location = NULL, error = 'Permission denied' "
          f"WHERE file_id IN ({failed})")
    b = _copy(catalog_db, tmp_path / "b.db")              # everything but the LMC2 targets, in another order
    _drop_files(b, "source_id = 'LMC_2026' AND role = 'target'")
    _shift_ids(b)

    out = merge.merge([a, b], tmp_path / "merged.db", log=quiet)
    assert content(out) == content(catalog_db)            # b's copies of a's failed inputs, b's LMC1, a's targets
    kept = _ids(a)
    assert {k: v for k, v in _ids(out).items() if k in kept} == kept   # a's ids, also where b's copy was taken
    assert derived(out) == derived(_copy(catalog_db, tmp_path / "full.db"))
    assert not (tmp_path / "merged.db.merging").exists()


def test_the_first_catalog_wins_ties_and_keeps_its_ids(catalog_db, tmp_path):
    a = _copy(catalog_db, tmp_path / "a.db")
    b = _copy(catalog_db, tmp_path / "b.db")              # the same files elsewhere, other ids
    _shift_ids(b)
    _exec(b, "UPDATE files SET location = '/elsewhere/' || rel_path WHERE location IS NOT NULL",
          "UPDATE sources SET base = '/elsewhere'")
    ab = merge.merge([a, b], tmp_path / "ab.db", log=quiet)
    ba = merge.merge([b, a], tmp_path / "ba.db", log=quiet)
    assert content(ab) == content(a) and _ids(ab) == _ids(a)
    assert content(ba) == content(b) and _ids(ba) == _ids(b)


def _folders(catalog_db, tmp_path):
    """anstojan/data/lmc.db (LMC2 only) and gduric/data/lmc.db (LMC1 only, other ids), as on the server."""
    for user in ("anstojan", "gduric"):
        (tmp_path / user / "data").mkdir(parents=True)
    a = _copy(catalog_db, tmp_path / "anstojan/data/lmc.db")
    _drop_files(a, "source_id = 'S-BIAD1047'")
    b = _copy(catalog_db, tmp_path / "gduric/data/lmc.db")
    _drop_files(b, "source_id = 'LMC_2026'")
    _shift_ids(b)
    return a, b


def test_merging_into_an_input_folder_replaces_its_catalog_after_backing_up_both(catalog_db, tmp_path):
    a, b = _folders(catalog_db, tmp_path)
    before_a, before_b = content(a), content(b)
    b.chmod(0o666)                                        # shared with other accounts
    out = merge.merge([a.parent, b.parent], b.parent, log=quiet)      # --out a folder: its lmc.db
    assert out == b
    assert b.stat().st_mode & 0o7777 == 0o666             # still shared
    assert content(b) == content(catalog_db)
    assert {k: v for k, v in _ids(b).items() if k[0] == "LMC_2026"} == _ids(a)       # the first input's ids
    assert content(a) == before_a                         # the inputs are only read
    backups = sorted(b.parent.glob("lmc_backup_*.db"))
    assert [p.name.split("_", 3)[3] for p in backups] == ["anstojan-data.db", "gduric-data.db"]
    assert content(backups[0]) == before_a and content(backups[1]) == before_b
    assert sorted(p.name for p in b.parent.iterdir()) == sorted(["lmc.db"] + [p.name for p in backups])
    assert list(a.parent.iterdir()) == [a]                # nothing written next to the other input


def test_what_isnt_safe_to_replace_is_left_alone(catalog_db, tmp_path, monkeypatch):
    a, b = _folders(catalog_db, tmp_path)
    out = tmp_path / "notes.db"
    out.write_text("keep me")                             # not a catalog: not replaced
    with pytest.raises(SystemExit, match="can't read"):
        merge.merge([a, b], out, log=quiet)
    assert out.read_text() == "keep me" and not list(tmp_path.glob("lmc_backup_*"))
    (b.parent / "lmc.db-wal").write_bytes(b"x")           # a scraper has it open
    with pytest.raises(SystemExit, match="something has"):
        merge.merge([a, b], b.parent, log=quiet)
    (b.parent / "lmc.db-wal").unlink()
    with pytest.raises(SystemExit, match="given twice"):
        merge.merge([a.parent, a], tmp_path / "other.db", log=quiet)
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    with pytest.raises(SystemExit, match="pod"):
        merge.merge([a, b], tmp_path / "other.db", log=quiet)
    assert not (tmp_path / "other.db").exists()


def test_the_command_line(catalog_db, tmp_path):
    a, b = _folders(catalog_db, tmp_path)
    a.chmod(0o664)
    merge.main([str(a.parent), str(b.parent), "--out", str(tmp_path / "merged")])   # a new folder
    assert content(tmp_path / "merged" / "lmc.db") == content(catalog_db)
    assert (tmp_path / "merged" / "lmc.db").stat().st_mode & 0o7777 == 0o664        # as the first input
    assert len(list((tmp_path / "merged").glob("lmc_backup_*.db"))) == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_a_catalog_in_a_folder_without_write_access_is_read(catalog_db, tmp_path):
    folder = tmp_path / "theirs"
    folder.mkdir()
    a = _copy(catalog_db, folder / "lmc.db")
    a.chmod(0o444)
    folder.chmod(0o555)                                   # no -shm can be made next to it
    try:
        out = merge.merge([folder], tmp_path / "merged.db", log=quiet)
    finally:
        folder.chmod(0o755)
    assert content(out) == content(catalog_db)


def test_columns_and_tables_outside_the_schema_are_reported(catalog_db, tmp_path):
    a = _copy(catalog_db, tmp_path / "a.db")
    b = _copy(catalog_db, tmp_path / "b.db")
    _exec(b, "ALTER TABLE files ADD COLUMN note TEXT", "CREATE TABLE scratch (x)")
    said = []
    out = merge.merge([a, b], tmp_path / "merged.db", log=said.append)
    assert any("note" in s for s in said) and any("scratch" in s for s in said)
    assert content(out) == content(a)
