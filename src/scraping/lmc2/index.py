from catalog import focus
from scraping.archive.index import set_pk, study_pk
from catalog.naming import parse
from scraping.config import LMC2_SOURCE
from scraping.lmc2 import zips
from scraping.pipeline import rows
from scraping.pipeline.log import say

BATCH = 1000                                  # rows per transaction


def register(con, folder, source_id=LMC2_SOURCE):
    # a local source: base is the folder the zips are kept in, which is where the pipeline reads them from
    base = str(folder)
    row = con.execute("SELECT kind, base FROM sources WHERE source_id = ?", (source_id,)).fetchone()
    if row is None:
        con.execute("INSERT INTO sources (source_id, kind, base) VALUES (?, 'local', ?)", (source_id, base))
    elif row["kind"] != "local":
        raise SystemExit(f"source {source_id} is already in the database as kind {row['kind']!r}, not 'local'")
    elif row["base"] != base:
        say("index", f"{source_id}: zips folder changed from {row['base']} to {base}")
        con.execute("UPDATE sources SET base = ? WHERE source_id = ?", (base, source_id))
    con.commit()


def index(con, folder, name, source_id=LMC2_SOURCE):
    if name.lower().endswith(".zip"):
        rel_paths = [f"{name}/{member}" for member in zips.members(folder, name)]   # from its manifest if deleted
    else:
        rel_paths = [name]
    new = 0
    for start in range(0, len(rel_paths), BATCH):     # short transactions: the workers write to the database too
        with con:
            for rel_path in rel_paths[start:start + BATCH]:
                info = parse(rel_path)
                study = study_pk(con, source_id, info["study"]) if info["study"] is not None else None
                fov = set_pk(con, source_id, info["image"], study) if info["image"] is not None else None
                cursor = con.execute(
                    """INSERT OR IGNORE INTO files (source_id, rel_path, set_pk, study_pk, role, modality,
                                                    organelle, target_kind, z_index, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
                    (source_id, rel_path, fov, study, info["role"], info["modality"], info["organelle"],
                     # a target without z is LMC1's best-focus image; LMC2's targets are z-stacks, one row per slice
                     "best_focus" if info["role"] == "target" and info["z"] is None else None, info["z"]))
                new += cursor.rowcount
    return new, len(rel_paths)


def add(folder, name):
    # called by the download threads once `name` is complete, each with its own connection
    con = rows.open_db()
    try:
        new, files = index(con, folder, name)
    finally:
        con.close()
    say("index", f"{name}: {files} files, {new} new in the database")


def sync_focus():
    # the organisers' Study_XX_best_focus.tsv files come with the LMC2 share: parse them into the focus table
    con = rows.open_db()
    try:
        focus.sync(con, log=lambda msg: say("focus", msg))
    finally:
        con.close()
