from scraping.archive.listing import study_url, walk
from catalog.naming import parse
from scraping.config import ACCESSION


def study_pk(con, source_id, study_no):
    con.execute("INSERT OR IGNORE INTO studies (source_id, study_no) VALUES (?, ?)", (source_id, study_no))
    return con.execute("SELECT study_pk FROM studies WHERE source_id = ? AND study_no = ?",
                       (source_id, study_no)).fetchone()[0]


def set_pk(con, source_id, set_no, study):
    con.execute("INSERT OR IGNORE INTO acquisition_sets (source_id, set_no, study_pk) VALUES (?, ?, ?)",
                (source_id, set_no, study))
    row = con.execute("SELECT set_pk, study_pk FROM acquisition_sets WHERE source_id = ? AND set_no = ?",
                      (source_id, set_no)).fetchone()
    if row[1] != study:
        raise ValueError(f"{source_id}: field {set_no} occurs in multiple studies")
    return row[0]


def index(con, accession=ACCESSION):
    root = study_url(accession)
    print("study root:", root)
    con.execute("INSERT OR IGNORE INTO sources (source_id, kind, base) VALUES (?, 'bia', ?)", (accession, root))
    new = 0
    for rel_path in walk(root, root):
        info = parse(rel_path)
        study = study_pk(con, accession, info["study"]) if info["study"] is not None else None
        fov = set_pk(con, accession, info["image"], study) if info["image"] is not None else None
        cursor = con.execute(
            """INSERT OR IGNORE INTO files (source_id, rel_path, set_pk, study_pk, role, modality,
                                            organelle, target_kind, z_index, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
            (accession, rel_path, fov, study, info["role"], info["modality"], info["organelle"],
             "best_focus" if info["role"] == "target" else None, info["z"]))
        new += cursor.rowcount                    # 0 if the file was already there
    con.commit()
    return new
