"""Best-focus z per channel and field of view, from the organisers' Study_XX_best_focus.tsv files.

The Light My Cells 2 share has Study_info_filenames_and_optimal_focus_V3.zip with one table per study:

    image_id  Nucleus_best_z  BF_best_z  Mitochondria_best_z  nZ        (columns and their order vary by study)

The scraper stores the text of these files in aux_content; sync() parses them into the focus table. The OME-XML
of the images has no focus information (file_meta.focus_z stays empty). Fields of view are numbered alike in LMC1
and LMC2, so the table serves both sources.

Cleaning:
  - values are written as 9, 9.0 or left empty; empty -> unknown
  - a channel whose best z is 0 in every field of view of a study whose stacks have several slices is a
    placeholder (studies 46 and 48, BF) -> unknown
  - a best z outside the stack (>= its number of slices) -> unknown

    python -m catalog.focus          # (re)build the focus table and print its coverage
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import defaultdict

from catalog.naming import channel_name

FILE = re.compile(r"Study_(\d+)_best_focus\.tsv$", re.IGNORECASE)
COLUMN = re.compile(r"^(.+)_best_z$", re.IGNORECASE)


def _number(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def parse(study_no, text):
    """[(study_no, set_no, channel, best_z, n_z)] of one best_focus.tsv, before the study-level cleaning."""
    rows = []
    for row in csv.DictReader(io.StringIO(text), delimiter="\t"):
        row = {(k or "").strip(): v for k, v in row.items()}
        set_no = _number(row.get("image_id"))
        if set_no is None:
            continue
        for key, value in row.items():
            if m := COLUMN.match(key):
                n_z = _number(row.get(f"{m[1]}_nZ")) or _number(row.get("nZ"))
                rows.append((study_no, set_no, channel_name(m[1]), _number(value), n_z))
    return rows


def clean(rows):
    """Unknown (None) for placeholder zeros and out-of-stack values; see the module docstring."""
    per_channel = defaultdict(list)
    for r in rows:
        per_channel[(r[0], r[2])].append(r)
    out = []
    for group in per_channel.values():
        given = [r for r in group if r[3] is not None]
        placeholder = (given and all(r[3] == 0 for r in given) and max((r[4] or 0) for r in group) > 1)
        for study_no, set_no, channel, best_z, n_z in group:
            if placeholder or (best_z is not None and (best_z < 0 or (n_z and best_z >= n_z))):
                best_z = None
            out.append((study_no, set_no, channel, best_z, n_z))
    return out


def sources(con):
    """(file_id, rel_path, text) of every best_focus.tsv the scraper stored."""
    return con.execute("""SELECT f.file_id, f.rel_path, a.content FROM aux_content a JOIN files f USING (file_id)
                          WHERE f.rel_path LIKE '%best_focus.tsv' ORDER BY f.file_id""").fetchall()


def sync(con, log=print, force=False):
    """Rebuild the focus table from the stored TSVs if they changed since the last time. Returns its row count."""
    found = [(fid, rel, text) for fid, rel, text in sources(con) if FILE.search(rel)]
    stamp = hashlib.sha256(json.dumps(found, ensure_ascii=False).encode()).hexdigest()
    have = con.execute("SELECT value FROM meta WHERE key = 'focus_source'").fetchone()
    if not force and have and have[0] == stamp:
        return con.execute("SELECT count(*) FROM focus").fetchone()[0]
    rows = []
    for _, rel, text in found:
        rows += parse(int(FILE.search(rel)[1]), text or "")
    rows = clean(rows)
    with con:
        con.execute("DELETE FROM focus")
        con.executemany("INSERT OR REPLACE INTO focus (study_no, set_no, channel, best_z, n_z) VALUES (?, ?, ?, ?, ?)",
                        rows)
        con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('focus_source', ?)", (stamp,))
    if found:
        studies = len({r[0] for r in rows})
        known = sum(r[3] is not None for r in rows)
        log(f"focus: {len(rows)} channel best-focus values ({known} known) for {studies} studies, from {len(found)} tables")
    return len(rows)


def coverage(con):
    """Per source: fields of view with a known best focus for their transmitted light / for any target."""
    return con.execute("""
        SELECT a.source_id, count(DISTINCT a.set_pk) AS fovs,
               count(DISTINCT CASE WHEN fo.channel IN ('BF', 'PC', 'DIC') AND fo.best_z IS NOT NULL THEN a.set_pk END) AS tl,
               count(DISTINCT CASE WHEN fo.channel NOT IN ('BF', 'PC', 'DIC') AND fo.best_z IS NOT NULL THEN a.set_pk END) AS fl
        FROM acquisition_sets a JOIN studies st ON st.study_pk = a.study_pk
        LEFT JOIN focus fo ON fo.study_no = st.study_no AND fo.set_no = a.set_no
        GROUP BY a.source_id""").fetchall()


if __name__ == "__main__":
    from catalog.db import connect
    con = connect()
    n = sync(con, force=True)
    if not n:
        print("no Study_XX_best_focus.tsv in the catalog yet: they come with the Light My Cells 2 share "
              "(python3 -m scraping.fetch_lmc2)")
    for r in coverage(con):
        print(f"  {r['source_id']}: {r['fovs']} fields of view, best focus known for the transmitted light of "
              f"{r['tl']} and for a fluorescence channel of {r['fl']}")
    con.close()
