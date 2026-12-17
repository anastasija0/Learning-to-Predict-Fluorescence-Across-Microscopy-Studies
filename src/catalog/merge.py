"""Merging catalogs: several lmc.db files (other machines, other folders) into one catalog. Run it on the server.

    python3 -m catalog.merge --out /mnt/lib/scratch/gduric/data \
        /mnt/lib/scratch/anstojan/data /mnt/lib/scratch/gduric/data

Each input is an lmc.db file or a folder holding one. --out says where the merged catalog goes: a folder (it becomes
<folder>/lmc.db; a new one is made) or a file ending in .db.

  backups    Before anything changes, every input, and the catalog at --out if there is one, is copied into the
             --out folder as lmc_backup_<time>_<where it was>.db (SQLite's backup: a consistent copy even while
             something writes to it). The merge reads those copies; the inputs themselves are only read once.
  replacing  The merged catalog is written as <out>.merging and renamed to --out once complete, so a merge that
             fails leaves --out as it was. A catalog already at --out (one of the inputs, too) is replaced: its
             backup is next to it.
  files      A file (source, path) listed in several inputs is kept once: the copy that got furthest
             (done > extracted > pending > failed, then the one with metadata), ties going to the input given first.
             Its metadata, annotations and text content come with it (where it has none, the other copy's stay).
  ids        The first input keeps its ids (file_id, set_pk, study_pk, section_pk), so what was built from it (the
             LMDB store records file ids) still matches it. Rows the other inputs add get new ids.
  the rest   Sources, studies, fields of view and submissions come from the first input that has them, their empty
             fields filled from the later ones. So a source's folder (sources.base) is the first input's.
  derived    The focus table is rebuilt from the merged best-focus tables and the views are recreated.

Stop the scrapers that write to the inputs first: what they write after the backups isn't in the merged catalog, and
a catalog at --out that something has open (its -wal / -shm files exist) isn't replaced. It refuses to run in a pod:
SQLite's WAL index can't be shared between machines, so merge where the catalogs are written.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

from catalog import db as catalog_db
from catalog import focus

NAME = "lmc.db"
STATUSES = ("done", "extracted", "pending", "failed")
DERIVED_META = ("schema_version", "views_hash", "focus_source")    # recomputed in the merged catalog
TABLES = ("meta", "sources", "studies", "acquisition_sets", "files", "file_meta", "file_annotations", "aux_content",
          "submissions", "sections", "focus")
PER_FILE = ("file_meta", "aux_content", "file_annotations")
FILE_FKS = {"study_pk": "studies", "set_pk": "acquisition_sets"}


def catalog_path(arg):
    """The catalog file of an argument: the file itself, or <folder>/lmc.db."""
    p = Path(arg).expanduser()
    if p.is_dir():
        p = p / NAME
    if not p.is_file():
        raise SystemExit(f"{arg}: no catalog there (an {NAME} file, or a folder holding one)")
    return p.resolve()


def _sidecar(path, suffix):
    return path.with_name(path.name + suffix)


def _size(path):
    return path.stat().st_size if path.exists() else 0


def _remove(path):
    for suffix in ("", "-wal", "-shm", "-journal"):
        _sidecar(path, suffix).unlink(missing_ok=True)


def same_access(path, like, log):
    """Give `path` the group and permissions of `like`. The catalog it replaces, or the first input, may be shared
    with other accounts: a file made with this account's defaults could lock them out."""
    try:
        st = like.stat()
        if path.stat().st_gid != st.st_gid:
            os.chown(path, -1, st.st_gid)                 # first: a chown can clear mode bits
        os.chmod(path, st.st_mode & 0o7777)
    except OSError as e:
        log(f"couldn't give the merged catalog the group and permissions of {like} ({e.strerror}): check both "
            f"with ls -l")


def open_catalog(path):
    """A connection that only reads a catalog. Where we may write, it is opened normally (with query_only): SQLite
    then removes the -wal / -shm files it made when it closes, which a read-only connection can't. Else read-only;
    without write access to its folder SQLite can't make the WAL index (-shm) a reader needs, so then it is opened
    as immutable, if its -wal holds nothing."""
    uri = path.as_uri()
    waiting = _size(_sidecar(path, "-wal")) > 0
    writable = os.access(path, os.W_OK) and os.access(path.parent, os.W_OK)
    error = None
    for params in (["?mode=rw"] if writable else []) + ["?mode=ro"] + ([] if waiting else ["?mode=ro&immutable=1"]):
        con = None
        try:
            con = sqlite3.connect(uri + params, uri=True)
            con.execute("PRAGMA query_only = ON")
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        except sqlite3.DatabaseError as e:
            error = e
            if con is not None:
                con.close()
            continue
        if "files" not in tables:
            con.close()
            raise SystemExit(f"{path} isn't a catalog (no files table)")
        return con
    hint = (" Its -wal file holds writes not yet in the main file: have its owner stop what writes to it (closing "
            "the last connection folds the -wal in), or copy lmc.db, lmc.db-wal and lmc.db-shm together into a folder "
            "you can write to and merge that copy") if waiting else ""
    raise SystemExit(f"can't read {path}: {error}.{hint}")


def backup(path, dst, log=print):
    """A consistent copy of the catalog at `path` in `dst` (no WAL, so it is one self-contained file)."""
    src = open_catalog(path)
    try:
        con = sqlite3.connect(dst)
        try:
            src.backup(con)
            con.execute("PRAGMA journal_mode = DELETE")
            check = con.execute("PRAGMA quick_check").fetchone()[0]
            if check != "ok":
                raise SystemExit(f"the backup {dst} of {path} failed SQLite's check: {check}")
            n = con.execute("SELECT count(*) FROM files").fetchone()[0]
        finally:
            con.close()
    except BaseException:
        _remove(dst)
        raise
    finally:
        src.close()
    log(f"  backup of {path}: {dst.name} ({n:,} files, {_size(dst) / 2 ** 30:.2f} GiB)")
    return dst


def labels(paths):
    """Short distinct names of catalogs for their backups: their folders below the folder all of them share."""
    top = Path(os.path.commonpath([str(p.parent) for p in paths])) if len(paths) > 1 else None
    names = []
    for p in paths:
        parts = list(p.parent.relative_to(top).parts) if top else []
        parts = (parts or [p.parent.name]) + ([p.stem] if p.name != NAME else [])
        name = "".join(c if c.isalnum() or c in "._-" else "_" for c in "-".join(parts)) or "catalog"
        while name in names:
            name += "_"
        names.append(name)
    return names


def in_pod():
    return bool(os.environ.get("KUBERNETES_SERVICE_HOST"))


def rank(t, schema):
    """How far a file row got, higher is further: its status, then whether its metadata is there."""
    return (f"(CASE {t}.status WHEN 'done' THEN 6 WHEN 'extracted' THEN 4 WHEN 'pending' THEN 2 ELSE 0 END"
            f" + EXISTS (SELECT 1 FROM {schema}.file_meta x WHERE x.file_id = {t}.file_id))")


def _names(cols):
    return ", ".join(f'"{c}"' for c in cols)


class Merger:
    """Adds catalogs, one after the other, to the catalog open on `con` (attached as `src` while it is added)."""

    def __init__(self, con, log=print):
        self.con, self.log = con, log

    def q(self, sql, args=()):
        return self.con.execute(sql, args)

    def count(self, sql):
        return self.q(sql).fetchone()[0] or 0

    def common(self, table, skip=()):
        """The columns of a table both catalogs have (what isn't in this repository's schema is reported)."""
        mine = [r[1] for r in self.q(f'PRAGMA main.table_info("{table}")')]
        theirs = {r[1] for r in self.q(f'PRAGMA src.table_info("{table}")')}
        lost = sorted(theirs - set(mine))
        if lost:
            self.log(f"  {table}: column{'s' if len(lost) > 1 else ''} {', '.join(lost)} not in this repository's "
                     f"schema, not copied")
        return [c for c in mine if c in theirs and c not in skip]

    def status_counts(self, schema):
        return {(s, st): n for s, st, n in
                self.q(f"SELECT source_id, status, count(*) FROM {schema}.files GROUP BY 1, 2")}

    # ------------------------------------------------------------------------ an input
    def attach(self, path):
        """Attach a catalog (a backup made by this merge) as `src`, read-only; returns its tables."""
        self.q("ATTACH DATABASE ? AS src", (path.as_uri() + "?mode=ro",))
        tables = {r[0] for r in self.q("SELECT name FROM src.sqlite_master WHERE type = 'table'")}
        if "files" not in tables:
            self.q("DETACH DATABASE src")
            raise SystemExit(f"{path} isn't a catalog (no files table)")
        return tables

    def add(self, path, first):
        """Add the catalog at `path`. Returns its file counts per (source, status) and what it added."""
        tables = self.attach(path)
        unknown = sorted(t for t in tables - set(TABLES) if not t.startswith("sqlite_"))
        if unknown:
            self.log(f"  tables not in this repository's schema, not copied: {', '.join(unknown)}")
        self.q("BEGIN")                                   # also one snapshot of the input
        counts = self.status_counts("src")
        added = self._copy(tables) if first else self._merge(tables)
        conflict = self.q("""SELECT a.source_id, a.set_no FROM main.files f JOIN main.acquisition_sets a USING(set_pk)
                             WHERE f.study_pk IS NOT a.study_pk LIMIT 1""").fetchone()
        if conflict:
            raise ValueError(f"{conflict[0]}: field {conflict[1]} occurs in multiple studies")
        self.q("UPDATE main.files SET modality='PC' WHERE upper(modality)='PHASE'")
        self.q("COMMIT")
        for t in ("pick", "map_studies", "map_acquisition_sets"):
            self.q(f"DROP TABLE IF EXISTS temp.{t}")
        self.q("DETACH DATABASE src")
        return counts, added

    def _copy(self, tables):
        """The first input, as it is (its ids included)."""
        for table in TABLES:
            if table not in tables:
                continue
            cols = _names(self.common(table))
            where = f" WHERE key NOT IN ({', '.join('?' * len(DERIVED_META))})" if table == "meta" else ""
            self.q(f"INSERT OR IGNORE INTO main.{table} ({cols}) SELECT {cols} FROM src.{table}{where} ORDER BY rowid",
                   DERIVED_META if where else ())
        return {"files": self.count("SELECT count(*) FROM src.files"),
                "studies": self.count("SELECT count(*) FROM main.studies"),
                "sets": self.count("SELECT count(*) FROM main.acquisition_sets")}

    def _merge(self, tables):
        """A later input: what the catalog doesn't have yet, and the files it got further with."""
        for t in ("studies", "acquisition_sets"):
            self.q(f"CREATE TEMP TABLE map_{t} (old INTEGER PRIMARY KEY, new INTEGER)")
        added = {}
        if "sources" in tables:
            for sid, mine, theirs in self.q("""SELECT s.source_id, m.base, s.base FROM src.sources s
                                               JOIN main.sources m USING (source_id) WHERE m.base IS NOT s.base"""):
                self.log(f"  source {sid}: folder kept from an earlier input: {mine} (this one has {theirs})")
            self._insert_or_ignore("sources")
        if "studies" in tables:
            added["studies"] = self._keyed("studies", "study_pk", ("source_id", "study_no"), {})
        if "acquisition_sets" in tables:
            conflict = self.q("""SELECT s.source_id, s.set_no FROM src.acquisition_sets s
                                 JOIN main.acquisition_sets m USING (source_id, set_no)
                                 LEFT JOIN map_studies t ON t.old = s.study_pk
                                 WHERE m.study_pk IS NOT t.new LIMIT 1""").fetchone()
            if conflict:
                raise ValueError(f"{conflict[0]}: field {conflict[1]} occurs in multiple studies")
            n = self.count("""SELECT count(*) FROM src.acquisition_sets s JOIN main.acquisition_sets m
                              USING (source_id, set_no) WHERE s.split IS NOT NULL AND m.split IS NOT NULL
                              AND s.split != m.split""")
            if n:
                self.log(f"  {n} fields of view are in another split set than in an earlier input: kept the earlier")
            added["sets"] = self._keyed("acquisition_sets", "set_pk", ("source_id", "set_no"),
                                        {"study_pk": "studies"})
        added.update(self._files(tables))
        for t in ("submissions", "focus"):
            if t in tables:
                self._insert_or_ignore(t)
        if "sections" in tables:
            self._sections()
        if "meta" in tables:
            self._insert_or_ignore("meta", f"key NOT IN ({', '.join(repr(k) for k in DERIVED_META)})")
        return added

    # ------------------------------------------------------------------------ tables
    def _insert_or_ignore(self, table, where=None):
        cols = _names(self.common(table))
        self.q(f"INSERT OR IGNORE INTO main.{table} ({cols}) SELECT {cols} FROM src.{table}"
               f"{f' WHERE {where}' if where else ''} ORDER BY rowid")

    def _mapped(self, cols, fks):
        """SELECT expressions of src columns (as `s`), the foreign keys translated to this catalog's ids."""
        exprs, joins = [], []
        for c in cols:
            if c in fks:
                joins.append(f"LEFT JOIN temp.map_{fks[c]} k_{c} ON k_{c}.old = s.\"{c}\"")
                exprs.append(f"k_{c}.new")
            else:
                exprs.append(f's."{c}"')
        return exprs, " ".join(joins)

    def _keyed(self, table, pk, keys, fks):
        """Rows of src.table whose natural key is new added (new ids), empty fields of the others filled;
        temp.map_<table> maps src ids to ids here. Returns how many were added."""
        cols = self.common(table, skip=(pk,))
        exprs, join = self._mapped(cols, fks)
        on = " AND ".join(f'm."{k}" = s."{k}"' for k in keys)
        before = self.count(f"SELECT count(*) FROM main.{table}")
        self.q(f"""INSERT INTO main.{table} ({_names(cols)}) SELECT {', '.join(exprs)} FROM src.{table} s {join}
                   WHERE NOT EXISTS (SELECT 1 FROM main.{table} m WHERE {on}) ORDER BY s."{pk}" """)
        fill = [c for c in cols if c not in keys]
        if fill:
            select = ", ".join(f'{e} AS "{c}"' for c, e in zip(cols, exprs))
            self.q(f"""UPDATE main.{table} AS m SET {', '.join(f'"{c}" = coalesce(m."{c}", x."{c}")' for c in fill)}
                       FROM (SELECT {select} FROM src.{table} s {join}) AS x
                       WHERE {' AND '.join(f'm."{k}" = x."{k}"' for k in keys)}""")
        self.q(f"""INSERT INTO temp.map_{table} (old, new) SELECT s."{pk}", m."{pk}" FROM src.{table} s
                   JOIN main.{table} m ON {on}""")
        return self.count(f"SELECT count(*) FROM main.{table}") - before

    def _files(self, tables):
        """Each file of src: added if new here, replacing the row here if src's copy got further, else left out."""
        cols = self.common("files", skip=("file_id",))
        exprs, join = self._mapped(cols, FILE_FKS)
        self.q("CREATE TEMP TABLE pick (old INTEGER PRIMARY KEY, new INTEGER, existed INTEGER, take INTEGER)")
        self.q(f"""INSERT INTO temp.pick (old, new, existed, take)
                   SELECT s.file_id, m.file_id, m.file_id IS NOT NULL,
                          m.file_id IS NULL OR {rank('s', 'src')} > {rank('m', 'main')}
                   FROM src.files s LEFT JOIN main.files m ON m.source_id = s.source_id AND m.rel_path = s.rel_path""")
        new, better, kept = (v or 0 for v in self.q("""SELECT sum(NOT existed), sum(existed AND take),
                                                       sum(existed AND NOT take) FROM temp.pick""").fetchone())
        self.q(f"""INSERT INTO main.files ({_names(cols)}) SELECT {', '.join(exprs)}
                   FROM src.files s JOIN temp.pick p ON p.old = s.file_id {join}
                   WHERE NOT p.existed ORDER BY s.file_id""")
        self.q("""UPDATE temp.pick AS p SET new = m.file_id
                  FROM src.files s JOIN main.files m ON m.source_id = s.source_id AND m.rel_path = s.rel_path
                  WHERE s.file_id = p.old AND NOT p.existed""")
        select = ", ".join(f'{e} AS "{c}"' for c, e in zip(cols, exprs))
        self.q(f"""UPDATE main.files AS m SET {', '.join(f'"{c}" = x."{c}"' for c in cols)}
                   FROM (SELECT p.new AS fid, {select} FROM src.files s JOIN temp.pick p ON p.old = s.file_id {join}
                         WHERE p.existed AND p.take) AS x
                   WHERE m.file_id = x.fid""")
        for table in PER_FILE:                            # what belongs to a file comes with the copy taken
            if table not in tables:
                continue
            names = _names(self.common(table, skip=("file_id",)))
            values = ", ".join(f"f.{c}" for c in names.split(", "))
            if table == "file_annotations":               # no key: the copy's annotations replace the others
                self.q("""DELETE FROM main.file_annotations WHERE file_id IN (
                              SELECT p.new FROM temp.pick p WHERE p.existed AND p.take
                              AND EXISTS (SELECT 1 FROM src.file_annotations f WHERE f.file_id = p.old))""")
                self.q(f"""INSERT INTO main.file_annotations (file_id, {names}) SELECT p.new, {values}
                           FROM src.file_annotations f JOIN temp.pick p ON p.old = f.file_id
                           WHERE p.take ORDER BY f.rowid""")
            else:
                self.q(f"""INSERT OR REPLACE INTO main.{table} (file_id, {names}) SELECT p.new, {values}
                           FROM src.{table} f JOIN temp.pick p ON p.old = f.file_id
                           WHERE p.take ORDER BY f.file_id""")
        return {"files": new + better + kept, "new": new, "better": better, "kept": kept}

    def _sections(self):
        """The section tree of each source that has none here yet, its ids shifted past the ones here."""
        cols = self.common("sections")
        shift = self.count("SELECT max(section_pk) FROM main.sections")
        exprs = [f's."{c}" + {shift}' if c in ("section_pk", "parent_pk") else f's."{c}"' for c in cols]
        self.q(f"""INSERT INTO main.sections ({_names(cols)}) SELECT {', '.join(exprs)} FROM src.sections s
                   WHERE s.source_id NOT IN (SELECT source_id FROM main.sections) ORDER BY s.section_pk""")


# ============================================================================ the merge
def counts_table(rows):
    """Lines of a files-per-status table: rows are (label, {(source, status): n})."""
    lines = [f"{'catalog':<9}{'source':<13}" + "".join(f"{s:>11}" for s in STATUSES) + f"{'total':>11}"]
    for label, counts in rows:
        for source in sorted({s for s, _ in counts}):
            n = [counts.get((source, st), 0) for st in STATUSES]
            lines.append(f"{label:<9}{source:<13}" + "".join(f"{v:>11,}" for v in n) + f"{sum(n):>11,}")
    return lines


def merge(inputs, out, log=print):
    """Merge the catalogs `inputs` (files or folders holding lmc.db; the first wins ties) into `out` (a folder, for
    <folder>/lmc.db, or a file), after backing up the inputs and the catalog at `out` into out's folder."""
    if in_pod():
        raise SystemExit("this is a pod: merge the catalogs on the server, where they are written (SQLite can't "
                         "share a catalog between machines)")
    if sqlite3.sqlite_version_info < (3, 33, 0):
        raise SystemExit(f"SQLite {sqlite3.sqlite_version} can't merge catalogs: it needs 3.33 or later")
    paths = [catalog_path(p) for p in inputs]
    if len(set(paths)) < len(paths):
        raise SystemExit("the same catalog is given twice")
    out = Path(out).expanduser()
    out = (out / NAME if out.is_dir() or (not out.exists() and not out.suffix) else out).resolve()
    folder = out.parent
    folder.mkdir(parents=True, exist_ok=True)
    busy(out)
    keep = paths + ([out] if out.exists() and out not in paths else [])    # backed up before anything changes
    need = sum(_size(p) + _size(_sidecar(p, "-wal")) for p in keep) + sum(_size(p) for p in paths)
    free = shutil.disk_usage(folder).free
    if free < 1.1 * need:
        raise SystemExit(f"{folder}: {free / 2 ** 30:.1f} GiB free, the backups and the merged catalog may need up "
                         f"to {need / 2 ** 30:.1f} GiB")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log(f"backups into {folder}:")
    copies = []
    try:
        for path, name in zip(keep, labels(keep)):
            dst, n = folder / f"lmc_backup_{stamp}_{name}.db", 1
            while dst.exists():                           # another merge in the same second
                n += 1
                dst = folder / f"lmc_backup_{stamp}_{name}-{n}.db"
            copies.append(backup(path, dst, log))
    except BaseException:                                 # nothing changed: these copies aren't needed
        for c in copies:
            _remove(c)
        raise

    tmp = _sidecar(out, ".merging")
    _remove(tmp)                                          # left by a merge that was killed
    rows = []
    try:
        con = sqlite3.connect(tmp.as_uri(), uri=True, isolation_level=None)
        try:
            con.executescript(catalog_db.SCHEMA.read_text())
            con.execute("PRAGMA main.journal_mode = OFF")  # a new file: nothing to roll back to, it's deleted on error
            con.execute("PRAGMA main.synchronous = OFF")
            con.execute("PRAGMA cache_size = -262144")
            merger = Merger(con, log)
            for i, (path, copy) in enumerate(zip(paths, copies), 1):
                log(f"{i}/{len(paths)} {path} (from {copy.name})")
                counts, a = merger.add(copy, first=i == 1)
                rows.append((str(i), counts))
                if i == 1:
                    log(f"  copied: {a['files']:,} files, {a['studies']} studies, {a['sets']:,} fields of view "
                        f"(its ids kept)")
                else:
                    log(f"  {a['files']:,} files: {a['new']:,} new, {a['better']:,} replace a copy that got less far, "
                        f"{a['kept']:,} already there; {a.get('studies', 0)} new studies, "
                        f"{a.get('sets', 0):,} new fields of view")
            con.execute("PRAGMA main.journal_mode = WAL")
        finally:
            con.close()
        con = catalog_db.connect(tmp)                     # the views
        try:
            focus.sync(con, lambda msg: log(f"  {msg}"), force=True)
            check = con.execute("PRAGMA quick_check").fetchone()[0]
            if check != "ok":
                raise SystemExit(f"the merged catalog failed SQLite's check: {check}")
            orphans = {}
            for table, *_ in con.execute("PRAGMA foreign_key_check"):
                orphans[table] = orphans.get(table, 0) + 1
            if orphans:
                log("  rows referring to a row no input has (as in the inputs): "
                    + ", ".join(f"{t} {n:,}" for t, n in sorted(orphans.items())))
            rows.append(("merged", Merger(con).status_counts("main")))
        finally:
            con.close()
        for suffix in ("-wal", "-shm"):                   # closing the last connection folds the WAL in
            if _sidecar(tmp, suffix).exists():
                raise SystemExit(f"{_sidecar(tmp, suffix)} is still there: something else has the merged catalog open")
    except BaseException:
        _remove(tmp)
        raise
    same_access(tmp, out if out.exists() else paths[0], log)
    try:
        busy(out)                                         # opened while we merged: keep the result aside
    except SystemExit as e:
        aside = folder / f"lmc_merged_{stamp}.db"
        tmp.replace(aside)
        raise SystemExit(f"{e} The merged catalog is in {aside}: move it to {out} once nothing has that open") from None
    tmp.replace(out)

    log("files per status:")
    for line in counts_table(rows):
        log("  " + line)
    if out in keep:
        log(f"the catalog that was at {out} is backed up as {copies[keep.index(out)].name} next to it "
            f"(to go back: mv {copies[keep.index(out)]} {out})")
    log(f"merged catalog: {out}  (use it with LMC_DB_PATH={out})")
    return out


def busy(path):
    """Stop if something has the catalog at `path` open (its -wal / -shm exist): replacing it would break that."""
    for suffix in ("-wal", "-shm"):
        if _sidecar(path, suffix).exists():
            raise SystemExit(f"{_sidecar(path, suffix)} exists: something has {path} open (a scraper?). Stop it, "
                             f"then run the merge again.")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m catalog.merge", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n\n".join(__doc__.split("\n\n")[1:]))
    p.add_argument("inputs", nargs="+", help="catalogs: lmc.db files, or folders holding one. The first wins ties "
                                              "and keeps its ids")
    p.add_argument("--out", required=True, help="where the merged catalog goes: a folder (it becomes <folder>/lmc.db) "
                                                "or a file ending in .db. The backups go into the same folder")
    args = p.parse_args(argv)
    merge(args.inputs, args.out)


if __name__ == "__main__":
    main()
