from catalog.db import connect
from scraping.config import MAX_ATTEMPTS


def open_db():
    con = connect()
    con.execute("PRAGMA busy_timeout = 30000")    # wait for another worker's write instead of failing
    # WAL: a commit no longer waits for the disk (slow on network storage). A crashed process loses nothing; a
    # crashed machine can lose the last commits, and a rerun redoes those files (from what is unzipped already)
    con.execute("PRAGMA synchronous = NORMAL")
    return con


def source_ids(con):
    return [row["source_id"] for row in con.execute("SELECT source_id FROM sources")]


def find(con, source_id, rel_path):
    return con.execute("SELECT file_id, source_id, rel_path, status FROM files WHERE source_id = ? AND rel_path = ?",
                       (source_id, rel_path)).fetchone()


def status(con, file_id):
    return con.execute("SELECT status FROM files WHERE file_id = ?", (file_id,)).fetchone()[0]


def of_sources(sources):
    # SQL condition and parameters keeping only the files of these sources (all of them when None)
    if not sources:
        return "1", []
    return f"f.source_id IN ({', '.join('?' * len(sources))})", list(sources)


def to_do(con, studies=None, max_attempts=MAX_ATTEMPTS, sources=None):
    where, params = of_sources(sources)
    todo = con.execute(f"""SELECT f.file_id, f.source_id, f.rel_path, f.status, s.kind, s.base, st.study_no
                           FROM files f
                           JOIN sources s ON s.source_id = f.source_id
                           LEFT JOIN studies st ON st.study_pk = f.study_pk
                           WHERE (f.status = 'pending' OR (f.status = 'failed' AND f.attempts < ?)) AND {where}
                           ORDER BY f.status = 'failed', f.file_id""", (max_attempts, *params)).fetchall()
    return [t for t in todo if t["study_no"] in studies] if studies else todo


def totals(con, max_attempts=MAX_ATTEMPTS, sources=None):
    where, params = of_sources(sources)
    return con.execute(f"""SELECT count(*) AS total,
                                  coalesce(sum(status = 'done'), 0) AS done,
                                  coalesce(sum(status = 'failed'), 0) AS failed,
                                  coalesce(sum(status = 'pending' OR (status = 'failed' AND attempts < ?)), 0) AS to_do
                           FROM files f WHERE {where}""", (max_attempts, *params)).fetchone()


def extracted(con, sources=None):
    where, params = of_sources(sources)
    return con.execute(f"SELECT file_id, source_id, rel_path FROM files f WHERE status = 'extracted' AND {where}",
                       params).fetchall()


def studies_to_do(con, studies=None, max_attempts=MAX_ATTEMPTS, sources=None):
    where, params = of_sources(sources)
    todo = con.execute(f"""SELECT f.study_pk, st.study_no, count(*) AS n
                           FROM files f LEFT JOIN studies st USING (study_pk)
                           WHERE (f.status = 'pending' OR (f.status = 'failed' AND f.attempts < ?)) AND {where}
                           GROUP BY f.study_pk
                           ORDER BY n DESC""", (max_attempts, *params)).fetchall()      # largest studies first
    return [t for t in todo if t["study_no"] in studies] if studies else todo


def mark_extracted(con, file_id, size, checksum):
    con.execute("""UPDATE files SET status = 'extracted', attempts = attempts + 1, error = NULL,
                   size_bytes = ?, sha256 = ?, updated_at = datetime('now') WHERE file_id = ?""",
                (size, checksum, file_id))


def mark_kept(con, file_id, size, checksum, location):
    # a file kept where it is (LMC2), read: done at once, in the transaction that records its metadata
    con.execute("""UPDATE files SET status = 'done', attempts = attempts + 1, error = NULL, size_bytes = ?,
                   sha256 = ?, location = ?, updated_at = datetime('now') WHERE file_id = ?""",
                (size, checksum, location, file_id))


def mark_failed(con, file_id, error):
    con.execute("""UPDATE files SET status = 'failed', attempts = attempts + 1, error = ?,
                   updated_at = datetime('now') WHERE file_id = ?""", (str(error)[:300], file_id))
    con.commit()


def mark_done(con, file_id, location):
    con.execute("UPDATE files SET status = 'done', location = ?, updated_at = datetime('now') WHERE file_id = ?",
                (location, file_id))
    con.commit()
