import hashlib
import sqlite3
from pathlib import Path

from catalog import settings

ROOT = settings.ROOT                                # the repository
DB_PATH = settings.path("LMC_DB_PATH", ROOT / "data" / "lmc.db")   # .env / environment can move it
SCHEMA = Path(__file__).with_name("schema.sql")     # tables (CREATE ... IF NOT EXISTS)
VIEWS = Path(__file__).with_name("views.sql")       # views, recreated whenever the file changes
SCHEMA_VERSION = "3"

# The datasets a training run can be on (their source_id in the catalog), and the folders named after them
DATASETS = {
    "S-BIAD1047": "Light My Cells 1, BioImage Archive (one best-focus target per field of view)",
    "LMC_2026": "Light My Cells 2, organisers' share (target z-stacks; its studies 1-30 are LMC1's)",
}
_ALIASES = {"lmc1": "S-BIAD1047", "lmc2": "LMC_2026"}


def dataset_name(value):
    """A dataset's catalog name from S-BIAD1047 / LMC_2026 (any case) or lmc1 / lmc2; None if it isn't one."""
    value = str(value or "").strip().lower()
    return next((name for name in DATASETS if name.lower() == value), _ALIASES.get(value))


def connect(path=DB_PATH):
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        where = f" (LMC_DB_PATH from {settings.load_env()})" if settings.load_env() else ""
        raise SystemExit(f"can't create the database folder {Path(path).parent}{where}: {e.strerror}. "
                         "Another machine's .env? Set LMC_DB_PATH, or ignore the file with LMC_ENV_FILE=none") from None
    con = sqlite3.connect(path, timeout=30)         # wait for another connection's write instead of failing
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA.read_text())
    sync_views(con)
    return con


def statements(sql):
    """The SQL statements of a script, one by one (executescript can't run inside a transaction)."""
    buffer = ""
    for line in sql.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            yield buffer
            buffer = ""


def meta(con, key):
    row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def sync_views(con):
    """Recreate every view if views.sql changed since they were made: CREATE VIEW IF NOT EXISTS alone would keep
    the old definitions in existing databases. One connection does it; the others wait and find it done."""
    text = VIEWS.read_text()
    want = hashlib.sha256(text.encode()).hexdigest()[:16]
    if meta(con, "views_hash") == want and meta(con, "schema_version") == SCHEMA_VERSION:
        return
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute("UPDATE files SET modality='PC' WHERE upper(modality)='PHASE'")
        if meta(con, "views_hash") != want:
            for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'view'").fetchall():
                con.execute(f'DROP VIEW "{name}"')
            for statement in statements(text):
                con.execute(statement)
            con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('views_hash', ?)", (want,))
        con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise


if __name__ == "__main__":
    con = connect()
    for kind in ("table", "view"):
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type = ? ORDER BY name", (kind,)
        )]

        print(f"{kind}s ({len(names)}): {', '.join(names)}")
    print("schema version: ", meta(con, "schema_version"))
    print("database:       ", DB_PATH)
    con.close()
