"""Light My Cells 2 fetcher: unzipping (several threads in one zip, SHA-256 on the way), and a whole run on a zip."""
import hashlib
import os
import sqlite3
import subprocess
import sys
import textwrap
import threading
import zipfile
from pathlib import Path

import numpy as np

from scraping.lmc2 import zips
from scraping.pipeline import runner

ROOT = Path(__file__).resolve().parents[1]


def _zip(path, files):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def _files(n=12, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n):                                    # some compressible, some not, a few sizes around CHUNK
        size = int(rng.integers(1, 3 * zips.CHUNK))
        data = rng.integers(0, 256 if i % 2 else 4, size, dtype=np.uint8).tobytes()
        out[f"Study_27/file_{i}.bin"] = data
    out["Study_27/empty.txt"] = b""
    return out


def test_parts_read_across_their_boundaries(tmp_path):
    data = os.urandom(1000)
    paths = []
    for i, (a, b) in enumerate(((0, 300), (300, 301), (301, 1000))):
        paths.append(tmp_path / f"p{i}")
        paths[-1].write_bytes(data[a:b])
    parts = zips.Parts(paths)
    try:
        for start, n in ((0, 1000), (299, 3), (300, 1), (250, 600), (999, 1)):
            assert parts.read_at(start, n) == data[start:start + n]
    finally:
        parts.close()


def test_threads_unzip_one_zip_at_once_with_its_checksums(tmp_path):
    files = _files()
    archive = zips.Archive(_zip(tmp_path / "Study_27.zip", files))
    got, errors = {}, []

    def unzip(names):
        try:
            for name in names:
                dest = tmp_path / "out" / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                got[name] = archive.extract(name, dest)
        except Exception as e:                            # pragma: no cover - reported below
            errors.append(e)

    names = archive.members()
    threads = [threading.Thread(target=unzip, args=(names[i::6],)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    archive.close()
    assert not errors
    for name, data in files.items():
        assert (tmp_path / "out" / name).read_bytes() == data
        assert got[name] == hashlib.sha256(data).hexdigest()


def test_unzip_returns_the_checksum_once(tmp_path, monkeypatch):
    monkeypatch.setattr(zips, "KEEP_FREE", 0)             # whatever this disk has free
    files = _files(3)
    _zip(tmp_path / "Study_27.zip", files)
    name = next(iter(files))
    dest = tmp_path / name
    assert zips.unzip(tmp_path, f"Study_27.zip/{name}", dest) == hashlib.sha256(files[name]).hexdigest()
    assert zips.unzip(tmp_path, f"Study_27.zip/{name}", dest) is None      # there already: not unzipped again
    assert dest.read_bytes() == files[name]
    zips.forget(tmp_path / "Study_27.zip")


def test_default_counts():
    cpus = runner.available_cpus()
    assert cpus >= 1
    workers, processes = runner.default_counts()
    assert processes == max(1, cpus - runner.SPARE_CPUS) and workers == max(runner.WORKERS, 2 * processes)
    assert runner.default_counts(None, 3) == (runner.WORKERS, 3)
    assert runner.default_counts(None, 20) == (40, 20)
    assert runner.default_counts(4, None)[1] <= 4
    assert runner.default_counts(4, 0) == (4, 0)


RUN = textwrap.dedent("""
    import sys
    from pathlib import Path

    def main(folder, processes):
        from scraping.lmc2 import index, zips
        from scraping.pipeline import rows
        from scraping.pipeline.runner import run
        zips.KEEP_FREE = 0                                # whatever the test machine's disk has free
        con = rows.open_db()
        index.register(con, folder)
        index.index(con, folder, "Study_27.zip")
        con.close()
        run(upload=False, sources=["LMC_2026"], workers=4, processes=processes, staging=folder / "staging")

    if __name__ == "__main__":                            # the image readers are spawned: they import this file
        main(Path(sys.argv[1]), int(sys.argv[2]))
""")


def _run(tmp_path, processes):
    import tifffile
    rng = np.random.default_rng(1)
    folder = tmp_path / "LMC_2026"
    folder.mkdir()
    files, images = {}, {}
    for fov in (0, 1):
        for kind in ("BF", "Nucleus"):
            for z in range(3):
                name = f"Study_27/image_{fov}_{kind}_z{z}.ome.tiff"
                images[name] = rng.integers(0, 4000, (64, 80), dtype=np.uint16)
                path = tmp_path / "tiffs" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(path, images[name], metadata={"axes": "YX", "PhysicalSizeX": 0.1,
                                                               "PhysicalSizeY": 0.1})
                files[name] = path.read_bytes()
    _zip(folder / "Study_27.zip", files)
    script = tmp_path / "run.py"
    script.write_text(RUN)
    db = tmp_path / "lmc.db"
    env = {**os.environ, "LMC_DB_PATH": str(db), "LMC_ENV_FILE": "none", "PYTHONPATH": str(ROOT / "src")}
    out = subprocess.run([sys.executable, str(script), str(folder), str(processes)], env=env, capture_output=True,
                         text=True, timeout=300)
    assert out.returncode == 0, out.stdout + out.stderr
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rows = con.execute("""SELECT f.*, m.size_x, m.size_y, m.p50, m.px_max FROM files f
                          LEFT JOIN file_meta m USING (file_id) WHERE source_id = 'LMC_2026'""").fetchall()
    con.close()
    return folder, files, images, rows, out.stdout


def _check(folder, files, images, rows, log):
    assert len(rows) == len(files)
    for r in rows:
        name = r["rel_path"].split("/", 1)[1]
        path = folder / name
        assert r["status"] == "done" and r["attempts"] == 1 and r["error"] is None
        assert r["location"] == str(path) and path.read_bytes() == files[name]
        assert r["sha256"] == hashlib.sha256(files[name]).hexdigest() and r["size_bytes"] == len(files[name])
        assert (r["size_x"], r["size_y"]) == (80, 64)
        assert r["p50"] == float(np.percentile(images[name], 50)) and r["px_max"] == float(images[name].max())
    assert "(unzip " in log and ", read " in log and ", db " in log     # the steps' seconds in each done line
    assert "recorded " in log and "in one transaction" in log           # by the writer, many files at a time


def test_a_run_unzips_reads_and_records_every_file(tmp_path):
    _check(*_run(tmp_path, processes=2))


def test_a_run_without_image_processes(tmp_path):
    _check(*_run(tmp_path, processes=0))


# ============================================================================ the database writer
def _writer_db(catalog_db, tmp_path, monkeypatch):
    import shutil
    from catalog import db as catalog
    from scraping.pipeline import rows
    path = tmp_path / "lmc.db"
    shutil.copy(catalog_db, path)
    monkeypatch.setattr(rows, "connect", lambda: catalog.connect(path))
    con = sqlite3.connect(path)
    con.execute("UPDATE files SET status = 'pending', attempts = 0, location = NULL")
    con.commit()
    ids = [r[0] for r in con.execute("SELECT file_id FROM files ORDER BY file_id")]
    con.close()
    return path, ids


def _records(ids, done, bad=()):
    from scraping.pipeline.writer import Record
    info = {"fields": {"size_x": 8, "size_y": 4, "p50": 1.5}, "annotations": [("map", "k", "v")]}
    return [Record(i, 100 + i, f"sha{i}", f"/data/{i}.tiff",
                   {"fields": {"size_x": {"bad": 1}}, "annotations": []} if i in bad else info,
                   lambda error, when, i=i: done.append((i, error))) for i in ids]


def test_the_writer_records_many_files_per_transaction(catalog_db, tmp_path, monkeypatch):
    from scraping.pipeline.writer import Writer
    path, ids = _writer_db(catalog_db, tmp_path, monkeypatch)
    said, done = [], []
    writer = Writer(every=0.2, batch=50, log=lambda who, msg: said.append(msg)).start()
    for r in _records(ids, done):
        writer.put(r)
    writer.close()
    assert sorted(done) == [(i, None) for i in ids]
    transactions = [m for m in said if m.startswith("recorded")]
    assert 1 <= len(transactions) <= -(-len(ids) // 50) + 1
    con = sqlite3.connect(path)
    got = con.execute("""SELECT count(*) FROM files f JOIN file_meta m USING (file_id)
                         WHERE status = 'done' AND attempts = 1 AND sha256 = 'sha' || file_id
                         AND location = '/data/' || file_id || '.tiff' AND m.size_x = 8""").fetchone()[0]
    con.close()
    assert got == len(ids)


def test_the_writer_waits_out_a_locked_database(catalog_db, tmp_path, monkeypatch):
    from scraping.pipeline.writer import Writer
    import time
    path, ids = _writer_db(catalog_db, tmp_path, monkeypatch)
    said, done = [], []
    records = _records(ids[:5], done)
    writer = Writer(every=0.05, busy_ms=50, pause=0.1, log=lambda who, msg: said.append(msg)).start()
    writer.put(records[0])
    deadline = time.monotonic() + 30
    while not done and time.monotonic() < deadline:       # the writer is connected and has committed once
        time.sleep(0.01)
    other = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    other.execute("BEGIN IMMEDIATE")                      # another program writing
    for r in records[1:]:
        writer.put(r)
    threading.Timer(0.6, other.execute, ("COMMIT",)).start()
    writer.close()
    other.close()
    assert any("locked" in m for m in said) and sorted(done) == [(i, None) for i in ids[:5]]


def test_a_file_the_database_refuses_fails_alone(catalog_db, tmp_path, monkeypatch):
    from scraping.pipeline.writer import Writer
    path, ids = _writer_db(catalog_db, tmp_path, monkeypatch)
    done = []
    writer = Writer(every=0.2, log=lambda *_: None).start()
    for r in _records(ids[:6], done, bad={ids[2]}):
        writer.put(r)
    writer.close()
    assert [i for i, e in sorted(done) if e is not None] == [ids[2]]
    con = sqlite3.connect(path)
    status = dict(con.execute(f"SELECT file_id, status FROM files WHERE file_id IN ({','.join(map(str, ids[:6]))})"))
    con.close()
    assert status.pop(ids[2]) == "failed" and set(status.values()) == {"done"}
