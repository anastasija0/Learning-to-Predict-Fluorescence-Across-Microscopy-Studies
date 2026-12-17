import argparse
import threading
import time
from collections import Counter
from pathlib import Path

from catalog.db import DB_PATH
from scraping.config import LMC2_SOURCE, LMC2_ZIPS, MAX_ATTEMPTS
from scraping.lmc2 import index, zips
from scraping.lmc2.tidy import delete_unzipped
from scraping.pipeline import rows
from scraping.pipeline.locks import one_machine
from scraping.pipeline.log import say

CHECK_EVERY = 30 * 60             # seconds between full checks while fetch_lmc2 runs (each stats every file)
TIDY_EVERY = 60                   # seconds between looks for zips to delete
STALE_PART = 60 * 60              # an unzip temp file (.part) this old was left by a run that crashed
SKIP = {".locks", zips.UNZIPPED}


def files_on_disk(folder):
    # every file in the folder's subfolders (the unzipped ones), as paths relative to it; unzip leftovers apart
    found, leftovers = set(), []
    for top in folder.iterdir():
        if not top.is_dir() or top.name in SKIP:
            continue
        for path in top.rglob("*"):
            if path.is_file():
                if path.name.endswith(".part"):
                    leftovers.append(path)
                else:
                    found.add(path.relative_to(folder).as_posix())
    return found, leftovers


def check(folder, source_id=LMC2_SOURCE):
    # Compare the folder with the database and set right what can be: list the zips the database doesn't (fully)
    # know, finish files recorded but not marked done, put back done files that are missing, correct locations,
    # remove unzip leftovers of crashed runs. Returns what it found, as counts.
    folder, found = Path(folder), Counter()
    on_disk, leftovers = files_on_disk(folder)    # before reading the rows: a file is unzipped only once listed
    for path in leftovers:
        try:
            if time.time() - path.stat().st_mtime > STALE_PART:
                path.unlink()
                found["unzip leftovers of crashed runs removed"] += 1
        except FileNotFoundError:
            pass
    con = rows.open_db()
    try:
        counts = dict(con.execute("""SELECT substr(rel_path, 1, instr(rel_path, '/') - 1), count(*) FROM files
                                     WHERE source_id = ? AND instr(rel_path, '.zip/') > 0 GROUP BY 1""", (source_id,)))
        names = {p.name for p in folder.glob("*.zip")}
        names |= {p.name.removesuffix(".json") for p in (folder / zips.UNZIPPED).glob("*.zip.json")}
        sizes = {}                                # zip -> {file in it: size}
        for name in sorted(names):
            try:
                sizes[name] = zips.members(folder, name)
            except (zips.BadArchive, OSError) as error:
                say("check", f"cannot read {name}: {error}")
                continue
            if counts.get(name, 0) < len(sizes[name]):
                new, _ = index.index(con, folder, name, source_id)
                found["files listed from zips the database didn't fully know"] += new

        listed, changes = set(), []
        for row in con.execute("SELECT file_id, rel_path, status, attempts, location FROM files WHERE source_id = ?",
                               (source_id,)).fetchall():
            zip_name, member = zips.split(row["rel_path"])
            path = folder / member
            listed.add(member)
            if zip_name is None:                  # a file of the share that isn't a zip (README.md)
                present = path.is_file()
            else:
                present, size = member in on_disk, sizes.get(zip_name, {}).get(member)
                if present and size is not None:
                    try:
                        present = path.stat().st_size == size
                    except FileNotFoundError:
                        present = False
            if row["status"] == "done" and not present:
                if zip_name and not (folder / zip_name).exists():
                    changes.append(("UPDATE files SET status = 'failed', attempts = ?, location = NULL, error = ?, "
                                    "updated_at = datetime('now') WHERE file_id = ?",
                                    (MAX_ATTEMPTS, f"unzipped file missing and {zip_name} was deleted: delete "
                                                   f"{zips.UNZIPPED}/{zip_name}.json and rerun to download it again",
                                     row["file_id"])))
                    found["done but missing, zip deleted (marked failed)"] += 1
                else:
                    changes.append(("UPDATE files SET status = 'pending', attempts = 0, location = NULL, error = NULL, "
                                    "updated_at = datetime('now') WHERE file_id = ?", (row["file_id"],)))
                    found["done but missing (put back, to unzip again)"] += 1
            elif row["status"] == "done" and row["location"] != str(path):
                changes.append(("UPDATE files SET location = ? WHERE file_id = ?", (str(path), row["file_id"])))
                found["locations corrected"] += 1
            elif row["status"] == "extracted" and present:
                changes.append(("UPDATE files SET status = 'done', location = ?, updated_at = datetime('now') "
                                "WHERE file_id = ?", (str(path), row["file_id"])))
                found["recorded but not marked done (marked done)"] += 1
            elif row["status"] == "failed" and row["attempts"] >= MAX_ATTEMPTS:
                found["failed for good (see the error column)"] += 1
            elif row["status"] in ("pending", "failed") and present:
                found["unzipped, waiting to be read into the database"] += 1
            elif row["status"] == "done":
                found["done"] += 1
        with con:                                 # all changes at once: the workers write to the database too
            for sql, params in changes:
                con.execute(sql, params)
        unknown = sorted(on_disk - listed)
        if unknown:
            found["files on disk that the database doesn't list"] = len(unknown)
            say("check", f"{len(unknown)} files on disk aren't in the database (no zip or file list for them), "
                         f"e.g. {unknown[0]}")
    finally:
        con.close()
    return found


def report(found):
    fixed = {what: n for what, n in found.items() if n and what != "done"}
    say("check", f"{found['done']} files done and on disk" + ("; " + ", ".join(f"{what}: {n}" for what, n in fixed.items())
                                                              if fixed else "; nothing to set right"))


class Checker:
    # Runs check() every CHECK_EVERY seconds while fetch_lmc2 runs, and the zip deletion every TIDY_EVERY,
    # in a thread of its own. Sets `wake` when it put files back, so the workers look again.

    def __init__(self, folder, keep_zips=False):
        self.folder, self.keep_zips = Path(folder), keep_zips
        self.wake, self.stop, self.thread = threading.Event(), threading.Event(), None

    def once(self, final=False):
        try:
            found = check(self.folder)
            report(found)
            if any(n for what, n in found.items() if "put back" in what or "listed" in what):
                self.wake.set()
            self.tidy(final)
        except Exception as error:                # keep the run going whatever happens here
            say("check", f"failed: {error}")

    def tidy(self, final=False):
        if not self.keep_zips:
            delete_unzipped(self.folder, final)

    def run(self):
        last = time.monotonic()
        while not self.stop.wait(TIDY_EVERY):
            try:
                if time.monotonic() - last >= CHECK_EVERY:
                    last = time.monotonic()
                    self.once()
                else:
                    self.tidy()
            except Exception as error:
                say("check", f"failed: {error}")

    def start(self):
        self.thread = threading.Thread(target=self.run, name="check", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()


def main():
    parser = argparse.ArgumentParser(description="Compare the LMC2 folder with the database and set right what can "
                                                 "be (without downloading or reading images).")
    parser.add_argument("--zips", default=LMC2_ZIPS, help=f"the folder fetch_lmc2 downloads to (default {LMC2_ZIPS})")
    args = parser.parse_args()
    with one_machine(DB_PATH):
        report(check(Path(args.zips).resolve()))


if __name__ == "__main__":
    main()
