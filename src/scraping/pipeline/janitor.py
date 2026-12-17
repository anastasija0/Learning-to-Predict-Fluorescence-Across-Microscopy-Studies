import threading
import time
from collections import Counter
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager

from scraping.config import SWEEP_EVERY
from scraping.pipeline import rows
from scraping.pipeline.log import say
from scraping.pipeline.steps import fill_row, finish
from scraping.pipeline.sync import CLAIMS, STOP


def clean(con, job, path):
    # one file that has sat in staging too long; returns what was done with it, None = left alone
    if path.name.endswith((".part", ".partial")):     # an abandoned download: nothing to read from it
        path.unlink(missing_ok=True)
        return "partial download"
    source_id, *rest = path.relative_to(job.staging).parts
    row = rows.find(con, source_id, "/".join(rest))
    if row is None:
        return None                               # not a file we listed: not ours to delete
    if row["status"] == "done":
        path.unlink(missing_ok=True)
        return "already in the DB"
    outcome = "already in the DB"
    if row["status"] != "extracted":              # its statistics aren't in the database yet
        try:
            fill_row(con, job, row["file_id"], path)
        except BrokenProcessPool:                 # not the file's fault: leave it for the next run
            raise
        except Exception as error:
            path.unlink(missing_ok=True)
            rows.mark_failed(con, row["file_id"], error)
            return "unreadable, marked failed"
        outcome = "added to the DB"
    # upload first if Drive doesn't have it, otherwise the row would point at a file that isn't there
    finish(con, job, row, path, job.is_on_remote(row))
    return outcome


def stale(path, cutoff):
    try:                                          # ctime, not mtime: rclone copyto backdates mtime
        return path.is_file() and path.stat().st_ctime <= cutoff
    except FileNotFoundError:
        return False


def sweep(con, job, ignored):
    cutoff, counts = time.time() - job.stale_after, Counter()
    # only this run's sources: another run (other remote, or --no-upload) may own the rest of staging.
    # Kept sources (LMC2) don't use staging: their files are unzipped where they stay
    for path in [p for source in job.sources if source not in job.kept for p in (job.staging / source).rglob("*")]:
        if STOP.is_set():
            break
        claim = path.with_name(path.name.removesuffix(".part"))    # a .part belongs to its finished file
        with CLAIMS.hold(claim) as mine:          # a file a worker is on is never touched, whatever its age
            if not mine or not stale(path, cutoff):
                continue
            try:
                outcome = clean(con, job, path)
            except Exception as error:            # e.g. the upload failed: it is retried next sweep
                say("janitor", f"could not clean {path.relative_to(job.staging)}: {error}")
                continue
        if outcome:
            counts[outcome] += 1
            say("janitor", f"cleaned {path.relative_to(job.staging)}: {outcome}")
        elif path not in ignored:
            ignored.add(path)
            say("janitor", f"leaving {path.relative_to(job.staging)}: no row for it in the database")
    if counts:
        say("janitor", f"sweep cleaned {sum(counts.values())} files ("
                       + ", ".join(f"{what}: {n}" for what, n in counts.items()) + ")")


def run(job, stop):
    con = rows.open_db()
    ignored = set()
    while True:
        try:
            sweep(con, job, ignored)
        except Exception as error:                # keep the janitor alive whatever happens in one sweep
            say("janitor", f"sweep failed: {error}")
        if stop.wait(SWEEP_EVERY):
            break
    con.close()


@contextmanager
def running(job):
    if all(source in job.kept for source in job.sources):
        yield                                     # nothing of this run's goes through staging
        return
    stop = threading.Event()
    thread = threading.Thread(target=run, args=(job, stop), name="janitor", daemon=True)
    say("janitor", f"started: checks staging every {SWEEP_EVERY:g}s, "
                   f"cleans files older than {job.stale_after / 60:g} min")
    thread.start()
    try:
        yield
    finally:
        stop.set()                                # it finishes the sweep it is on (Ctrl+C: the file it is on)
        thread.join()
        say("janitor", "stopped")
