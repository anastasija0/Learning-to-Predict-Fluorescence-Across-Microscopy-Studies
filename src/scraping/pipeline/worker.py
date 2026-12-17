import threading
import time
from collections import deque
from concurrent.futures.process import BrokenProcessPool
from pathlib import PurePosixPath

from scraping.lmc2 import zips
from scraping.pipeline import rows
from scraping.pipeline.log import say
from scraping.pipeline.steps import fetch_one, finish, read_kept
from scraping.pipeline.sync import CLAIMS, STOP
from scraping.pipeline.writer import Record

QUEUED = "queued"                         # handed to the database writer: done once it's committed


def label(row):
    return f"Study_{row['study_no']}" if row["study_no"] is not None else "other files"


def stored(job, row, reused, seconds):
    if job.keeps(row):
        return "kept"
    if reused:
        return "already on Drive"
    return f"uploaded in {seconds:.1f}s" if job.upload else "image deleted"


def discard(job, row, path):
    if not job.keeps(row):                # a temporary copy in staging; a kept file always stays
        path.unlink(missing_ok=True)


def process(con, job, row, release=None):
    # True: done, False: skipped or failed, QUEUED: a kept file handed to job.writer, which calls release() once
    # it's committed
    path = job.file_path(row)
    name, who = PurePosixPath(row["rel_path"]).name, label(row)
    with CLAIMS.hold(path, wait=True):    # if the janitor is on this file, wait until it's done
        if rows.status(con, row["file_id"]) not in ("pending", "failed"):
            say(who, f"skipped {name}: the janitor handled it")
            return False                  # the janitor already finished it
        started, times = time.monotonic(), {}
        try:
            if job.keeps(row):
                size, checksum, info = read_kept(job, row, path, times)
            else:
                reused = fetch_one(con, job, row, path)
        except BrokenProcessPool:         # not this file's fault: stop the run (see run), rerun to continue
            discard(job, row, path)
            raise BrokenProcessPool("a worker process reading the images died, probably out of memory: "
                                    "rerun, with fewer --processes if it happens again") from None
        except zips.NoSpace:              # nor this: stop the run, rerun once there's space
            raise
        except Exception as error:        # record it and carry on; it is retried later
            discard(job, row, path)
            rows.mark_failed(con, row["file_id"], error)
            say(who, f"FAILED {name}: {error}")
            return False
        if job.keeps(row):
            queued = time.monotonic()

            def done(error, when):        # in the writer thread
                if error is None:
                    steps = ", ".join(f"{k} {v:.1f}" for k, v in {**times, "db": when - queued}.items())
                    say(who, f"done {name} ({size / 1e6:.1f} MB): from zip in {when - started:.1f}s ({steps}), kept")
                else:
                    say(who, f"FAILED {name}: {error}")
                if release is not None:
                    release()

            job.writer.put(Record(row["file_id"], size, checksum, str(path), info, done))
            return QUEUED
        size, fetched = path.stat().st_size, time.monotonic()
        finish(con, job, row, path, reused)     # an upload error stops everything (see run)
        origin = "Drive" if reused else "archive"
        say(who, f"done {name} ({size / 1e6:.1f} MB): from {origin} "
                 f"in {fetched - started:.1f}s, {stored(job, row, reused, time.monotonic() - fetched)}")
        return True


class Feed:
    # The files to do, handed one at a time to a fixed set of workers that live for the whole run. When it runs
    # dry it's refilled from the database, so files listed in the meantime (a zip finished downloading, the
    # check put a file back) are picked up too. A file that fails comes back in a later refill, until
    # MAX_ATTEMPTS. With `more`, it waits for more files to be listed before it's over.

    def __init__(self, job, studies=None, more=None, wake=None):
        self.job, self.studies, self.more = job, studies, more
        self.wake = wake or threading.Event()     # set by whoever lists or puts back files: stop waiting, look again
        self.queue, self.busy, self.refills = deque(), set(), 0
        self.changed = threading.Condition()
        self.refilling = self.over = False

    def next(self, con):
        while True:
            with self.changed:
                while self.refilling and not self.queue and not self.over and not STOP.is_set():
                    self.changed.wait(1)          # another worker is refilling
                if STOP.is_set() or (self.over and not self.queue):
                    return None
                if self.queue:
                    row = self.queue.popleft()
                    self.busy.add(row["file_id"])
                    return row
                self.refilling = True
            try:
                self.refill(con)
            finally:
                with self.changed:
                    self.refilling = False
                    self.changed.notify_all()

    def release(self, row):
        with self.changed:
            self.busy.discard(row["file_id"])
            self.changed.notify_all()

    def waiting(self, con):
        with self.changed:
            busy = set(self.busy)                 # handed out already: not twice
        return [row for row in rows.to_do(con, self.studies, sources=self.job.sources) if row["file_id"] not in busy]

    def stopped(self):
        return STOP.is_set() or self.wake.is_set() or self.job.budget.spent()

    def refill(self, con):
        if self.job.budget.spent():
            self.over = True
            return
        self.wake.clear()
        if todo := self.waiting(con):
            self.refills += 1
            if self.refills > 1:
                failed = sum(row["status"] == "failed" for row in todo)
                say("run", f"{len(todo)} more files to do" + (f", {failed} of them failed before" if failed else ""))
            with self.changed:
                self.queue.extend(todo)
            return
        with self.changed:
            if self.busy:                         # the last files are still being done, and may fail and come back
                self.changed.wait(1)
                return
        if self.more is None or self.more(self.stopped) is False:     # False: no more files will be listed
            if not self.waiting(con):
                self.over = True


def work(job, feed):
    con = rows.open_db()
    done = 0
    try:
        while not STOP.is_set() and job.budget.take() and (row := feed.next(con)) is not None:
            outcome = None
            try:
                outcome = process(con, job, row, lambda row=row: feed.release(row))
                done += outcome is True
            finally:
                if outcome != QUEUED:     # a queued file stays handed out until the writer has committed it
                    feed.release(row)
    finally:
        con.close()
    return done
