"""The one thread that records finished files in the database, many in one transaction.

With one transaction per file, every worker thread queued for SQLite's write lock, and on network storage each wait
cost seconds (the log showed `db 5.1`, `10.2`, `15.3` while unzipping and reading took no time). Here the workers
hand their finished files over and go on with the next one; the writer commits what has gathered, every EVERY
seconds or BATCH files. A file stays handed out (the Feed doesn't give it to another worker) until it is committed.
"""
import queue
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Callable

from scraping.extract import metadata
from scraping.pipeline import rows
from scraping.pipeline.log import say
from scraping.pipeline.sync import STOP

EVERY = 1.0                       # seconds a finished file may wait for its transaction
BATCH = 500                       # files per transaction at most
RETRY_FOR = 10 * 60               # seconds a locked database is retried before the run stops
PAUSE = 5.0                       # seconds between those retries
BAD_RECORD = (sqlite3.IntegrityError, sqlite3.InterfaceError, sqlite3.ProgrammingError, ValueError, TypeError,
              OverflowError)      # errors of one file's values, not of the database


@dataclass
class Record:
    file_id: int
    size: int
    checksum: str
    location: str
    info: dict
    done: Callable                # done(error, when): called in the writer thread once committed (error None) or not


class Writer:
    def __init__(self, every=EVERY, batch=BATCH, retry_for=RETRY_FOR, pause=PAUSE, busy_ms=30000, log=say):
        self.queue, self.every, self.batch = queue.Queue(maxsize=4 * batch), every, batch   # full: workers wait
        self.retry_for, self.pause, self.busy_ms, self.log = retry_for, pause, busy_ms, log
        self.error = None
        self.thread = threading.Thread(target=self.run, name="writer", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def put(self, record):
        while True:                                   # waits while the queue is full (the database is slow)
            if self.error is not None or not self.thread.is_alive():
                raise RuntimeError(f"the database writer stopped: {self.error}")
            try:
                self.queue.put(record, timeout=1)
                return
            except queue.Full:
                continue

    def close(self):
        """Commit what is still queued, then stop. Raises SystemExit if the writer had to give up."""
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=1)
                break
            except queue.Full:
                continue
        self.thread.join()
        if self.error is not None:
            raise SystemExit(f"stopped: recording files in the database failed: {self.error}")

    # ------------------------------------------------------------------------ the thread
    def run(self):
        con = rows.open_db()
        con.execute(f"PRAGMA busy_timeout = {int(self.busy_ms)}")
        batch = []
        try:
            closing = False
            while not closing:
                first = self.queue.get()
                if first is None:
                    break
                batch, deadline = [first], time.monotonic() + self.every
                while len(batch) < self.batch:        # what came in meanwhile, and more for up to `every` seconds
                    try:
                        item = self.queue.get(timeout=max(0.0, deadline - time.monotonic()))
                    except queue.Empty:
                        break
                    if item is None:
                        closing = True
                        break
                    batch.append(item)
                self.commit(con, batch)
                batch = []
        except BaseException as error:                # the run stops; what's queued is left for the next run
            self.error = error
            STOP.set()
            for r in batch:
                r.done(error, time.monotonic())
            self.drop(error)
        finally:
            con.close()

    def commit(self, con, batch):
        started = time.monotonic()
        while True:
            try:
                with con:
                    for r in batch:
                        self.write(con, r)
                break
            except sqlite3.OperationalError as error:
                if "locked" not in str(error) and "busy" not in str(error):
                    raise
                if time.monotonic() - started > self.retry_for:
                    raise
                self.log("db", f"database locked ({error}): retrying {len(batch)} files in {self.pause:.0f}s")
                time.sleep(self.pause)
            except BAD_RECORD:
                self.one_by_one(con, batch)
                return
        now = time.monotonic()
        self.log("db", f"recorded {len(batch)} files in one transaction ({now - started:.1f}s)")
        for r in batch:
            r.done(None, now)

    def write(self, con, r):
        rows.mark_kept(con, r.file_id, r.size, r.checksum, r.location)
        metadata.write(con, r.file_id, r.info)

    def one_by_one(self, con, batch):
        """A batch with a file the database won't take: each file alone, that one marked failed."""
        for r in batch:
            try:
                with con:
                    self.write(con, r)
                error = None
            except BAD_RECORD as e:
                error = e
                rows.mark_failed(con, r.file_id, f"recording it in the database: {e}")
            r.done(error, time.monotonic())

    def drop(self, error):
        """Release the files still queued (not recorded: they stay to do)."""
        while True:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                return
            if item is not None:
                item.done(error, time.monotonic())
