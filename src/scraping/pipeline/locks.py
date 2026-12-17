import json
import os
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from scraping.pipeline.log import say

HEARTBEAT = 30                  # seconds between refreshes of the lock files a run holds
STALE = 5 * 60                  # a lock file not refreshed for this long belongs to a run that's gone
HOST, PID = socket.gethostname(), os.getpid()
TOKEN = f"{HOST}-{PID}-{uuid.uuid4().hex[:8]}"     # this run, unique across machines


class LockLost(Exception):
    pass


def age(path):
    return time.time() - path.stat().st_mtime


def gone(pid):
    # on this machine we can tell at once that a run has ended. POSIX only: os.kill(pid, 0) kills on Windows
    if os.name != "posix" or not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        pass
    return pid == PID                         # our own pid, but not our lock: an earlier process with this pid


class Lock:
    # A file saying one run is busy with something. Created atomically (O_EXCL), so of several runs, on one
    # machine or several sharing the folder, exactly one gets it. The holder refreshes it (Heartbeat); one that
    # stops doing so for STALE seconds has crashed or lost its machine, and another run takes the lock over.

    def __init__(self, path):
        self.path, self.held, self.confirmed = Path(path), False, 0.0

    def holder(self, path=None):
        try:
            return json.loads((path or self.path).read_text())
        except (OSError, ValueError):             # gone, or created but not written yet
            return None

    def describe(self):
        info = self.holder()
        if not info:
            return "another run"                  # its lock is so new that it isn't written yet
        return f"{info.get('host')} (pid {info.get('pid')}, since {info.get('since')})"

    def stale(self, info):
        try:
            if age(self.path) > STALE:
                return True
        except FileNotFoundError:
            return True
        return bool(info) and info.get("host") == HOST and info.get("token") != TOKEN and gone(info.get("pid"))

    def acquire(self):
        for _ in range(5):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                info = self.holder()
                if not self.stale(info):
                    return False
                self.take_over(info)
                continue
            with os.fdopen(fd, "w") as f:
                json.dump({"token": TOKEN, "host": HOST, "pid": PID, "since": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            self.held, self.confirmed = True, time.time()
            return True
        return False

    def take_over(self, seen):
        # several runs may find the same stale lock at once: renaming it is atomic, so one of them removes it
        aside = self.path.with_name(f"{self.path.name}.{TOKEN}")
        try:
            os.rename(self.path, aside)
        except FileNotFoundError:
            return                                # another run removed it first
        moved = self.holder(aside)
        if (moved or {}).get("token") != (seen or {}).get("token"):
            try:                                  # a fresh lock taken in the meantime: put it back
                os.link(aside, self.path)
            except OSError:
                pass
        elif seen:
            say("lock", f"took over {self.path.name} from {seen.get('host')} (pid {seen.get('pid')}): that run is gone")
        aside.unlink(missing_ok=True)

    def refresh(self):
        if not self.held:
            return False
        if (self.holder() or {}).get("token") != TOKEN:
            self.held = False                     # taken over: this machine slept or hung for longer than STALE
            return False
        try:
            os.utime(self.path)
        except FileNotFoundError:
            self.held = False
            return False
        self.confirmed = time.time()
        return True

    def check(self):
        # before each write: re-read the lock when it was last confirmed long ago, e.g. after the machine slept
        if not self.held or (time.time() - self.confirmed > 2 * HEARTBEAT and not self.refresh()):
            raise LockLost(f"{self.path.name} was taken over by {self.describe()}")

    def release(self):
        if self.held and (self.holder() or {}).get("token") == TOKEN:
            self.path.unlink(missing_ok=True)
        self.held = False


class Heartbeat:
    # refreshes the locks this run holds every HEARTBEAT seconds, from a thread of its own

    def __init__(self):
        self.locks, self.lock, self.stop, self.thread = set(), threading.Lock(), threading.Event(), None

    def hold(self, lock):
        with self.lock:
            self.locks.add(lock)

    def drop(self, lock):
        with self.lock:
            self.locks.discard(lock)
        lock.release()

    def run(self):
        while not self.stop.wait(HEARTBEAT):
            with self.lock:
                held = list(self.locks)
            for lock in held:
                try:
                    if lock.held and not lock.refresh():
                        say("lock", f"lost {lock.path.name} to {lock.describe()}")
                except OSError as error:          # e.g. the network folder is briefly unreachable
                    say("lock", f"could not refresh {lock.path.name}: {error}")

    def start(self):
        self.thread = threading.Thread(target=self.run, name="heartbeat", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
        with self.lock:
            held, self.locks = list(self.locks), set()
        for lock in held:
            lock.release()


@contextmanager
def one_machine(database):
    # SQLite's locking doesn't work between machines sharing a network folder: two machines writing the same
    # database corrupt it. Several runs on one machine are fine. Each run leaves a mark next to the database,
    # refreshed while it runs; a fresh mark from another machine means that machine is using the database.
    marks = Path(database).parent / ".in-use"
    marks.mkdir(parents=True, exist_ok=True)
    mine = marks / f"{PID}@{HOST}"
    mine.touch()                                  # first, so two machines starting at once both see the other
    try:
        for mark in marks.iterdir():
            host = mark.name.partition("@")[2]
            try:
                seen = age(mark)
            except FileNotFoundError:
                continue
            if seen > STALE:
                mark.unlink(missing_ok=True)      # left by a run that crashed
            elif host != HOST:
                raise SystemExit(
                    f"{database} is in use from {host} (seen {seen:.0f}s ago). SQLite "
                    f"can't be shared between machines: run each machine from its own copy of the repository, and "
                    f"point --zips at the shared folder. (A mark left by a crash expires after {STALE // 60} min.)")
        stop = threading.Event()

        def refresh():
            while not stop.wait(HEARTBEAT):
                try:
                    mine.touch()
                except OSError:
                    pass

        thread = threading.Thread(target=refresh, name="in-use", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
    finally:
        mine.unlink(missing_ok=True)
