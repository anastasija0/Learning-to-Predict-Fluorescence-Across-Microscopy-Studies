import re
import shutil
import threading
import time

import requests

from scraping.config import MAX_DOWNLOAD_WORKERS
from scraping.lmc2 import zips
from scraping.lmc2.zips import NoSpace
from scraping.pipeline.locks import Heartbeat, Lock, LockLost
from scraping.pipeline.log import duration, say
from scraping.lmc2.seafile import file_url, list_folder

CHUNK = 1 << 20
RETRIES = 8                                   # tries per file; each one resumes where the last stopped
REPORT_EVERY = 60                             # seconds between progress lines
RECHECK = 60                                  # seconds before looking again at an archive another run is downloading
WAITING_NOTE_EVERY = 10 * 60                  # seconds between reminders of what this run is waiting for
STUDY = re.compile(r"^Study_(\d+)\.zip$", re.IGNORECASE)
PART = re.compile(r"^(.+)\.z(\d+)$", re.IGNORECASE)    # Study_26.z01: part 1 of Study_26.zip
LOCAL = threading.local()


class Stopped(Exception):
    pass


def session():
    if not hasattr(LOCAL, "session"):         # one connection pool per thread, kept between files
        LOCAL.session = requests.Session()
    return LOCAL.session


def archives(server, token, studies=None):
    folders, files = list_folder(server, token)
    if folders:
        say("download", f"not downloading the folders in the share: {folders}")
    groups = {}
    for path, size in files:
        name = path.lstrip("/")
        part = PART.match(name)
        groups.setdefault(f"{part[1]}.zip" if part else name, []).append((name, size))

    def part_no(item):
        part = PART.match(item[0])
        return int(part[2]) if part else float("inf")        # the .zip itself is the last part

    def order(name):
        study = STUDY.match(name)
        return (1, int(study[1]), name) if study else (0, 0, name)

    picked = []
    for name in sorted(groups, key=order):
        study = STUDY.match(name)
        if studies and study and int(study[1]) not in studies:
            continue
        if name not in (file for file, _ in groups[name]):
            say("download", f"skipping {name}: the share has its parts but not {name} itself")
            continue
        picked.append((name, sorted(groups[name], key=part_no)))
    if studies:
        found = {int(STUDY.match(name)[1]) for name, _ in picked if STUDY.match(name)}
        if missing := sorted(set(studies) - found):
            say("download", f"not in the share: {', '.join(f'Study_{n:02d}.zip' for n in missing)}")
    return picked


def transient(error):
    if isinstance(error, requests.HTTPError):  # 403/404: link expired or file gone, trying again won't help
        return error.response is not None and error.response.status_code in (408, 429, 500, 502, 503, 504)
    return isinstance(error, requests.RequestException)


class Downloader:

    def __init__(self, server, token, groups, folder, workers, keep_free, on_complete, keep_zips=False):
        self.server, self.token, self.groups, self.folder = server, token, groups, folder
        self.workers, self.keep_free, self.on_complete, self.keep_zips = workers, keep_free, on_complete, keep_zips
        self.todo, self.lock, self.stop = iter(groups), threading.Lock(), threading.Event()
        self.changed = threading.Condition()
        self.completed = self.seen = self.active = 0
        self.failed, self.fatal, self.threads = [], None, []
        self.now = {}                                         # file -> fraction done, for the files being downloaded
        self.left = {}                                        # file -> bytes still to download
        for name, parts in groups:
            for file, size in parts:
                if not (folder / file).exists() and zips.manifest(folder, name) is None:
                    partial = folder / f"{file}.part"
                    self.left[file] = max(0, size - (partial.stat().st_size if partial.exists() else 0))
        self.total = sum(self.left.values())
        self.bytes, self.started, self.reported = 0, time.monotonic(), time.monotonic()
        # other runs, here or on other machines sharing the folder, may download into it at the same time:
        # one lock file per archive says which run downloads it, and slot locks cap the downloads over all runs
        self.lock_dir = folder / ".locks"
        self.lock_dir.mkdir(exist_ok=True)
        self.heartbeat = Heartbeat()
        self.waiting, self.told, self.noted = [], set(), time.monotonic()   # archives other runs are downloading

    def plan(self):
        size = sum(s for _, parts in self.groups for _, s in parts)
        free = shutil.disk_usage(self.folder).free
        say("download", f"{len(self.groups)} archives, {size / 1e9:.1f} GB; {(size - self.total) / 1e9:.1f} GB "
                        f"already in {self.folder}, {self.total / 1e9:.1f} GB to download, {self.workers} at a time")
        largest = max((sum(s for _, s in parts) for name, parts in self.groups
                       if zips.manifest(self.folder, name) is None), default=0)
        if self.keep_zips:
            say("download", f"zips and unzipped images together need about {2 * size / 1e9:.1f} GB; "
                            f"{free / 1e9:.1f} GB free")
            short = 2 * self.total + self.keep_free > free
        else:
            say("download", f"the unzipped images need about {size / 1e9:.1f} GB, plus up to about "
                            f"{largest / 1e9:.1f} GB at a time for a zip until it's unzipped and deleted; "
                            f"{free / 1e9:.1f} GB free")
            short = self.total + largest + self.keep_free > free
        if short:
            say("download", f"WARNING: probably not enough space for all of it. Downloads stop when the rest of "
                            f"one plus its unzipped images would leave less than {self.keep_free / 1e9:.0f} GB, "
                            f"and so does unzipping; what's downloaded by then is still processed")

    def start(self):
        self.heartbeat.start()
        self.active = self.workers
        self.threads = [threading.Thread(target=self.work, name=f"download-{i}", daemon=True)
                        for i in range(self.workers)]
        for thread in self.threads:
            thread.start()

    def close(self, timeout=15):
        self.stop.set()                           # each thread stops before its next chunk; its .part is kept
        for thread in self.threads:
            thread.join(timeout)
        self.heartbeat.close()                    # and lets go of its locks

    def wait_for_more(self, stopped=lambda: False):
        # True: another archive is complete; False: no more will be; None: stopped() before either
        with self.changed:
            while self.completed == self.seen and self.active and not stopped():
                self.changed.wait(1)              # wake up every second to look at stopped()
            if self.completed > self.seen:
                self.seen = self.completed
                return True
            return None if self.active else False

    def next_group(self):
        # the next archive in the share, then the ones other runs were downloading, once RECHECK has passed
        while not self.stop.is_set():
            with self.lock:
                if (group := next(self.todo, None)) is not None:
                    return group
                if not self.waiting:
                    return None
                self.waiting.sort(key=lambda item: item[0])
                if self.waiting[0][0] <= time.time():
                    return self.waiting.pop(0)[1]
                delay = self.waiting[0][0] - time.time()
                note = time.monotonic() - self.noted >= WAITING_NOTE_EVERY
                if note:
                    self.noted = time.monotonic()
                    names = sorted({group[0] for _, group in self.waiting})
            if note:
                say("download", f"waiting for other runs to finish {', '.join(names)}")
            self.stop.wait(min(delay, 5))
        return None

    def defer(self, group, holder):
        # another run is downloading it: look again later, and add it to the database once it's complete
        name, parts = group
        with self.lock:
            self.waiting.append((time.time() + RECHECK, group))
            for file, _ in parts:
                self.total -= self.left.pop(file, 0)       # not this run's to download
            first = name not in self.told
            self.told.add(name)
        if first:
            say("download", f"{name}: being downloaded by {holder}; this run adds it to the database once it's complete")

    def expect(self, parts):
        # this run downloads them after all, e.g. after taking over from a run that's gone
        with self.lock:
            for file, size in parts:
                if file not in self.left and not (self.folder / file).exists():
                    partial = self.folder / f"{file}.part"
                    self.left[file] = max(0, size - (partial.stat().st_size if partial.exists() else 0))
                    self.total += self.left[file]

    def take_slot(self):
        # at most MAX_DOWNLOAD_WORKERS downloads from the organisers' server at once, over all runs
        told = False
        while True:
            for n in range(1, MAX_DOWNLOAD_WORKERS + 1):
                slot = Lock(self.lock_dir / f"download-slot-{n}.lock")
                if slot.acquire():
                    self.heartbeat.hold(slot)
                    return slot
            if not told:
                say("download", f"all {MAX_DOWNLOAD_WORKERS} download slots are taken (by this run or others); waiting")
                told = True
            if self.stop.wait(15):
                raise Stopped

    def complete(self, name, parts):
        # downloaded, or unzipped and deleted already (by this run or another machine's). The manifest is
        # looked at again after the parts: another run may have written it and deleted them in between
        return (zips.manifest(self.folder, name) is not None
                or all((self.folder / file).exists() for file, _ in parts)
                or zips.manifest(self.folder, name) is not None)

    def download(self, name, parts):
        # all parts of one archive; False if another run is downloading it
        if self.complete(name, parts):
            for file, size in parts:
                if (self.folder / file).exists():
                    self.fetch(file, size)        # only says so if the size differs from the share's
            return True
        lock = Lock(self.lock_dir / f"{name}.lock")
        if not lock.acquire():
            self.defer((name, parts), lock.describe())
            return False
        self.heartbeat.hold(lock)
        try:
            if self.complete(name, parts):        # finished by another run just before we got the lock
                return True
            slot = self.take_slot()
            try:
                self.expect(parts)
                for file, size in parts:
                    self.fetch(file, size, lock)
            finally:
                self.heartbeat.drop(slot)
        finally:
            self.heartbeat.drop(lock)
        return True

    def work(self):
        try:
            while not self.stop.is_set() and (group := self.next_group()) is not None:
                name, parts = group
                try:
                    if not self.download(name, parts):
                        continue
                    self.on_complete(name)
                except Stopped:
                    break
                except LockLost as error:         # this machine slept too long, and another run took over
                    say("download", f"{name}: stopped downloading it, {error}")
                    self.defer(group, "another run")
                    continue
                except NoSpace as error:
                    self.fatal = error
                    self.stop.set()
                    say("download", f"stopping all downloads: {error}")
                    break
                except Exception as error:        # this archive only; the others go on. Rerun to retry it.
                    self.failed.append(name)
                    say("download", f"FAILED {name}: {error}")
                    continue
                with self.changed:
                    self.completed += 1
                    self.changed.notify_all()
        finally:
            with self.changed:
                self.active -= 1
                self.changed.notify_all()

    def fetch(self, file, size, lock=None):
        dest = self.folder / file
        if dest.exists():
            if dest.stat().st_size != size:
                say("download", f"{file}: keeping the copy here ({dest.stat().st_size} bytes) although the share's "
                                f"has {size} bytes; delete it and rerun to download the share's")
            return
        partial, started = self.folder / f"{file}.part", time.monotonic()
        try:
            for attempt in range(1, RETRIES + 1):
                try:
                    self.resume(file, size, partial, lock)
                    if (actual := partial.stat().st_size) != size:     # not what this run wrote: start it again
                        raise requests.ConnectionError(f"{partial.name} has {actual} bytes instead of {size}")
                    break
                except requests.RequestException as error:
                    if attempt == RETRIES or not transient(error):
                        raise
                    wait = min(10 * attempt ** 2, 600)
                    say("download", f"{file}: {error}; resuming in {wait}s (try {attempt + 1} of {RETRIES})")
                    if self.stop.wait(wait):
                        raise Stopped from None
            lock.check()
            partial.replace(dest)
            with self.lock:
                self.left.pop(file, None)
        finally:
            with self.lock:
                self.now.pop(file, None)
        seconds = time.monotonic() - started
        say("download", f"got {file} ({size / 1e9:.2f} GB) in {duration(seconds)}"
                        + (f", {size / seconds / 1e6:.1f} MB/s" if seconds >= 1 else ""))

    def check_space(self, file, have, size):
        with self.lock:                           # the other downloads in progress need their space too
            self.now[file] = have / size
            others = sum(self.left.get(f, 0) for f in self.now if f != file)
        # the rest of the download, and about as much again to unzip it: these TIFFs barely compress
        free, need = shutil.disk_usage(self.folder).free, size - have + size
        if free - others - need < self.keep_free:
            raise NoSpace(f"{file} needs {need / 1e9:.1f} GB more (download and unzip), but {self.folder} has "
                          f"{free / 1e9:.1f} GB free ({others / 1e9:.1f} GB of it still to come for the other "
                          f"downloads, {self.keep_free / 1e9:.0f} GB kept free)")

    def resume(self, file, size, partial, lock):
        have = partial.stat().st_size if partial.exists() else 0
        if have > size:
            have = 0                              # not this file's beginning: start again
        if have == size:
            return
        self.check_space(file, have, size)
        if have:
            say("download", f"{file}: resuming at {have / 1e6:.1f} of {size / 1e6:.1f} MB")
        headers = {"Range": f"bytes={have}-"} if have else {}
        with session().get(file_url(self.server, self.token, f"/{file}"), headers=headers,
                           stream=True, timeout=60) as response:
            response.raise_for_status()
            if have and response.status_code != 206:
                say("download", f"{file}: the server ignored the Range request, starting again from 0")
                have = 0
            elif have and not response.headers.get("Content-Range", "").startswith(f"bytes {have}-"):
                raise RuntimeError(f"asked for bytes {have}- but got {response.headers.get('Content-Range')!r}")
            with open(partial, "ab" if have else "wb") as f:
                for chunk in response.iter_content(CHUNK):
                    if self.stop.is_set():
                        raise Stopped
                    lock.check()                  # never write to a .part another run has taken over
                    f.write(chunk)
                    have += len(chunk)
                    self.count(file, len(chunk), have, size)
        if have != size:
            raise requests.ConnectionError(f"connection closed after {have} of {size} bytes")

    def count(self, file, n, have, size):
        with self.lock:
            self.bytes += n
            self.left[file], self.now[file] = size - have, have / size
            if time.monotonic() - self.reported < REPORT_EVERY:
                return
            self.reported = time.monotonic()
            elapsed, done = time.monotonic() - self.started, self.bytes
            now = ", ".join(f"{f} {fraction:.0%}" for f, fraction in sorted(self.now.items()))
        rate = done / elapsed if elapsed else 0
        eta = f", about {duration((self.total - done) / rate)} left" if rate else ""
        say("download", f"{done / 1e9:.1f} of {self.total / 1e9:.1f} GB ({100 * done / max(self.total, 1):.1f}%), "
                        f"{rate / 1e6:.1f} MB/s over {duration(elapsed)}{eta}; now: {now}")

    def summary(self):
        done = sum(1 for name, parts in self.groups if self.complete(name, parts))
        say("download", f"{done} of {len(self.groups)} archives complete in {self.folder}"
                        + (f"; failed: {', '.join(self.failed)}" if self.failed else ""))
        return done == len(self.groups)
