"""Build, or extend, the tiled LMDB store (store.py) from the dataset's TIFFs.

    python -m preprocessing.build_store --dataset lmc1 --out /scratch/<me>/lmc1.lmdb --limit 20   # a few first
    python -m preprocessing.build_store --dataset lmc1 --out /scratch/<me>/lmc1.lmdb              # then the rest

What goes in: every field of view of the dataset with files on this machine, found as training finds them
(preprocessing.pairs: the catalog, or the folders with --index folder; --studies / --modalities filter), with all
its input z-planes and its targets of the four organelles (LMC2: the slice at the organelle's best focus, the one
training uses). Preprocessing rules and the split don't apply: the store holds the dataset, a run picks from it.

How: one writer (this process) and --workers processes (default: every CPU this process may use, but one) that
read the TIFFs (never written to; one decoding thread each), check they are uint16 and compress their tiles. Each
image's percentiles are the catalog's (the scraper computed them on the whole image) where it has them for a
single-plane image of that shape, else computed from the image's histogram, the same way (--recompute-percentiles:
always). Results are written in the order
they come; a field of view's meta goes in the transaction of its last image, so after a crash or Ctrl-C the next run
skips the complete fields of view and redoes those cut short. Commits every --commit-every tiles; the disk is
flushed every --sync-every seconds and at the end, not at every commit (an fsync is slow on network storage), so
only a crash of the machine itself, not of this process, can lose or damage the last minute of writes (then check or
rebuild; --sync flushes at every commit instead). --limit N converts only N more fields of view (spread over the
studies). Stops at the first image that isn't uint16.

The progress lines say where the time goes: reading, percentiles and compressing (per image, in a worker), and how
busy the writer is. Reading dominating = the TIFFs' storage is the limit; the writer near 100% = the store's disk
(or this process) is; otherwise more workers help.
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import multiprocessing
import os
import re
import sqlite3
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from preprocessing.images import read_2d
from preprocessing.store import (DBS, INFO_KEY, TARGET_CHANNELS, VERSION, ZSTD_LEVEL, Channel, FovMeta, StoreInfo,
                                 encode_tile, fov_name, id_bytes, id_of, input_channel, q_key, split_tiles,
                                 tile_grid, tile_key)

DEFAULT_TILE = 128
STAGES = ("read", "percentiles", "compress")             # what a worker does to an image


@dataclass
class Fov:
    """A field of view to store: its input planes and targets, {z or organelle: (local path, catalog id)}."""
    source: str
    study: int
    set_no: int
    modality: str
    magnification: float | None
    pixel_size: float | None
    inputs: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)

    expected: dict = field(default_factory=dict)

    def channels(self):
        for z, file in self.inputs.items():
            yield input_channel(z), file
        for organelle, file in self.targets.items():
            yield TARGET_CHANNELS[organelle], file

    @property
    def order(self):
        return self.source, self.study, self.set_no, self.modality


def collect(cfg, log=print):
    """{name: Fov} of the dataset's fields of view that are on this machine (with at least one target)."""
    from preprocessing.pairs import find_pairs
    fovs, missing = {}, set()
    for p in find_pairs(cfg, log):
        name = fov_name(p)
        f = fovs.setdefault(name, Fov(p.source or "folder", p.study, p.set_no, p.modality, p.objective_mag,
                                      p.pixel_size))
        for kind, have, key, path, file_id in (("input", f.inputs, p.z, p.input, p.input_id),
                                               ("target", f.targets, p.organelle, p.target, p.target_id)):
            channel = input_channel(key) if kind == "input" else TARGET_CHANNELS[key]
            f.expected[channel] = file_id
            if not path:
                missing.add(file_id)
                continue
            if have.setdefault(key, (path, file_id))[0] != path:
                raise SystemExit(f"{name}: two {kind} files for {key}: {have[key][0]} and {path}")
    if missing:
        log(f"{len(missing)} images of the catalog are not on this machine: left out")
    empty = [name for name, f in fovs.items() if not (f.inputs and f.targets)]
    for name in empty:
        del fovs[name]
    if empty:
        log(f"{len(empty)} fields of view without an input or a target on this machine: left out")
    return fovs


def spread(names, fovs, n):
    """n of the names, round robin over the studies (in order), so a subset covers the dataset."""
    queues = collections.defaultdict(collections.deque)
    for name in names:
        queues[(fovs[name].source, fovs[name].study)].append(name)
    queues = [queues[k] for k in sorted(queues)]
    out = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.popleft())
    return sorted(out, key=lambda name: fovs[name].order)


def parse_size(text):
    """'2T' / '500G' / '64M' / bytes -> bytes."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?)i?B?\s*", str(text), re.I)
    if not m:
        raise SystemExit(f"--map-size: {text!r} is not a size like 2T, 500G or 1048576")
    return int(float(m[1]) * 1024 ** "_KMGT".index(m[2].upper() or "_"))


def cpus():
    """CPUs this process may use: its affinity, within the container's CPU quota (cgroup v2 or v1)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    for quota_file, period_file in (("/sys/fs/cgroup/cpu.max", None),
                                    ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            text = Path(quota_file).read_text().split()
            quota, period = text[0], (text[1] if period_file is None else Path(period_file).read_text().strip())
            if quota not in ("max", "-1"):
                n = min(n, max(1, int(quota) // int(period)))
        except (OSError, ValueError, IndexError):
            pass
    return n


def default_workers():
    return max(1, cpus() - 1)                            # one CPU for the writer


# ============================================================================ the workers
class NotUint16(Exception):
    pass


def image_percentiles(a, qs):
    """{q_key(q): value} of a uint16 image, from its histogram: numpy's 'linear' percentiles, exact, as the
    catalog computes them (scraping.extract.stats), several times faster than np.percentile on a float copy."""
    n = a.size
    cumulative = np.cumsum(np.bincount(a.ravel(), minlength=65536))

    def kth(k):                                           # the k-th smallest pixel value (0-based)
        return float(np.searchsorted(cumulative, k, side="right"))

    out = {}
    for q in qs:
        position = q / 100 * (n - 1)
        low = int(position)
        lo, hi, t = kth(low), kth(min(low + 1, n - 1)), position - low
        out[q_key(q)] = hi - (hi - lo) * (1 - t) if t >= 0.5 else lo + (hi - lo) * t
    return out


def catalog_percentiles(cfg, qs):
    """{catalog id: ({q_key: value}, (H, W))} of the dataset's images whose percentiles qs the catalog has and that
    are one plane (the scraper's statistics cover every plane, read_2d takes the first)."""
    from preprocessing.pairs import STORED
    cols = [STORED.get(float(q)) for q in qs]
    if cfg.index != "db" or None in cols:
        return {}
    con = sqlite3.connect(f"file:{cfg.resolve(cfg.db_path)}?mode=ro", uri=True)
    try:
        rows = con.execute(f"""SELECT f.source_id, f.rel_path, m.shape, m.size_z, m.size_c, m.size_t, m.size_y,
                                      m.size_x, {', '.join('m.' + c for c in cols)}
                               FROM files f JOIN file_meta m USING (file_id)
                               WHERE f.role IN ('input', 'target') AND f.source_id = ?""", (cfg.dataset,)).fetchall()
    finally:
        con.close()
    out = {}
    for source, rel, shape, nz, nc, nt, H, W, *values in rows:
        if None in values or not H or not W:
            continue
        try:
            dims = json.loads(shape) if shape else None
        except ValueError:
            continue
        one_plane = math.prod(dims) == H * W if dims else all(v in (None, 1) for v in (nz, nc, nt))
        if one_plane:
            out[f"{source}/{rel}"] = ({q_key(q): float(v) for q, v in zip(qs, values)}, (int(H), int(W)))
    return out


def encode_image(job):
    """(job, result, error, seconds per stage) for one image: result = {shape, percentiles, tiles, raw}.
    The job's `known` percentiles (the catalog's) are used if the image has the shape they were computed on."""
    name, fov_id, channel, path, file_id, qs, tile, level, known = job
    t0 = time.perf_counter()
    try:
        a = read_2d(path, maxworkers=1)                   # this process is one of many: no threads of its own
    except Exception as e:
        return job, None, f"unreadable: {type(e).__name__}: {e}", {}
    t1 = time.perf_counter()
    if a.dtype != np.uint16:
        return job, None, NotUint16(f"{path} is {a.dtype}, not uint16"), {}
    percentiles = known[0] if known is not None and tuple(a.shape) == known[1] else image_percentiles(a, qs)
    t2 = time.perf_counter()
    tiles = [(tile_key(fov_id, channel, i, j), encode_tile(t, level)) for i, j, t in split_tiles(a, tile)]
    t3 = time.perf_counter()
    return (job, {"shape": a.shape, "percentiles": percentiles, "tiles": tiles, "raw": a.nbytes}, None,
            {"read": t1 - t0, "percentiles": t2 - t1, "compress": t3 - t2})


def _results(fn, jobs, workers, window):
    """fn over jobs in `workers` processes, results as they finish, at most `window` jobs in flight (bounded memory;
    a slow image doesn't hold up the others)."""
    if workers <= 0:
        yield from map(fn, jobs)
        return
    jobs = iter(jobs)
    # spawned, not forked (as tiles.py): a forked child inherits a thread pool it can hang on
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
    try:
        pending = {pool.submit(fn, j) for j in itertools.islice(jobs, window)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                nxt = next(jobs, None)
                if nxt is not None:
                    pending.add(pool.submit(fn, nxt))
                yield future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


# ============================================================================ the writer
def _open(out, map_size, sync):
    import lmdb
    Path(out).mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(out), map_size=map_size, max_dbs=len(DBS), readahead=False, meminit=False,
                    sync=sync, metasync=sync)
    return env, {name: env.open_db(name.encode()) for name in DBS}


def _settings(txn, dbs, tile, percentiles, level, cfg):
    """The store's settings: as given for a new store; an existing store keeps its own (and must agree)."""
    data = txn.get(INFO_KEY, db=dbs["info"])
    if data is None:
        info = StoreInfo(tile=tile or DEFAULT_TILE, zstd_level=level or ZSTD_LEVEL,
                         percentiles=sorted({float(q) for q in (percentiles or [cfg.norm_lo, cfg.norm_hi])}))
        txn.put(INFO_KEY, info.model_dump_json().encode(), db=dbs["info"])
        return info
    info = StoreInfo.model_validate_json(data)
    asked = {"version": (VERSION, info.version), "--tile": (tile, info.tile), "--zstd-level": (level, info.zstd_level),
             "--percentiles": (sorted({float(q) for q in percentiles}) if percentiles else None, info.percentiles)}
    wrong = [f"{k} {a} (the store has {b})" for k, (a, b) in asked.items() if a is not None and a != b]
    if wrong:
        raise SystemExit("this store was built with other settings: " + ", ".join(wrong)
                         + ". Leave them out to extend it, or build a new store")
    return info


def build(cfg, out, tile=None, percentiles=None, limit=0, commit_every=8192, map_size=2 ** 41, level=None,
          workers=None, sync_every=60.0, sync=False, recompute=False, log=print):
    """Add the dataset's fields of view that aren't complete in the store `out` yet; returns how many were added.
    workers: processes (None = cfg.num_workers; 0 = in this process). recompute: percentiles never from the
    catalog."""
    fovs = collect(cfg, log)
    env, dbs = _open(out, map_size, sync)
    try:
        with env.begin(write=True) as txn:
            info = _settings(txn, dbs, tile, percentiles, level, cfg)
            ids = {bytes(k).decode(): id_of(v) for k, v in txn.cursor(db=dbs["fovs"])}
            done = {id_of(k) for k in txn.cursor(db=dbs["meta"]).iternext(keys=True, values=False)}
            changed = {}
            for name, fov in fovs.items():
                if ids.get(name) in done:
                    meta = FovMeta.model_validate_json(txn.get(id_bytes(ids[name]), db=dbs["meta"]))
                    expected = {**meta.expected, **fov.expected}
                    if expected != meta.expected:
                        meta.expected = expected
                        txn.put(id_bytes(ids[name]), meta.model_dump_json().encode(), db=dbs["meta"])
                    missing = {ch for ch, (_, fid) in fov.channels()
                               if ch not in meta.channels or meta.channels[ch].file != fid}
                    if missing:
                        changed[name] = missing
            todo = sorted((n for n in fovs if ids.get(n) not in done or n in changed), key=lambda n: fovs[n].order)
            log(f"store {out}: {len(done)} fields of view complete, {len(todo)} of the {len(fovs)} here to add"
                f"{f', converting {min(limit, len(todo))} now (--limit)' if limit and limit < len(todo) else ''}")
            if limit:
                todo = spread(todo, fovs, limit)
            nxt = max(ids.values(), default=-1) + 1
            for name in todo:                             # ids are given once, in order, and kept
                if name not in ids:
                    ids[name], nxt = nxt, nxt + 1
                    txn.put(name.encode(), id_bytes(ids[name]), db=dbs["fovs"])
        if todo:
            workers = cfg.num_workers if workers is None else workers
            known = {} if recompute else catalog_percentiles(cfg, info.percentiles)
            images = [fid for n in todo for _, fid in (*fovs[n].inputs.values(), *fovs[n].targets.values())]
            log(f"{workers} worker processes ({cpus()} CPUs available here), commits every {commit_every} tiles, "
                + ("flushed at every commit" if sync else f"flushed every {sync_every:g} s")
                + f"; percentiles: the catalog's for {sum(f in known for f in images)} of {len(images)} images, "
                "computed for the others")
            Writer(env, dbs, info, fovs, todo, ids, known, commit_every, sync_every, log, changed).run(workers)
        return len(todo)
    finally:
        env.sync(True)
        env.close()


class Writer:
    """Writes the workers' results as they come; a field of view's meta with its last image."""

    def __init__(self, env, dbs, info, fovs, todo, ids, known, commit_every, sync_every, log, changed=None):
        self.env, self.dbs, self.info, self.fovs, self.todo, self.ids = env, dbs, info, fovs, todo, ids
        self.known = known
        self.changed = changed or {}
        self.commit_every, self.sync_every, self.log = commit_every, sync_every, log
        self.expect = {name: len(fovs[name].inputs) + len(fovs[name].targets) for name in todo}
        self.state = {}                                   # fields of view being written: what came so far
        self.n = collections.Counter()                    # fovs, images, tiles, bytes, raw
        self.worker_s = collections.Counter()             # seconds per stage, summed over images
        self.writer_s = collections.Counter()             # seconds putting, committing, syncing
        self.skipped = []

    def jobs(self):
        qs, T, level = self.info.percentiles, self.info.tile, self.info.zstd_level
        for name in self.todo:
            f, fov_id = self.fovs[name], self.ids[name]
            for channel, (path, file_id) in f.channels():
                if name not in self.changed or channel in self.changed[name]:
                    yield (name, fov_id, channel, path, file_id, qs, T, level, self.known.get(file_id))

    def run(self, workers):
        import lmdb
        try:
            self._run(workers)
        except lmdb.Error as e:
            raise SystemExit(f"writing the store failed: {type(e).__name__}: {e}. Is its disk or quota full (or "
                             "--map-size reached)? The complete fields of view are kept: free space and rerun") from e

    def _run(self, workers):
        self.t0 = self.last_log = self.last_sync = time.time()
        self.txn, self.since = self.env.begin(write=True), 0
        results = _results(encode_image, self.jobs(), workers, window=max(8, 4 * workers))
        try:
            for item in results:
                self.add(*item)
            self._timed("commit", self.txn.commit)
            self.txn = None
        except KeyboardInterrupt:
            self._timed("commit", self.txn.commit)        # keep the complete fields of view since the last commit
            self.txn = None
            raise
        finally:
            if self.txn is not None:
                self.txn.abort()
            results.close()
        for line in self.skipped[:20]:
            self.log(f"  skipped {line}")
        if self.skipped:
            self.log(f"{len(self.skipped)} images skipped (recorded in their field of view's meta)")
        self.progress(final=True)

    def _timed(self, what, fn, *args):
        t = time.perf_counter()
        out = fn(*args)
        self.writer_s[what] += time.perf_counter() - t
        return out

    def add(self, job, res, err, seconds):
        name, fov_id, channel, path, file_id = job[:5]
        st = self.state.setdefault(name, {"channels": {}, "shapes": {}, "skipped": {}, "seen": 0})
        if isinstance(err, NotUint16):
            self._timed("commit", self.txn.commit)        # what is complete stays; this field of view is redone
            self.txn = None
            raise SystemExit(f"stopped: {err}, and the store only holds uint16 images (the fields of view before "
                             "it are saved)")
        repairing = name in self.changed
        if repairing:
            # Publish a replacement channel and its metadata in the same writer transaction.
            meta = FovMeta.model_validate_json(self.txn.get(id_bytes(fov_id), db=self.dbs["meta"]))
            st["expected"] = meta.expected
            st["channels"] = dict(meta.channels)
            st["shapes"] = {ch: (meta.height, meta.width) for ch in meta.channels}
            st["skipped"] = dict(meta.skipped)
            if err is None and tuple(res["shape"]) != (meta.height, meta.width):
                err = f"shape {res['shape']} differs from stored field {(meta.height, meta.width)}"
        self.worker_s.update(seconds)
        if err is not None:
            st["skipped"][channel] = err
            self.skipped.append(f"{path}: {err}")
        else:
            self._timed("put", self.txn.cursor(db=self.dbs["tiles"]).putmulti, res["tiles"])
            self.since += len(res["tiles"])
            self.n.update(images=1, tiles=len(res["tiles"]), bytes=sum(len(v) for _, v in res["tiles"]),
                          raw=res["raw"])
            z = channel - self.info.input_base if channel >= self.info.input_base else None
            st["skipped"].pop(channel, None)
            st["shapes"][channel] = res["shape"]
            st["channels"][channel] = Channel(
                kind="input" if z is not None else "target", z=z, file=file_id, path=str(path),
                organelle=None if z is not None else next(o for o, c in TARGET_CHANNELS.items() if c == channel),
                percentiles=res["percentiles"])
        st["seen"] += 1
        if repairing or st["seen"] == self.expect[name]:               # its last image: the meta, in the same transaction
            self.finish(name, fov_id, self.state.pop(name))
        if self.since >= self.commit_every:
            self._timed("commit", self.txn.commit)
            self.txn, self.since = self.env.begin(write=True), 0
            if time.time() - self.last_sync >= self.sync_every:
                self._timed("sync", self.env.sync, True)
                self.last_sync = time.time()
        if time.time() - self.last_log >= 30:
            self.progress()

    def finish(self, name, fov_id, st):
        """The meta of a field of view whose images are all in: its shape is its input planes' (the most common);
        images of another shape are taken out again."""
        inputs = [st["shapes"][c] for c in st["channels"] if c >= self.info.input_base]
        if inputs:
            shape = collections.Counter(inputs).most_common(1)[0][0]
            for c in [c for c, s in st["shapes"].items() if s != shape]:
                ni, nj = tile_grid(*st["shapes"][c], self.info.tile)
                for i, j in itertools.product(range(ni), range(nj)):
                    self.txn.delete(tile_key(fov_id, c, i, j), db=self.dbs["tiles"])
                st["skipped"][c] = f"shape {st['shapes'][c]}, the field of view's {shape}"
                self.skipped.append(f"{st['channels'].pop(c).path}: {st['skipped'][c]}")
        chans = dict(sorted(st["channels"].items(), key=lambda kv: (kv[0] < self.info.input_base, kv[0])))
        f = self.fovs[name]
        self.n.update(fovs=1)
        if not (inputs and any(c.kind == "target" for c in chans.values())):
            self.log(f"  {name}: no readable input or target, not stored (tried again next time)")
            return
        meta = FovMeta(fov_id=fov_id, name=name, source=f.source, study=f.study, set_no=f.set_no,
                       height=shape[0], width=shape[1], tile=self.info.tile, modality=f.modality,
                       magnification=f.magnification, pixel_size=f.pixel_size,
                       z_planes=sorted(c.z for c in chans.values() if c.kind == "input"),
                       organelles=[o for o, c in TARGET_CHANNELS.items() if c in chans],
                       channels=chans, expected={**st.get("expected", {}), **f.expected}, skipped=st["skipped"])
        self.txn.put(id_bytes(fov_id), meta.model_dump_json().encode(), db=self.dbs["meta"])

    def progress(self, final=False):
        now = time.time()
        self.last_log = now
        n, elapsed = self.n, max(now - self.t0, 1e-9)
        images = max(n["images"], 1)
        stages = ", ".join(f"{s} {self.worker_s[s] / images * 1e3:.0f} ms" for s in STAGES)
        busy = {k: self.writer_s[k] / elapsed for k in ("put", "commit", "sync")}
        line = (f"{n['fovs']}/{len(self.todo)} fields of view, {n['images']} images, {n['tiles']} tiles, "
                f"{n['bytes'] / 1e9:.2f} GB ({n['bytes'] / max(n['raw'], 1):.0%} of raw), "
                f"{n['images'] / elapsed:.1f} images/s | per image in a worker: {stages} | writer busy "
                f"{sum(busy.values()):.0%} ({', '.join(f'{k} {v:.0%}' for k, v in busy.items())})")
        if not final:
            return self.log("  " + line)
        self.log(f"added {line} in {elapsed:.0f} s")
        if n["images"]:
            worst = max(STAGES, key=lambda s: self.worker_s[s])
            hint = ("the writer is the limit: the store's disk (try --out on faster or local storage)"
                    if sum(busy.values()) > 0.8 else
                    "reading the TIFFs is the largest part: their storage may be the limit" if worst == "read" else
                    "the workers' CPU is the limit: more --workers help, if there are CPUs for them")
            self.log(f"bottleneck: {hint}")


def main(argv=None):
    from preprocessing.split import choose_dataset
    from training import config as C
    parser = C.build_parser("Build or extend the tiled LMDB store of a dataset (see preprocessing/store.py).")
    g = parser.add_argument_group("store")
    g.add_argument("--out", help="the store (a folder); default: the config's lmdb_path")
    g.add_argument("--limit", type=int, default=0, help="convert at most this many more fields of view (0 = all)")
    g.add_argument("--workers", type=int, default=None,
                   help=f"worker processes (default: the CPUs available but one, here {default_workers()})")
    g.add_argument("--tile", type=int, default=None, help=f"tile size (new store; default {DEFAULT_TILE})")
    g.add_argument("--percentiles", type=float, nargs="+", default=None,
                   help="percentiles stored per image (new store; default the config's norm_lo norm_hi)")
    g.add_argument("--zstd-level", type=int, default=None, help=f"new store; default {ZSTD_LEVEL}")
    g.add_argument("--commit-every", type=int, default=8192, help="tiles per transaction")
    g.add_argument("--sync-every", type=float, default=60.0, help="seconds between flushes to disk")
    g.add_argument("--sync", action="store_true", help="flush to disk at every commit (slower)")
    g.add_argument("--recompute-percentiles", action="store_true",
                   help="compute every image's percentiles, even where the catalog has them")
    g.add_argument("--map-size", default="2T", help="the store's maximum size (address space, not disk)")
    args = parser.parse_args(argv)
    cfg = C.from_args(args)
    choose_dataset(cfg)
    cfg.organelles, cfg.rules, cfg.split_pin = list(C.ORGANELLES), [], {}   # the whole dataset
    workers = args.workers if args.workers is not None else \
        args.num_workers if args.num_workers is not None else default_workers()
    build(cfg, cfg.resolve(args.out or cfg.lmdb_path), args.tile, args.percentiles, args.limit, args.commit_every,
          parse_size(args.map_size), args.zstd_level, workers, args.sync_every, args.sync, args.recompute_percentiles)


if __name__ == "__main__":
    main()
