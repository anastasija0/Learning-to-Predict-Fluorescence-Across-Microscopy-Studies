"""The tiled LMDB store: the dataset's images cut into compressed tiles, what data_backend: lmdb trains from.

A 256 x 256 training patch then costs about nine small reads instead of decoding the TIFF rows under it.
Built by preprocessing.build_store; checked against the TIFFs by preprocessing.check_store.

One LMDB environment with four named databases:

  tiles   key    7 bytes, big-endian: fov_id (uint32) | channel (uint8) | morton(i, j) (uint16)
                 Byte order is numeric order, so each image (fov_id, channel) is one contiguous run of keys,
                 its tiles in Z-curve order (tiles near each other in the image are near each other on disk).
          value  one tile x tile uint16 tile (edge tiles zero-padded to the full size, never read): its high-byte
                 plane, then its low-byte plane, zstd-compressed (level 3). Lossless.
  meta    key    fov_id (4 bytes, big-endian)
          value  FovMeta as JSON: true shape, tile size, dtype, modality, magnification, z-planes, organelles,
                 the channel map (each channel's file and its percentiles, computed on the whole image)
  fovs    key    the field of view's name, '<source>/Study_N/image_X_<modality>'
          value  its fov_id (4 bytes, big-endian): ids are given once and never change
  info    key    b'store'
          value  StoreInfo as JSON: tile size, codec, which percentiles the meta has, the channel numbering

Channels: 0-3 the targets (Nucleus, Mitochondria, Tubulin, Actin), 16 + z the input plane z.
A field of view's meta is written in the transaction of its last tiles: a field of view with meta is complete.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

TARGET_CHANNELS = {"Nucleus": 0, "Mitochondria": 1, "Tubulin": 2, "Actin": 3}
INPUT_BASE = 16                                           # input plane z is channel 16 + z
MAX_TILES = 256                                           # per side: 8 bits of each coordinate in the Morton code
DBS = ("tiles", "meta", "fovs", "info")
INFO_KEY = b"store"
VERSION = 1
ZSTD_LEVEL = 3

_KEY = struct.Struct(">IBH")
_ID = struct.Struct(">I")


# ============================================================================ names and channels
def fov_name(item):
    """A field of view's name in the store, from a Pair or Sample: '<source>/Study_N/image_X_<modality>'."""
    return f"{item.source or 'folder'}/Study_{item.study}/image_{item.set_no}_{item.modality}"


def input_channel(z):
    if not 0 <= int(z) < 256 - INPUT_BASE:
        raise ValueError(f"input plane z{z}: the store numbers planes 0..{255 - INPUT_BASE}")
    return INPUT_BASE + int(z)


def q_key(q):
    """A percentile's key in the meta: 1.0 -> '1', 99.8 -> '99.8'."""
    return f"{float(q):g}"


# ============================================================================ keys
def _spread(v):
    """The 8 low bits of v, with a zero bit inserted before each."""
    v &= 0xFF
    v = (v | (v << 4)) & 0x0F0F
    v = (v | (v << 2)) & 0x3333
    return (v | (v << 1)) & 0x5555


def _compact(v):
    v &= 0x5555
    v = (v | (v >> 1)) & 0x3333
    v = (v | (v >> 2)) & 0x0F0F
    return (v | (v >> 4)) & 0x00FF


def morton(i, j):
    """Z-order code of tile (row i, column j), each in 0..255: j's bits at the even positions, i's at the odd."""
    if not (0 <= i < MAX_TILES and 0 <= j < MAX_TILES):
        raise ValueError(f"tile ({i}, {j}): at most {MAX_TILES} tiles per side")
    return (_spread(i) << 1) | _spread(j)


def unmorton(m):
    """(i, j) of a Morton code."""
    return _compact(m >> 1), _compact(m)


def tile_key(fov_id, channel, i, j):
    if not (0 <= fov_id < 2 ** 32 and 0 <= channel < 256):
        raise ValueError(f"fov_id {fov_id} / channel {channel} out of range (uint32 / uint8)")
    return _KEY.pack(fov_id, channel, morton(i, j))


def unpack_key(key):
    """(fov_id, channel, i, j) of a tile key."""
    fov_id, channel, m = _KEY.unpack(bytes(key))
    return (fov_id, channel, *unmorton(m))


def id_bytes(fov_id):
    return _ID.pack(fov_id)


def id_of(data):
    return _ID.unpack(bytes(data))[0]


# ============================================================================ tiles
_zstd = {}                                                # compressor / decompressor of this process


def _codec(kind, level=ZSTD_LEVEL):
    key = (os.getpid(), kind, level)
    if key not in _zstd:
        import zstandard
        _zstd[key] = zstandard.ZstdCompressor(level=level) if kind == "c" else zstandard.ZstdDecompressor()
    return _zstd[key]


def encode_tile(tile, level=ZSTD_LEVEL):
    """A uint16 tile -> its high-byte plane + low-byte plane, zstd-compressed."""
    if tile.dtype != np.uint16:
        raise TypeError(f"tiles are uint16, got {tile.dtype}")
    planes = np.empty((2, *tile.shape), np.uint8)
    planes[0] = tile >> 8
    planes[1] = tile & 0xFF
    return _codec("c", level).compress(planes.tobytes())


def decode_tile(data, size):
    """The size x size uint16 tile of encode_tile's bytes."""
    planes = np.frombuffer(_codec("d").decompress(data), np.uint8).reshape(2, size, size)
    return (planes[0].astype(np.uint16) << 8) | planes[1]


def tile_grid(H, W, size):
    """Tiles per side (rows, columns) of an H x W image."""
    n = (-(-H // size), -(-W // size))
    if max(n) > MAX_TILES:
        raise ValueError(f"{H} x {W} image: more than {MAX_TILES} tiles of {size} per side (use larger tiles)")
    return n


def split_tiles(img, size):
    """(i, j, tile) of a 2D uint16 image, the edge tiles zero-padded to size x size."""
    H, W = img.shape
    ni, nj = tile_grid(H, W, size)
    padded = np.zeros((ni * size, nj * size), np.uint16)
    padded[:H, :W] = img
    for i in range(ni):
        for j in range(nj):
            yield i, j, padded[i * size:(i + 1) * size, j * size:(j + 1) * size]


# ============================================================================ metadata
class Channel(BaseModel):
    """One image of a field of view in the store."""
    kind: Literal["input", "target"]
    z: int | None = None                                  # input plane
    organelle: str | None = None                          # target
    file: str                                             # catalog id '<source>/<rel_path>' (the same everywhere)
    path: str                                             # where it was read from when the store was built
    percentiles: dict[str, float]                         # {q_key(q): value} of the whole image


class FovMeta(BaseModel):
    """A field of view in the store (one stack: one modality)."""
    fov_id: int
    name: str
    source: str
    study: int
    set_no: int
    height: int                                           # the true shape (tiles are padded beyond it)
    width: int
    tile: int
    dtype: Literal["uint16"] = "uint16"
    modality: str
    magnification: float | None = None
    pixel_size: float | None = None                       # µm per pixel
    z_planes: list[int]
    organelles: list[str]
    channels: dict[int, Channel]
    expected: dict[int, str] = Field(default_factory=dict)  # catalog identities, including missing images
    skipped: dict[int, str] = Field(default_factory=dict)   # channels left out: why (unreadable, other shape)


class StoreInfo(BaseModel):
    version: int = VERSION
    tile: int
    dtype: Literal["uint16"] = "uint16"
    codec: str = "uint16 -> high-byte plane + low-byte plane -> zstd"
    zstd_level: int = ZSTD_LEVEL
    percentiles: list[float]                              # what each channel's meta has
    target_channels: dict[str, int] = Field(default_factory=lambda: dict(TARGET_CHANNELS))
    input_base: int = INPUT_BASE


# ============================================================================ reading
_OPEN = {}                                                # (path, pid) -> [env, dbs, info, users]: LMDB allows
                                                          # one environment per file and process


def _forget_parent_envs():
    """In a forked process (a DataLoader worker): close the copies of the parent's environments, which it must not
    use and which py-lmdb would count as already open. Only this process's copy goes: the store is read-only and
    unlocked, so closing unmaps it here and nothing else."""
    for key in [k for k in _OPEN if k[1] != os.getpid()]:
        try:
            _OPEN.pop(key)[0].close()
        except Exception:
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_parent_envs)


class TileStore:
    """Read access to a store. The LMDB environment is opened on first use, in the process that uses it
    (readonly, no lock, no readahead unless asked), never when the TileStore is made, and opened again after a fork:
    each DataLoader worker opens its own. Pickling leaves it out. TileStores of one path in one process share it
    (the first one's readahead applies).
    readahead: let the OS read ahead around each tile. Off suits a local disk; on network storage it turns each tile
    into many small round trips, and on is several times faster there (data_backend lmdb: lmdb_readahead)."""

    def __init__(self, path, readahead=False):
        self.path, self.readahead = str(Path(path).resolve()), bool(readahead)
        self._env, self._pid, self._dbs, self._info, self._meta = None, None, {}, None, {}

    def __getstate__(self):
        return {"path": self.path, "readahead": self.readahead}

    def __setstate__(self, state):
        self.__init__(state["path"], state.get("readahead", False))

    def _open(self):
        if self._env is None or self._pid != os.getpid():
            key = (self.path, os.getpid())
            if key not in _OPEN:
                import lmdb
                if not (Path(self.path) / "data.mdb").exists():
                    raise SystemExit(f"no tile store at {self.path} (build it: python -m preprocessing.build_store)")
                env = lmdb.open(self.path, readonly=True, lock=False, readahead=self.readahead, max_dbs=len(DBS))
                dbs = {name: env.open_db(name.encode(), create=False) for name in DBS}
                with env.begin(db=dbs["info"]) as txn:
                    info = StoreInfo.model_validate_json(txn.get(INFO_KEY))
                _OPEN[key] = [env, dbs, info, 0]
            shared = _OPEN[key]
            shared[3] += 1
            self._env, self._dbs, self._info = shared[:3]
            self._pid, self._meta = os.getpid(), {}
        return self._env

    def close(self):
        key = (self.path, os.getpid())
        if self._env is not None and self._pid == os.getpid() and key in _OPEN:
            _OPEN[key][3] -= 1
            if _OPEN[key][3] <= 0:
                _OPEN.pop(key)[0].close()
        self._env, self._pid = None, None

    @property
    def info(self) -> StoreInfo:
        self._open()
        return self._info

    def fov_ids(self):
        """{name: fov_id} of every field of view given an id (complete or not)."""
        env = self._open()
        with env.begin(db=self._dbs["fovs"]) as txn:
            return {bytes(k).decode(): id_of(v) for k, v in txn.cursor()}

    def complete(self):
        """fov_ids of the complete fields of view (those with meta)."""
        env = self._open()
        with env.begin(db=self._dbs["meta"]) as txn:
            return {id_of(k) for k in txn.cursor().iternext(keys=True, values=False)}

    def meta(self, fov_id) -> FovMeta | None:
        if fov_id not in self._meta:
            env = self._open()
            with env.begin(db=self._dbs["meta"]) as txn:
                data = txn.get(id_bytes(fov_id))
            self._meta[fov_id] = FovMeta.model_validate_json(data) if data is not None else None
        return self._meta[fov_id]

    def read(self, fov_id, channels, y, x, h, w):
        """(len(channels), h, w) uint16: the window [y, y + h) x [x, x + w) of each channel of a field of view,
        stitched from its tiles (one read transaction). The window must lie inside the true shape."""
        env = self._open()
        meta = self.meta(fov_id)
        if meta is None:
            raise KeyError(f"tile store {self.path}: no field of view {fov_id}")
        if y < 0 or x < 0 or y + h > meta.height or x + w > meta.width:
            raise ValueError(f"{meta.name}: window ({y}, {x}, {h}, {w}) outside {meta.height} x {meta.width}")
        T = meta.tile
        i0, i1, j0, j1 = y // T, (y + h - 1) // T, x // T, (x + w - 1) // T
        out = np.empty((len(channels), h, w), np.uint16)
        block = np.empty(((i1 - i0 + 1) * T, (j1 - j0 + 1) * T), np.uint16)
        with env.begin(db=self._dbs["tiles"], buffers=True) as txn:
            for c, channel in enumerate(channels):
                for i in range(i0, i1 + 1):
                    for j in range(j0, j1 + 1):
                        data = txn.get(tile_key(fov_id, int(channel), i, j))
                        if data is None:
                            raise KeyError(f"tile store {self.path}: {meta.name} has no tile {(int(channel), i, j)}")
                        block[(i - i0) * T:(i - i0 + 1) * T, (j - j0) * T:(j - j0 + 1) * T] = decode_tile(data, T)
                out[c] = block[y - i0 * T:y - i0 * T + h, x - j0 * T:x - j0 * T + w]
        return out
