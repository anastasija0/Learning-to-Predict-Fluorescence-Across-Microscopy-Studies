import bisect
import hashlib
import json
import os
import shutil
import struct
import threading
import time
import zlib
from collections import namedtuple
from contextlib import nullcontext
from pathlib import Path

from scraping.config import KEEP_FREE
from scraping.pipeline.locks import HOST, TOKEN

CHUNK = 1 << 18                  # bytes read at a time; also bounds what one decompress call can produce
END = b"PK\x05\x06"               # end of central directory record
END64_LOCATOR = b"PK\x06\x07"     # points at the ZIP64 end record, which has the values too large for END
END64 = b"PK\x06\x06"
CENTRAL = b"PK\x01\x02"           # one central directory entry per file
LOCAL = b"PK\x03\x04"             # the header in front of each file's data
STORED, DEFLATED = 0, 8
UNZIPPED = ".unzipped"            # a manifest per zip deleted after unzipping: what was in it
PREAD = hasattr(os, "pread")      # POSIX

Entry = namedtuple("Entry", "raw_name offset csize usize method crc flags")


class BadArchive(Exception):
    pass


class NoSpace(Exception):
    pass


def parts(archive):
    archive, found = Path(archive), []
    while (part := archive.with_suffix(f".z{len(found) + 1:02d}")).exists():
        found.append(part)
    return [*found, archive]


class Parts:

    def __init__(self, paths):
        self.files, self.starts, self.size = [], [], 0
        try:
            for path in paths:
                self.files.append(open(path, "rb"))
                self.starts.append(self.size)
                self.size += os.fstat(self.files[-1].fileno()).st_size
        except BaseException:
            self.close()
            raise
        self.lock = threading.Lock()

    def read_at(self, position, n):
        # os.pread reads at a position without moving a shared one, so the worker threads read the same zip at
        # the same time (without it, one at a time: seek and read under the lock)
        out = bytearray()
        with self.lock if not PREAD else nullcontext():
            while n > 0:
                i = bisect.bisect_right(self.starts, position) - 1
                end = self.starts[i + 1] if i + 1 < len(self.starts) else self.size
                want = min(n, end - position)
                if PREAD:
                    data = os.pread(self.files[i].fileno(), want, position - self.starts[i])
                else:
                    self.files[i].seek(position - self.starts[i])
                    data = self.files[i].read(want)
                if not data:
                    raise EOFError(f"read past the end of the archive (at byte {position} of {self.size})")
                out += data
                position += len(data)
                n -= len(data)
        return bytes(out)

    def close(self):
        for f in self.files:
            f.close()


def zip64(extra, usize, csize, offset, disk):
    # a value too large for its field is 0xFF.. there and given in the ZIP64 extra field, in this order
    p = 0
    while p + 4 <= len(extra):
        tag, size = struct.unpack_from("<HH", extra, p)
        if tag == 1:
            q = p + 4
            if usize == 0xFFFFFFFF:
                usize, q = struct.unpack_from("<Q", extra, q)[0], q + 8
            if csize == 0xFFFFFFFF:
                csize, q = struct.unpack_from("<Q", extra, q)[0], q + 8
            if offset == 0xFFFFFFFF:
                offset, q = struct.unpack_from("<Q", extra, q)[0], q + 8
            if disk == 0xFFFF:
                disk = struct.unpack_from("<L", extra, q)[0]
            break
        p += 4 + size
    return usize, csize, offset, disk


class Archive:
    def __init__(self, path):
        self.path = Path(path)
        self.data = Parts(parts(self.path))
        try:
            self.entries = self.read_central_directory()
        except BaseException:
            self.data.close()
            raise

    def fail(self, what):
        raise BadArchive(f"{self.path.name}: {what}")

    def at(self, disk, offset):
        # position in the joined parts of `offset` on part number `disk`
        if disk >= len(self.data.starts):
            self.fail(f"refers to part {disk + 1}, but only {len(self.data.starts)} parts are here")
        return self.data.starts[disk] + offset

    def read_central_directory(self):
        data = self.data
        tail_at = max(0, data.size - (22 + 0xFFFF + 20))          # END, the longest comment, the ZIP64 locator
        tail = data.read_at(tail_at, data.size - tail_at)

        def is_end(i):                                            # an END whose comment runs to the end of the file
            return i + 22 <= len(tail) and i + 22 + struct.unpack_from("<H", tail, i + 20)[0] == len(tail)

        at = tail.rfind(END)
        while at >= 0 and not is_end(at):
            at = tail.rfind(END, 0, at)
        if at < 0:
            self.fail("no end of central directory: not a zip file, or an incomplete download")
        _, disk, cd_disk, _, count, cd_size, cd_offset, _ = struct.unpack_from("<4s4H2LH", tail, at)
        disks = disk + 1
        if at >= 20 and tail[at - 20:at - 16] == END64_LOCATOR:
            _, end64_disk, end64_offset, disks = struct.unpack_from("<4sLQL", tail, at - 20)
            record = data.read_at(self.at(end64_disk, end64_offset), 56)
            if record[:4] != END64:
                self.fail("damaged ZIP64 end record")
            *_, cd_disk, _, count, cd_size, cd_offset = struct.unpack("<4sQ2H2L4Q", record)
        if disks != len(data.starts):
            self.fail(f"made of {disks} parts, but {len(data.starts)} are here (missing .z.. files?)")

        directory, entries, p = data.read_at(self.at(cd_disk, cd_offset), cd_size), {}, 0
        for _ in range(count):
            if directory[p:p + 4] != CENTRAL:
                self.fail("damaged central directory")
            (_, _, _, flags, method, _, _, crc, csize, usize,
             name_len, extra_len, comment_len, disk, _, _, offset) = struct.unpack_from("<4s6H3L5H2L", directory, p)
            raw = directory[p + 46:p + 46 + name_len]
            extra = directory[p + 46 + name_len:p + 46 + name_len + extra_len]
            usize, csize, offset, disk = zip64(extra, usize, csize, offset, disk)
            name = raw.decode("utf-8" if flags & 0x800 else "cp437")
            entries[name] = Entry(raw, self.at(disk, offset), csize, usize, method, crc, flags)
            p += 46 + name_len + extra_len + comment_len
        return entries

    def members(self):
        return [name for name in self.entries if not name.endswith("/")]

    def extract(self, name, dest):
        # unzip one file to dest, checked against the zip's CRC-32; returns its SHA-256, computed on the way
        entry = self.entries.get(name)
        if entry is None:
            self.fail(f"has no file {name!r}")
        if entry.flags & 1:
            self.fail(f"{name} is encrypted")
        if entry.method not in (STORED, DEFLATED):
            self.fail(f"{name} uses compression method {entry.method}, which this reader doesn't support")
        header = self.data.read_at(entry.offset, 30)
        name_len, extra_len = struct.unpack_from("<HH", header, 26)
        if header[:4] != LOCAL or self.data.read_at(entry.offset + 30, name_len) != entry.raw_name:
            self.fail(f"{name}: no matching file header where the central directory points (damaged, or a part is wrong)")

        start = entry.offset + 30 + name_len + extra_len
        inflate = zlib.decompressobj(-zlib.MAX_WBITS) if entry.method == DEFLATED else None
        crc = size = 0
        digest = hashlib.sha256()
        with open(dest, "wb") as out:
            for position in range(start, start + entry.csize, CHUNK):
                chunk = self.data.read_at(position, min(CHUNK, start + entry.csize - position))
                if inflate:
                    chunk = inflate.decompress(chunk)
                size += len(chunk)
                if size > entry.usize:
                    break                                         # damaged: stop before writing more than promised
                crc = zlib.crc32(chunk, crc)
                digest.update(chunk)
                out.write(chunk)
            if inflate and size <= entry.usize:
                rest = inflate.flush()
                size, crc = size + len(rest), zlib.crc32(rest, crc)
                digest.update(rest)
                out.write(rest)
        if size != entry.usize or crc != entry.crc or (inflate and not inflate.eof):
            self.fail(f"{name} is damaged (its size or CRC-32 doesn't match the central directory); "
                      "delete the zip and rerun to download it again")
        return digest.hexdigest()

    def close(self):
        self.data.close()


OPEN, OPEN_LOCK = {}, threading.Lock()


def archive(path):
    path = Path(path)
    with OPEN_LOCK:
        if path not in OPEN:
            OPEN[path] = Archive(path)
        return OPEN[path]


def split(rel_path):
    # 'Study_01.zip/Study_01/image_0_BF_z0.ome.tiff' -> ('Study_01.zip', 'Study_01/image_0_BF_z0.ome.tiff');
    # a file that isn't in a zip (README.md) -> (None, 'README.md')
    first, _, inner = rel_path.partition("/")
    return (first, inner) if inner and first.lower().endswith(".zip") else (None, rel_path)


def inside(rel_path):
    # where the file ends up in the folder the zips are in: as unzipping them there would put it
    return split(rel_path)[1]


def forget(path):
    # close a zip this process has open, before deleting it
    with OPEN_LOCK:
        opened = OPEN.pop(Path(path), None)
    if opened:
        opened.close()


def manifest(folder, zip_name):
    # what the zip contained, once it has been unzipped and deleted; None while the zip is here (or never was)
    try:
        return json.loads((Path(folder) / UNZIPPED / f"{zip_name}.json").read_text())
    except (OSError, ValueError):
        return None


def members(folder, zip_name):
    # {path inside the zip: size} of every file in it: from the zip, or from its manifest once it's deleted
    for _ in range(2):
        if (listed := manifest(folder, zip_name)) is not None:
            return listed["files"]
        try:
            entries = archive(Path(folder) / zip_name).entries
            return {name: entry.usize for name, entry in entries.items() if not name.endswith("/")}
        except FileNotFoundError:
            continue                              # deleted by another run just now: its manifest is there
    raise BadArchive(f"{zip_name}: neither the zip nor its manifest ({UNZIPPED}/{zip_name}.json) is in {folder}")


def delete(folder, zip_name, files=None):
    # Delete a zip (all its parts) whose files are all unzipped. With `files`, write its manifest first, so that
    # a crash in between can't lose them: the zip is then never downloaded again, and other machines sharing
    # the folder still know what was in it. Returns the bytes freed.
    folder = Path(folder)
    if files is not None:
        (folder / UNZIPPED).mkdir(exist_ok=True)
        target = folder / UNZIPPED / f"{zip_name}.json"
        temporary = target.with_name(f"{target.name}.{TOKEN}.part")
        temporary.write_text(json.dumps({"zip": zip_name, "deleted": time.strftime("%Y-%m-%d %H:%M:%S"),
                                         "by": HOST, "files": files}, indent=0))
        temporary.replace(target)
    forget(folder / zip_name)
    freed = 0
    for part in parts(folder / zip_name):
        try:
            freed += part.stat().st_size
            part.unlink()
        except FileNotFoundError:
            pass                                  # deleted by another run at the same time
    return freed


def unzip(folder, rel_path, dest):
    # make sure the file rel_path of the zips in `folder` is unzipped at dest, where it stays. Returns its SHA-256
    # when it unzipped it now, None when it was there already
    zip_name, member = split(rel_path)
    if zip_name is None:
        return None                               # not in a zip: downloaded straight to dest already
    sizes = members(folder, zip_name)
    if member not in sizes:
        raise BadArchive(f"{zip_name}: has no file {member!r}")
    size = sizes[member]
    if dest.exists() and dest.stat().st_size == size:
        return None                               # unzipped before, by this run or another machine's
    if manifest(folder, zip_name) is not None:
        raise BadArchive(f"{member} is missing, but {zip_name} was deleted after unzipping: delete "
                         f"{UNZIPPED}/{zip_name}.json in {folder} and rerun to download the zip again")
    free = shutil.disk_usage(folder).free
    if free - size < KEEP_FREE:
        raise NoSpace(f"unzipping {member} would leave less than {KEEP_FREE / 1e9:.0f} GB free in {folder} "
                      f"({free / 1e9:.1f} GB free)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.{TOKEN}.part")    # this run's own: two machines unzipping it don't mix
    try:
        checksum = archive(Path(folder) / zip_name).extract(member, part)    # checked against the zip's CRC-32
        part.replace(dest)                        # atomic: dest is always a whole, checked file
        return checksum
    finally:
        part.unlink(missing_ok=True)              # still there only if something failed
