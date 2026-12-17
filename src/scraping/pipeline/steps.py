import time
from concurrent.futures.process import BrokenProcessPool
from urllib.parse import quote

from scraping.archive.download import download
from scraping.extract import metadata
from scraping.lmc2 import zips
from scraping.pipeline import rows
from scraping.pipeline.log import say
from scraping.pipeline.sync import STOP


def fill_row(con, job, file_id, path):
    size, checksum, info = job.measure(path)      # in a worker process: several images are read at once
    with con:                                     # commits at the end, rolls back on an error
        rows.mark_extracted(con, file_id, size, checksum)
        metadata.write(con, file_id, info)


def read_kept(job, row, path, times):
    # a kept file (LMC2): unzipped next to its zip, where it stays, and read. Returns (size, sha256, info) for the
    # database writer; times gets the seconds of both steps
    started = time.monotonic()
    checksum = zips.unzip(job.kept[row["source_id"]], row["rel_path"], path)     # SHA-256 if unzipped now
    unzipped = time.monotonic()
    measured = job.measure(path, checksum)        # in a worker process: several images are read at once
    times["unzip"], times["read"] = unzipped - started, time.monotonic() - unzipped
    return measured


def fetch_one(con, job, row, path):
    # a file that isn't kept: from Drive or the archive, then recorded (finish() uploads it and marks it done).
    # Returns True when the remote already has the file, so it isn't uploaded again
    if job.is_on_remote(row):
        try:                                      # already on Drive: read its metadata from that copy
            job.rclone.pull(job.remote, job.remote_rel(row), path)
            fill_row(con, job, row["file_id"], path)
            return True
        except BrokenProcessPool:
            raise
        except Exception as error:                # unreadable copy: get it from the source, upload over it
            say("drive", f"copy of {row['rel_path']} unusable ({error}), downloading it from the archive instead")
            path.unlink(missing_ok=True)
    download(row["base"] + quote(row["rel_path"]), path, STOP)
    fill_row(con, job, row["file_id"], path)
    return False


def finish(con, job, row, path, on_remote=False):
    if (job.keeps(row) or (job.upload and not on_remote)) and not path.is_file():
        rows.mark_failed(con, row["file_id"], f"extracted file missing before finalization: {path}")
        return
    if job.keeps(row):                            # kept where it is (for training): no upload, never deleted
        rows.mark_done(con, row["file_id"], str(path))
        return
    if job.upload and not on_remote:
        job.rclone.upload(path, job.remote, job.remote_rel(row))
    else:
        path.unlink(missing_ok=True)              # not kept, or the remote already has this file
    rows.mark_done(con, row["file_id"], job.location(row))
