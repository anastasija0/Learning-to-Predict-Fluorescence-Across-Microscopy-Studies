from dataclasses import dataclass, field
from pathlib import Path

from scraping.config import STALE_AFTER
from scraping.extract import metadata
from scraping.lmc2 import zips
from scraping.pipeline.sync import Budget


@dataclass(frozen=True)
class Job:
    remote: str
    staging: Path
    upload: bool = True
    on_remote: frozenset = frozenset()
    budget: Budget = field(default_factory=lambda: Budget(None))
    stale_after: float = STALE_AFTER
    rclone: object = None                         # the running Rclone daemon (remote.Rclone), None without uploads
    sources: tuple = ()                           # the sources this run works on; the janitor stays out of the others
    processes: object = None                      # ProcessPoolExecutor reading the images, None: in the calling thread
    kept: dict = field(default_factory=dict)      # local sources: source_id -> folder their files are unzipped into
                                                  # and kept (never uploaded or deleted)
    writer: object = None                         # writer.Writer recording the kept files, many per transaction

    def measure(self, path, checksum=None):
        # threads share one CPU core for Python code (the GIL); the worker processes each have their own
        if self.processes is None:
            return metadata.measure(path, checksum)
        return self.processes.submit(metadata.measure, str(path), checksum).result()

    def keeps(self, row):
        return row["source_id"] in self.kept

    def file_path(self, row):
        # where the file is while it's processed: in staging, or for a kept source where it stays
        if self.keeps(row):
            return self.kept[row["source_id"]] / zips.inside(row["rel_path"])
        return self.staging / row["source_id"] / row["rel_path"]

    def remote_rel(self, row):
        return f"{row['source_id']}/{row['rel_path']}"

    def drive_path(self, row):
        return f"{self.remote}/{self.remote_rel(row)}"

    def location(self, row):
        return self.drive_path(row) if self.upload else None

    def is_on_remote(self, row):
        return (row["source_id"], row["rel_path"]) in self.on_remote
