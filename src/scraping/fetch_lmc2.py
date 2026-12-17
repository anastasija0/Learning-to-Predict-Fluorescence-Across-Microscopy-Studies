import argparse
import signal
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from catalog.db import DB_PATH
from scraping.config import (DOWNLOAD_WORKERS, KEEP_FREE, LMC2_SOURCE, LMC2_ZIPS, MAX_DOWNLOAD_WORKERS, SPARE_CPUS,
                            WORKERS)
from scraping.lmc2 import index, share, zips
from scraping.lmc2.check import Checker
from scraping.pipeline import rows
from scraping.pipeline.locks import one_machine
from scraping.pipeline.runner import run
from scraping.lmc2.seafile import SHARE_LINK, parse_link


def parse_args():
    parser = argparse.ArgumentParser(description="Download the Light My Cells 2 zips, unzip them next to the zips "
                                                 "and fill the DB. The unzipped images stay; each zip is deleted once "
                                                 "all its files are unzipped and in the DB.")
    parser.add_argument("--share", default=SHARE_LINK, help=f"Seafile share link (default {SHARE_LINK})")
    parser.add_argument("--zips", default=LMC2_ZIPS, help="folder the zips are downloaded to and unzipped in "
                                                          "(default data/LMC_2026)")
    parser.add_argument("--keep-zips", action="store_true",
                        help="keep each zip after unzipping it (by default it's deleted once all its files are "
                             "unzipped and in the database)")
    parser.add_argument("--download-workers", type=int, default=DOWNLOAD_WORKERS,
                        help=f"files downloaded at the same time, at most {MAX_DOWNLOAD_WORKERS}: it's the organisers' "
                             f"server (default {DOWNLOAD_WORKERS})")
    parser.add_argument("--study", type=int, action="append",
                        help="only download Study_N.zip (repeatable). README.md and the study info zip always come; "
                             "every zip already downloaded is processed")
    parser.add_argument("--workers", type=int,
                        help=f"worker threads unzipping files, fixed for the whole run (default: 2 per process, at "
                             f"least {WORKERS})")
    parser.add_argument("--limit", type=int, help="stop after processing this many files")
    parser.add_argument("--processes", type=int,
                        help=f"processes reading the images, fixed for the whole run (default: the CPUs here but "
                             f"{SPARE_CPUS}; 0: the worker threads read them)")
    args = parser.parse_args()
    if not 1 <= args.download_workers <= MAX_DOWNLOAD_WORKERS:
        parser.error(f"--download-workers must be between 1 and {MAX_DOWNLOAD_WORKERS}")
    return args


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    args = parse_args()
    # started with `nohup ... &` from a script, Python ignores SIGINT; make it and SIGTERM stop the run cleanly
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    with one_machine(DB_PATH):                    # other machines may share --zips, but not the database
        fetch(args)


def fetch(args):
    folder = Path(args.zips).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    con = rows.open_db()
    index.register(con, folder)
    con.close()
    server, token = parse_link(args.share)
    downloads = share.Downloader(server, token, share.archives(server, token, args.study), folder,
                                 args.download_workers, KEEP_FREE, on_complete=lambda name: index.add(folder, name),
                                 keep_zips=args.keep_zips)
    downloads.plan()
    checker = Checker(folder, keep_zips=args.keep_zips)
    checker.once()                                # first set right what earlier runs left (a crash, another machine)
    try:
        downloads.start()
        checker.start()                           # then alongside the workers: checks, and deletes finished zips
        run(limit=args.limit, upload=False, workers=args.workers, sources=[LMC2_SOURCE],
            more=downloads.wait_for_more, processes=args.processes, wake=checker.wake)
        checker.close()
        checker.once(final=True)
        index.sync_focus()
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Unzipped images, zips not unzipped yet and partial downloads (.part) are "
                         "kept, everything recorded so far too; rerun to continue.") from None
    except (BrokenProcessPool, zips.NoSpace) as error:
        raise SystemExit(f"\n{error}") from None
    finally:
        checker.close()
        downloads.close()
        downloads.summary()
    if downloads.fatal or downloads.failed:
        raise SystemExit(f"Not all zips were downloaded{f': {downloads.fatal}' if downloads.fatal else ''}. "
                         "Rerun to retry.")


if __name__ == "__main__":
    main()
