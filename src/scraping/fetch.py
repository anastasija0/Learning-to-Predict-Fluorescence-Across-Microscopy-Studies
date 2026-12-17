import argparse
from concurrent.futures.process import BrokenProcessPool

from catalog.db import DB_PATH
from scraping.config import ACCESSION, LMC2_SOURCE, REMOTE, SPARE_CPUS, STAGING, STALE_AFTER, WORKERS
from scraping.lmc2 import zips
from scraping.lmc2.index import sync_focus
from scraping.pipeline.locks import one_machine
from scraping.pipeline.remote import RcloneError
from scraping.pipeline.runner import run


def parse_args():
    parser = argparse.ArgumentParser(description="Download listed files, fill their rows, move them to Drive.")
    parser.add_argument("--remote", default=REMOTE,
                        help=f"where the files end up: any rclone destination or local folder (default {REMOTE})")
    parser.add_argument("--staging", default=STAGING, help=f"temporary download folder (default {STAGING})")
    parser.add_argument("--no-upload", action="store_true",
                        help="keep only the metadata: delete each image right after filling its row")
    parser.add_argument("--limit", type=int, help="stop after this many files (all workers together)")
    parser.add_argument("--workers", type=int, default=WORKERS,
                        help=f"files processed at the same time (default {WORKERS})")
    parser.add_argument("--study", type=int, action="append", help="only this study number (repeatable)")
    parser.add_argument("--source", action="append",
                        help=f"only the files of this source (repeatable; default {ACCESSION}). {LMC2_SOURCE}: unzips "
                             f"the zips scraping.fetch_lmc2 downloaded next to them, where they stay, without "
                             f"downloading more")
    parser.add_argument("--processes", type=int,
                        help=f"processes reading the images, fixed for the whole run (default: the CPUs here but "
                             f"{SPARE_CPUS}, at most --workers; 0: the worker threads read them)")
    parser.add_argument("--stale-after", type=float, default=STALE_AFTER / 60,
                        help=f"minutes a file may sit in staging before the janitor cleans it up "
                             f"(default {STALE_AFTER // 60})")
    return parser.parse_args()


def main():
    args = parse_args()
    with one_machine(DB_PATH):                    # SQLite can't be shared between machines
        try:
            run(remote=args.remote, limit=args.limit, staging=args.staging, upload=not args.no_upload,
                workers=args.workers, studies=args.study, stale_after=args.stale_after * 60,
                sources=args.source or [ACCESSION], processes=args.processes)
            sync_focus()                          # best_focus.tsv files may have been read in this run
        except KeyboardInterrupt:
            raise SystemExit("\nStopped. Everything recorded so far is kept; rerun to continue.") from None
        except (BrokenProcessPool, zips.NoSpace) as error:
            raise SystemExit(f"\n{error}") from None
        except RcloneError as error:
            raise SystemExit(f"\nUpload to Drive failed: {error}\n"
                             f"The file waits in {args.staging}; rerun to retry.") from None


if __name__ == "__main__":
    main()
