import multiprocessing
import os
import signal
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import nullcontext
from pathlib import Path

from scraping.config import PROGRESS_EVERY, RCLONE_LOG, REMOTE, SPARE_CPUS, STAGING, STALE_AFTER, WORKERS
from scraping.pipeline import janitor, rows
from scraping.pipeline.job import Job
from scraping.pipeline.log import duration, say
from scraping.pipeline.progress import Progress
from scraping.pipeline.remote import Rclone, list_files
from scraping.pipeline.steps import finish
from scraping.pipeline.sync import STOP, Budget
from scraping.pipeline.worker import Feed, label, work
from scraping.pipeline.writer import Writer


def files_on_remote(remote, sources):
    say("run", f"listing the files already on {remote}, this can take a minute ...")
    found = list_files(remote, sources)
    say("run", f"{len(found)} files already on {remote}")
    return frozenset(found)


def finish_leftovers(con, job):
    leftovers = rows.extracted(con, job.sources)
    if leftovers:
        say("run", f"finishing {len(leftovers)} files left over from the last run")
    for row in leftovers:
        finish(con, job, row, job.file_path(row), job.is_on_remote(row))


def wait_for(futures, progress):
    try:
        remaining = set(futures)
        while remaining:                          # wake up every second, so Ctrl+C is noticed at once
            finished, remaining = wait(remaining, timeout=1, return_when=FIRST_COMPLETED)
            for future in finished:
                future.result()                   # re-raises a failed upload from a worker
            progress.tick()
    except BaseException:                         # Ctrl+C, a failed upload, or a bug in a worker
        STOP.set()                                # the others finish their current file, then stop
        say("run", "stopping: workers finish the file they are on ...")
        raise


def ignore_ctrl_c():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def image_readers(processes):
    # Worker processes that read the images (metadata.measure), so they use several CPU cores: the worker
    # threads share one for Python code (the GIL). "spawn": each starts fresh and opens its own files, where a
    # forked process would share the files the parent has open. They ignore Ctrl+C; the run stops them once
    # their image is done.
    if not processes:
        return nullcontext()
    return ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"), initializer=ignore_ctrl_c)


def available_cpus():
    """CPUs this process may use: its CPU affinity, within a container's CPU quota (cgroup v2 or v1)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:                        # not Linux
        n = os.cpu_count() or 1
    for quota_file, period_file in (("/sys/fs/cgroup/cpu.max", None),
                                    ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            if period_file is None:
                quota, period = Path(quota_file).read_text().split()
            else:
                quota, period = Path(quota_file).read_text().strip(), Path(period_file).read_text().strip()
            if quota not in ("max", "-1"):
                n = min(n, max(1, int(int(quota) / int(period))))
            break
        except (OSError, ValueError):
            continue
    return n


def default_counts(workers=None, processes=None):
    """(worker threads, image-reading processes): processes all CPUs here but SPARE_CPUS, threads 2 per process
    (each one unzips or writes the database while another's image is read), at least WORKERS."""
    if processes is None:
        processes = max(1, available_cpus() - SPARE_CPUS)
        if workers is not None:
            processes = min(processes, workers)
    if workers is None:
        workers = max(WORKERS, 2 * processes)
    return workers, processes


def kept_sources(con, sources):
    # local sources (the LMC2 zips): their files are unzipped into the zips' folder and stay there
    return {row["source_id"]: Path(row["base"])
            for row in con.execute("SELECT source_id, base FROM sources WHERE kind = 'local'")
            if row["source_id"] in sources}


def run(remote=REMOTE, limit=None, staging=STAGING, upload=True, workers=None, studies=None,
        stale_after=STALE_AFTER, sources=None, more=None, processes=None, wake=None):
    # workers: worker threads and processes: worker processes reading the images (0: the threads read them);
    # both fixed for the whole run, None: from the CPUs here (default_counts). sources: only the files of these
    # sources (default: all).
    # more(stopped): when set, called whenever nothing is left to do; it waits until more files are listed
    # (returns True) or no more will be (False), or until stopped() (returns None). wake: an Event to set
    # after listing or putting back files, so the workers look again
    staging = Path(staging).resolve()
    workers, processes = default_counts(workers, processes)
    con = rows.open_db()
    sources = tuple(sources or rows.source_ids(con))
    kept = kept_sources(con, sources)
    uploaded = tuple(source for source in sources if source not in kept)
    upload = upload and bool(uploaded)            # kept files are never uploaded
    say("run", f"sources: {', '.join(sources)}")
    for source, folder in kept.items():
        say("run", f"kept:    {source} files are unzipped into {folder} and stay there")
    if uploaded:
        say("run", f"remote:  {remote if upload else 'none, --no-upload keeps only the metadata'}")
        say("run", f"staging: {staging}")
    say("run", f"workers: {workers} threads" + (f" and {processes} processes reading the images" if processes else "")
               + f", fixed for the whole run; limit: {limit or 'none'}")
    on_remote = files_on_remote(remote, uploaded) if upload else frozenset()    # listed once here, not one rclone call per file
    with image_readers(processes) as readers, \
            (Rclone(RCLONE_LOG) if upload else nullcontext()) as rclone:     # one rclone for all uploads
        writer = Writer().start() if kept else None     # kept files: recorded many per transaction
        job = Job(remote=remote, staging=staging, upload=upload, on_remote=on_remote, budget=Budget(limit),
                  stale_after=stale_after, rclone=rclone, sources=sources, processes=readers, kept=kept,
                  writer=writer)
        finish_leftovers(con, job)
        todo = rows.studies_to_do(con, studies, sources=sources)
        say("run", f"{sum(study['n'] for study in todo)} files to do, {workers} at a time: "
                   + ", ".join(f"{label(study)} {study['n']}" for study in todo))
        progress = Progress(con, PROGRESS_EVERY, sources)
        feed = Feed(job, studies, more, wake)
        try:
            with janitor.running(job), ThreadPoolExecutor(max_workers=workers, thread_name_prefix="worker") as pool:
                wait_for([pool.submit(work, job, feed) for _ in range(workers)], progress)
        finally:
            try:
                if writer is not None:
                    writer.close()                # commits what the workers handed over last
            finally:
                progress.report(final=True)
                say("run", f"took {duration(progress.elapsed())}")
