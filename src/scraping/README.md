# `scraping/`: getting the data into the catalog

Downloads both datasets, reads each image's metadata and pixel statistics into the catalog (`data/lmc.db`), and
keeps track of what is done, so every command can be stopped (Ctrl+C) and rerun to continue.

## Setup

1. Install the package (`pip install -e .` from the repository folder is enough for the scraper). Python's `sqlite3`
   module must be there: `python3 -c "import sqlite3"` prints nothing. The `sqlite3` command-line tool is optional,
   to look inside the catalog (`sudo apt install sqlite3`, `winget install SQLite.SQLite`).
2. `python3 -m catalog.db` creates the catalog with its tables and views (safe to rerun; `data/` isn't in git, so each
   machine has its own).
3. Light My Cells 1 only: connect rclone to Google Drive once, `bash scripts/drive_setup.sh` (Windows:
   `powershell -ExecutionPolicy Bypass -File .\scripts\drive_setup.ps1`). In the wizard: `n` for a new remote, name
   it (e.g. `google_drive`), choose `drive`, keep the defaults, log in through the browser. `rclone lsd google_drive:`
   then lists your Drive's folders.

## Light My Cells 2 (the organisers' Seafile share, 563 GB)

```bash
nohup python3 -m scraping.fetch_lmc2 > lmc2.log 2>&1 &   # in the background: survives the SSH session
tail -f lmc2.log                                           # progress
pkill -INT -f scraping.fetch_lmc2                          # stop; rerun the nohup line to continue
```

What it does with each zip (some studies come in parts, `Study_26.z01`, `.z02`, `.zip`, read without 7-Zip):
- downloads it (a broken download resumes) while earlier ones are being unzipped;
- unzips every file into `data/LMC_2026/Study_XX/` and records it in the catalog (source `LMC_2026`), with its
  metadata and pixel statistics; a file's `location` is its unzipped path, its `rel_path` names the zip;
- then deletes the zip, after saving its file list in `.unzipped/` so it is never downloaded again (to download it
  again, delete that file). A zip with failed files is kept, to retry them (`python3 -m scraping.fetch --source
  LMC_2026` unzips and reads downloaded zips without downloading). Unzipped files are never changed or deleted.

It needs about 680 GB free where the zips go: 563 GB unzipped, plus the zips waiting (the largest, Study_27, is
113 GB); about 1.13 TB with `--keep-zips`. It stops rather than leave less than 5 GB.

| `scraping.fetch_lmc2` option | What |
|---|---|
| `--study 1` | only `Study_01.zip` (repeatable); `--study 1` (0.7 GB) is a good try-out |
| `--zips DIR` | where zips are downloaded and unzipped (default: `LMC2_ZIPS`) |
| `--keep-zips` | keep each zip after unzipping |
| `--download-workers 2` | zips downloaded at once (at most 2: it's the organisers' server) |
| `--workers N`, `--processes N`, `--limit N` | as for `scraping.fetch` below |
| `--share URL` | another Seafile share link |

**Workers.** `--workers` threads unzip files (several at once from the same zip, hashing them on the way) and
`--processes` processes read the images; one writer thread records many finished files per transaction. Each `done`
line gives the seconds of the three steps (`unzip`, `read`, `db`): the largest is what limits the run.

**Folder check.** At the start, every 30 minutes and at the end, the folder is compared with the catalog and set
right where possible (missing files put back, finished files marked, locations corrected, leftovers of crashed
runs removed); what can't be accounted for is reported. On its own: `python3 -m scraping.lmc2.check --zips data/LMC_2026`.

**Several machines** sharing a folder (RCP pods on `/scratch`) can download together: each runs from its own copy
of the repository, so each has its own `data/lmc.db`, with `--zips` on the shared folder. Lock files in
`<zips>/.locks` give each zip to one machine (at most 2 downloads over all machines); a crashed machine's zips are
taken over after 5 minutes. SQLite can't be shared between machines, so the scrapers refuse to start when another
machine uses the same `data/lmc.db`. [`catalog/`](../catalog/README.md#merging-catalogs) merges the catalogs afterwards.

## Light My Cells 1 (BioImage Archive, S-BIAD1047)

```bash
python3 -m scraping.index_archive        # list every file of the study in the catalog (safe to rerun)
python3 -m scraping.fetch --remote "google_drive:ML - second project/data"   # download, read, upload to Drive
```

Each file ends up at `<remote folder>/S-BIAD1047/<its path in the archive>`.

| `scraping.fetch` option | What |
|---|---|
| `--remote "google_drive:ML - second project/data"` | where files end up: an rclone destination or a local folder (default: `LMC_REMOTE`) |
| `--no-upload` | keep only the metadata, delete each image after reading it |
| `--study 24` | only this study (repeatable) |
| `--limit 100` | stop after 100 files (a try-out) |
| `--workers 16` | files processed at once (default: 2 per process, at least 16) |
| `--processes 8` | processes reading the images (default: the CPUs here but 2; fewer if memory runs out or others need the CPUs, 0 = in the worker threads) |
| `--stale-after 30` | minutes before the janitor cleans a leftover in staging |
| `--staging DIR` | temporary download folder (default: `LMC_STAGING`) |
| `--source LMC_2026` | unzip and read Light My Cells 2 zips already downloaded, without downloading |

- A file already on Drive isn't downloaded from the archive again: it is copied from Drive only to read its metadata.
- A dropped connection is retried on the spot (3 tries); a file that still fails is marked `failed` and retried after
  all the others (3 attempts in all).
- Uploads go through one `rclone rcd` process for the whole run (its messages: `data/rclone.log`).
- A background janitor finishes leftovers in `data/staging`: saves their statistics, uploads and deletes them.

## Checks and look-ups

```bash
python3 -m scraping.lmc2.check --zips data/LMC_2026          # compare the LMC2 folder with the catalog, set right
python3 -m scraping.extract.metadata path/to/image.ome.tiff  # print what is read from one image
python3 -m scraping.lmc2.seafile                             # list the LMC2 share: folders, files, sizes
sqlite3 data/lmc.db "SELECT status, count(*) FROM files GROUP BY status"   # files per status
```

At the end of a run the scrapers parse the organisers' `Study_XX_best_focus.tsv` files into the catalog's `focus`
table (the images' OME-XML has no best focus); `python3 -m catalog.focus` rebuilds it.

## Files

| Path | What |
|---|---|
| `index_archive.py`, `fetch.py`, `fetch_lmc2.py` | the commands |
| `config.py` | defaults: workers, staging, remote (paths and remote from `.env`) |
| `archive/` | BioImage Archive: listing, indexing, downloads |
| `lmc2/` | Light My Cells 2: Seafile share (`seafile.py`, `share.py`), zips, indexing, folder check, tidying |
| `extract/` | OME-XML metadata (`ome.py`), pixel statistics (`stats.py`), what is stored per file (`metadata.py`) |
| `pipeline/` | the worker pool, work queue (`rows.py`), locks between machines, rclone uploads, janitor, progress |
