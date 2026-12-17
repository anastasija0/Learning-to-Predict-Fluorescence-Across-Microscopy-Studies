# `catalog/`: the dataset's catalog and the machine settings

Everything known about the dataset lives in one SQLite file, `data/lmc.db`: every file of both datasets
(downloaded or not), its metadata and pixel statistics, the best focus of every z-stack, and views that join
them for training. The scraper fills it; preprocessing and training read it.

## Commands

```bash
python3 -m catalog.db        # create the catalog (or bring an existing one up to date); lists tables, views, its path
python3 -m catalog.focus     # rebuild the best-focus table from the organisers' tables; prints its coverage
```

Both are safe to rerun.

### Merging catalogs

Catalogs filled on different machines or in different folders merge into one. Run it on the server (it refuses to
run in a pod):

```bash
python3 -m catalog.merge --out /mnt/lib/scratch/gduric/merged \
    /mnt/lib/scratch/anstojan/ML-Second-Project/data /mnt/lib/scratch/gduric/data   # lmc.db files, or folders holding one
```

`--out` is where the merged catalog goes: a folder (it becomes `<folder>/lmc.db`) or a file ending in `.db`. Before
anything changes, every input and the catalog already at `--out` are backed up into that folder as
`lmc_backup_<time>_<where it was>.db`; a catalog at `--out` is then replaced (to go back, move its backup in place).
The merged catalog gets the group and permissions of the one it replaces (else of the first input), so the other
accounts sharing it keep their access.
The merge reads the backups, so the other inputs are only read once.

A file listed in several catalogs is kept once: the copy that got furthest (done > extracted > pending > failed, then
the one with metadata), ties going to the catalog given first. The first catalog keeps its ids (the tile store and
the run folders refer to files by path, so they don't depend on the order). Sources (their folder) and studies come from the first catalog that has them; the
focus table and the views are rebuilt. Stop the scrapers writing to the inputs first: a catalog at `--out` that
something has open isn't replaced. It prints the files per status of each input and of the result.

## Where things are: `.env`

`settings.py` reads the machine's paths from `.env` at the repository root (template: `.env.example`). Without
it, everything is inside the repository.

| Variable | What | Default |
|---|---|---|
| `LMC_DB_PATH` | the catalog | `data/lmc.db` |
| `LMC_DATA_ROOTS` | image folders for training, `:`-separated (a folder named `S-BIAD1047` / `LMC_2026` only serves that dataset) | none: the catalog's stored locations |
| `LMC_RUNS_DIR` | training runs | `runs` |
| `LMC_CACHE_DIR` | training caches | `data/cache` |
| `LMC_STAGING` | the scraper's temporary downloads | `data/staging` |
| `LMC_REMOTE` | the scraper's rclone destination | `gdrive:LightMyCells` |
| `LMC2_ZIPS` | Light My Cells 2 zips and unzipped images | `data/LMC_2026` |

A variable set in the shell wins over `.env` (`export LMC_SCRATCH=/scratch/anstojan` in an RCP pod), and
`LMC_ENV_FILE=none` ignores the file (on a laptop: `LMC_ENV_FILE=none python3 -m catalog.db`).

## Looking inside

```bash
sqlite3 data/lmc.db "SELECT * FROM progress"                                   # files per source, role, status
sqlite3 data/lmc.db "SELECT * FROM study_summary"                              # per study: size, microscopes, ...
sqlite3 -header -column data/lmc.db "SELECT study_no, modality, label, defocus_um FROM train_pairs LIMIT 10"
```

Without the `sqlite3` tool: `python3 -c "from catalog.db import connect; [print(dict(r)) for r in
connect().execute('SELECT * FROM progress')]"`.

| Table / view | What |
|---|---|
| `files` | one row per file of a source: role (input / target / aux), modality, organelle, z, status, location |
| `file_meta` | metadata (OME-XML) and pixel statistics of each image |
| `file_annotations` | key / values: cell line, organism, vendor metadata |
| `focus` | best-focus z of each channel of each field of view (organisers' `Study_XX_best_focus.tsv`) |
| `catalog` (view) | one row per file with everything to filter on, incl. `focus_z`, `dz`, cleaned `label` |
| `train_pairs` (view) | one row per (input slice, target): what training uses, incl. `defocus_um`, `pixel_size`, `cell_line` |
| `progress`, `study_summary`, `set_summary`, `annotation_keys`, `duplicates` (views) | overviews |

## Files

| File | What |
|---|---|
| `db.py` | `connect()`: opens the catalog, creates tables, recreates the views when `views.sql` changed |
| `schema.sql` | the tables |
| `views.sql` | the views (edit freely: existing catalogs get the new definitions on the next connection) |
| `merge.py` | merges several catalogs into a new one (`python3 -m catalog.merge`) |
| `focus.py` | parses the best-focus tables into `focus` (placeholder zeros and out-of-stack values become unknown) |
| `naming.py` | parses archive paths (`Study_N/image_X_BF_z3.ome.tiff`) into study, image, role, modality, z |
| `settings.py` | the `.env` reader |
