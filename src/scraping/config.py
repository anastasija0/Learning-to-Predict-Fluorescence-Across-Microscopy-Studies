from catalog import settings
from catalog.db import ROOT

ACCESSION = "S-BIAD1047"
# paths and the Drive remote can be set per machine in .env (see src/catalog/settings.py)
STAGING = settings.path("LMC_STAGING", ROOT / "data" / "staging")
RCLONE_LOG = ROOT / "data" / "rclone.log"           # messages of the rclone daemon that does the uploads
REMOTE = settings.get("LMC_REMOTE", "gdrive:LightMyCells")
MAX_ATTEMPTS = 3
WORKERS = 16                              # files processed at the same time, at least (default: 2 per process)
SPARE_CPUS = 2                            # CPUs left to the threads and the rest: processes = CPUs here - this
PROGRESS_EVERY = 30
STALE_AFTER = 30 * 60                     # seconds a file may sit in staging before the janitor takes it
SWEEP_EVERY = 60                          # seconds between the janitor's passes over staging

# Light My Cells 2: zips on the organisers' Seafile share, downloaded and kept here
LMC2_SOURCE = "LMC_2026"                  # source_id of its files in the database
LMC2_ZIPS = settings.path("LMC2_ZIPS", ROOT / "data" / "LMC_2026")
DOWNLOAD_WORKERS = 2                      # files downloaded at the same time
MAX_DOWNLOAD_WORKERS = 2                  # it's the organisers' server: never more than this
KEEP_FREE = 5 * 10**9                     # bytes a download must leave free on the zips' disk (staging, DB, ...)
