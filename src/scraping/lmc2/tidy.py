from pathlib import Path

from scraping.config import LMC2_SOURCE
from scraping.lmc2 import zips
from scraping.pipeline import rows
from scraping.pipeline.log import say


def delete_unzipped(folder, final=False, source_id=LMC2_SOURCE):
    # Delete each zip in `folder` whose files are all unzipped and in the database (status done). The unzipped
    # files stay. A zip with failed files is kept, to retry them from it; `final` says which, at the end of a run.
    folder = Path(folder)
    con = rows.open_db()
    try:
        counts = con.execute("""SELECT substr(rel_path, 1, instr(rel_path, '/') - 1) AS zip, count(*) AS n,
                                       sum(status = 'done') AS done, sum(status = 'failed') AS failed
                                FROM files WHERE source_id = ? AND instr(rel_path, '.zip/') > 0
                                GROUP BY zip""", (source_id,)).fetchall()
    finally:
        con.close()
    for row in counts:
        name = row["zip"]
        if not (folder / name).exists():
            continue                              # not downloaded yet, or deleted already
        if zips.manifest(folder, name) is not None:
            zips.delete(folder, name)             # unzipped, but the deletion didn't finish (crash, other machine)
            continue
        if row["done"] < row["n"]:
            if final and row["failed"]:
                say("tidy", f"keeping {name}: {row['failed']} of its {row['n']} files failed (see the error column); "
                            f"rerun to retry them")
            continue
        sizes = zips.members(folder, name)
        missing = [member for member, size in sizes.items()
                   if not ((path := folder / member).exists() and path.stat().st_size == size)]
        if len(sizes) != row["n"] or missing:
            say("tidy", f"keeping {name}: " + (f"{len(missing)} of its unzipped files are missing, e.g. {missing[0]}"
                                               if missing else f"the database lists {row['n']} of its {len(sizes)} files"))
            continue
        try:
            freed = zips.delete(folder, name, sizes)
        except OSError as error:                  # e.g. still open on another machine (Windows): next time
            say("tidy", f"could not delete {name} yet: {error}")
            continue
        say("tidy", f"deleted {name} ({freed / 1e9:.2f} GB): all {row['n']} files are unzipped and in the database")
