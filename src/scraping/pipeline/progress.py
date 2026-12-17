import time

from scraping.pipeline import rows
from scraping.pipeline.log import duration, say


class Progress:
    def __init__(self, con, every, sources=None):
        self.con, self.every, self.sources = con, every, sources
        self.started = self.reported = time.monotonic()
        self.done_before = rows.totals(con, sources=sources)["done"]

    def elapsed(self):
        return time.monotonic() - self.started

    def tick(self):
        if time.monotonic() - self.reported >= self.every:
            self.report()

    def report(self, final=False):
        self.reported = time.monotonic()
        totals = rows.totals(self.con, sources=self.sources)
        new = totals["done"] - self.done_before
        rate = new / self.elapsed() if self.elapsed() else 0
        percent = 100 * totals["done"] / totals["total"] if totals["total"] else 0
        eta = f", about {duration(totals['to_do'] / rate)} left" if rate and totals["to_do"] else ""
        say("summary" if final else "progress",
            f"{totals['done']}/{totals['total']} done ({percent:.1f}%), {new} in this run "
            f"({rate * 60:.0f}/min over {duration(self.elapsed())}), "
            f"{totals['to_do']} to do, {totals['failed']} failed{eta}")
