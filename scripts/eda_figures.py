"""EDA figures for the report: composition and physical scale of the Light My Cells 2 collection.

Reads only the catalogue (data/lmc.db), never the images: over ssh from the server, the same way as
notebooks/lmc2_exploratory_data_analysis.ipynb, or from a local copy of the server's database.

    python scripts/eda_figures.py --ssh rcp                      # catalogue on the server
    python scripts/eda_figures.py --db data/lmc_server.db        # local copy of the server's lmc.db

Writes vector PDFs sized for one IEEE column (3.5 in) to report/figures/eda/:
  eda_overview.pdf   (a) paired fields per study, by input modality; (b) physical width of a 257-pixel patch
  eda_coverage.pdf   paired fields per input modality and organelle
and prints the numbers the report quotes, so the text can be checked against the figures.
"""

import argparse
import io
import shlex
import sqlite3
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing.images import PIXEL_SIZE_RANGE  # noqa: E402  (pixel sizes outside it are placeholders)

PATCH_PX = 257
TARGET_PIXEL_UM = 0.13  # physical-scale resampling of the final model: a patch then always covers 33 µm

# One row per input or target file of the source. A field of view (FOV) is an acquisition set.
QUERY = """
SELECT s.study_no AS study, a.set_pk AS fov_id, f.role,
       coalesce(f.modality, f.organelle) AS channel, m.phys_x, m.phys_x_unit
FROM files f
JOIN studies s ON s.study_pk = f.study_pk
JOIN acquisition_sets a ON a.set_pk = f.set_pk
LEFT JOIN file_meta m ON m.file_id = f.file_id
WHERE f.source_id = ? AND f.role IN ('input', 'target')
"""

# Runs on the server with its own python3: read-only query, CSV (UTF-8) to stdout.
REMOTE_READER = f"""
import csv, io, sqlite3, sys
from pathlib import Path
db, source = sys.argv[1:]
stream = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="")
out = csv.writer(stream)
with sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True) as con:
    rows = con.execute({QUERY!r}, (source,))
    out.writerow([c[0] for c in rows.description])
    out.writerows(rows)
stream.flush()
"""

# Reference palette (dataviz skill), as in presentation/scripts/make_figures.py: modalities take the first
# three categorical slots in a fixed order; counts use the sequential blue ramp.
MODALITY_COLOR = {"BF": "#257de0", "PC": "#f47230", "DIC": "#00b894"}
ORGANELLES = ["Nucleus", "Mitochondria", "Actin", "Tubulin"]
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.titlecolor": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "pdf.fonttype": 42,          # embed TrueType, so the text stays text in the PDF
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

UNIT_TO_UM = {"µm": 1, "μm": 1, "um": 1, "micron": 1, "nm": 1e-3, "mm": 1e3, "m": 1e6}


def load(args):
    """The catalogue rows of one source, from the server (--ssh) or a local database (--db)."""
    if args.ssh:
        remote = shlex.join(["python3", "-", f"{args.root}/data/lmc.db", args.source])
        result = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", args.ssh, remote],
                                input=REMOTE_READER.encode(), capture_output=True, timeout=600)
        if result.returncode:
            sys.exit(result.stderr.decode(errors="replace") or f"ssh exited with {result.returncode}")
        return pd.read_csv(io.BytesIO(result.stdout), low_memory=False)
    with sqlite3.connect(Path(args.db).resolve().as_uri() + "?mode=ro", uri=True) as con:
        return pd.read_sql_query(QUERY, con, params=(args.source,))


def pixel_size_um(rows):
    """Lateral pixel size in µm; a missing unit means µm (as in the catalogue view), unknown units give NaN."""
    unit = rows.phys_x_unit.fillna("µm").astype(str).str.strip().str.lower().map(UNIT_TO_UM)
    size = pd.to_numeric(rows.phys_x, errors="coerce") * unit
    return size.where(size > 0)


def summarise(planes):
    """Paired fields, their modalities and organelles, and one pixel size per input stack."""
    inputs = planes[planes.role.eq("input")].copy()
    targets = planes[planes.role.eq("target")]
    paired = set(inputs.fov_id) & set(targets.fov_id)        # FOVs with both an input and a target
    modalities = inputs[inputs.fov_id.isin(paired)].drop_duplicates(["fov_id", "channel"])
    labels = targets[targets.fov_id.isin(paired)].drop_duplicates(["fov_id", "channel"])
    inputs["x_um"] = pixel_size_um(inputs)
    stacks = inputs.groupby(["study", "fov_id", "channel"], as_index=False).x_um.median()
    lo, hi = PIXEL_SIZE_RANGE
    stacks["plausible"] = stacks.x_um.between(lo, hi)
    stacks["patch_um"] = PATCH_PX * stacks.x_um
    return inputs, targets, paired, modalities, labels, stacks


def report_numbers(planes, inputs, targets, paired, modalities, labels, stacks):
    """The numbers quoted in the report's data section, from the same rows as the figures."""
    by_study = modalities.drop_duplicates("fov_id").groupby("study").size().sort_values(ascending=False)
    print(f"studies: {planes.study.nunique()}, paired fields: {len(paired):,}")
    print(f"input planes: {len(inputs):,} ({', '.join(f'{m} {n:,}' for m, n in inputs.channel.value_counts().items())})")
    print(f"fluorescence planes: {len(targets):,}")
    coverage = labels.channel.value_counts() / len(paired)
    print("organelle coverage of paired fields: " + ", ".join(f"{o} {coverage.get(o, 0):.1%}" for o in ORGANELLES))
    top = by_study.head(2)
    print(f"two largest studies: {', '.join(map(str, top.index))} = {top.sum() / len(paired):.1%} of paired fields")
    ok = stacks[stacks.plausible]
    print(f"plausible pixel sizes: {ok.x_um.min():.3f}-{ok.x_um.max():.3f} µm "
          f"({len(ok):,} of {len(stacks):,} input stacks)")
    for name, rows in [("plausible", ok), ("all known", stacks.dropna(subset=["x_um"]))]:
        p10, p90 = rows.patch_um.quantile([.1, .9])
        per = rows.groupby("channel").patch_um.quantile([.1, .9]).unstack()
        print(f"257-px patch width, {name}: {p10:.1f}-{p90:.1f} µm (10th-90th percentile of all stacks); "
              + ", ".join(f"{m} {per.loc[m, .1]:.1f}-{per.loc[m, .9]:.1f}" for m in MODALITY_COLOR if m in per.index))
    bad = stacks[stacks.x_um.notna() & ~stacks.plausible]
    if len(bad):
        values = bad.groupby("study").x_um.median()
        print("implausible pixel sizes (study: µm): " + ", ".join(f"{s}: {v:g}" for s, v in values.items()))
    unknown = stacks[stacks.x_um.isna()]
    if len(unknown):
        studies = sorted(int(s) for s in unknown.study.unique())
        print(f"input stacks without a pixel size: {len(unknown):,} in {len(studies)} studies {studies}")


def overview_figure(modalities, stacks, path):
    """(a) paired fields per study, stacked by input modality; (b) cumulative width of a 257-pixel patch."""
    order = [m for m in MODALITY_COLOR if m in set(modalities.channel)]
    counts = modalities.groupby(["study", "channel"]).fov_id.nunique().unstack(fill_value=0)
    counts = counts.reindex(columns=order, fill_value=0)
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.5, 1.55), gridspec_kw={"width_ratios": [1, 1]})
    x = np.arange(1, len(counts) + 1)
    bottom = np.zeros(len(counts))
    for m in order:
        ax.bar(x, counts[m], bottom=bottom, width=1.0, color=MODALITY_COLOR[m], linewidth=0, label=m)
        bottom += counts[m].to_numpy()
    top = counts.index[:2]                                    # name the two dominant studies, one label
    share = modalities[modalities.study.isin(top)].fov_id.nunique() / modalities.fov_id.nunique()
    ax.text(x[0] + 0.08 * len(counts), bottom[0], f"studies {' and '.join(map(str, top))}:\n{share:.1%} of fields",
            fontsize=6, color=INK2, va="top", ha="left")
    ax.set(xlim=(0, len(counts) + 1), ylim=(0, bottom.max() * 1.08),
           xlabel="Studies, by size", ylabel="Paired fields of view", title="(a) Study size")
    ax.set_xticks([1, len(counts)])
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)

    ok = stacks[stacks.plausible]
    for m in order:
        widths = np.sort(ok.loc[ok.channel.eq(m), "patch_um"].to_numpy())
        if len(widths):
            bx.step(np.r_[widths[0], widths], np.r_[0, np.arange(1, len(widths) + 1) / len(widths)],
                    where="post", color=MODALITY_COLOR[m], linewidth=1.2, label=m)
    resampled = PATCH_PX * TARGET_PIXEL_UM
    bx.axvline(resampled, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)))
    bx.text(resampled + 1.5, 0.04, f"{resampled:.0f} µm after\nresampling", fontsize=6, color=INK2, va="bottom")
    bx.set(xlim=(0, ok.patch_um.max() * 1.03), ylim=(0, 1.02), xlabel="Width of a 257-px patch (µm)",
           ylabel="Fraction of input stacks", title="(b) Physical field of view")
    bx.grid(color=GRID, linewidth=0.5)
    bx.set_axisbelow(True)

    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=len(order),
               handlelength=1.0, columnspacing=1.2, fontsize=6.5)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(path)
    plt.close(fig)


def coverage_figure(modalities, labels, path):
    """Paired fields per input modality (rows) and organelle (columns)."""
    pairs = modalities[["fov_id", "channel"]].merge(labels[["fov_id", "channel"]], on="fov_id",
                                                     suffixes=("_in", "_out"))
    table = pd.crosstab(pairs.channel_in, pairs.channel_out)
    table = table.reindex(index=[m for m in MODALITY_COLOR if m in table.index],
                          columns=[o for o in ORGANELLES if o in table.columns], fill_value=0)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(3.5, 1.25))
    # vector cells (pcolormesh, not imshow) with a white gap between them
    ax.pcolormesh(table.to_numpy(), cmap=cmap, vmin=0, edgecolors="white", linewidth=1.5)
    dark = table.to_numpy().max() * 0.55
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        ax.text(j + 0.5, i + 0.5, f"{value:,}", ha="center", va="center", fontsize=6.5,
                color="white" if value > dark else INK)
    ax.set_xticks(np.arange(table.shape[1]) + 0.5, table.columns)
    ax.set_yticks(np.arange(table.shape[0]) + 0.5, table.index)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Paired fields of view per input modality and organelle")
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--ssh", help="ssh host that sees the server's repository (e.g. rcp)")
    where.add_argument("--db", help="local copy of the catalogue database")
    ap.add_argument("--root", default="/mnt/lib/scratch/anstojan/ML-Second-Project",
                    help="repository folder on the ssh host (with data/lmc.db)")
    ap.add_argument("--source", default="LMC_2026", help="catalogue source id (LMC2: LMC_2026)")
    ap.add_argument("--out", default=str(ROOT / "report/figures/eda"), help="output folder")
    args = ap.parse_args(argv)

    planes = load(args)
    if planes.empty:
        sys.exit(f"No rows for source {args.source!r}.")
    inputs, targets, paired, modalities, labels, stacks = summarise(planes)
    report_numbers(planes, inputs, targets, paired, modalities, labels, stacks)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    overview_figure(modalities, stacks, out / "eda_overview.pdf")
    coverage_figure(modalities, labels, out / "eda_coverage.pdf")
    print(f"wrote {out / 'eda_overview.pdf'} and {out / 'eda_coverage.pdf'}")


if __name__ == "__main__":
    main()
