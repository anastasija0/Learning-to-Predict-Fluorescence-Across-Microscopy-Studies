"""The report's figures (matplotlib, saved as vector PDF): training curves, score distributions, per-study scores.

Colours: the categorical slots of a validated palette, in fixed order (an organelle, a fold or a compared folder
keeps its colour in every figure); one hue light to dark for heatmaps. Every figure's numbers are also in a table of
the report.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from reporting.collect import ORGANELLES, group_rows, mean, organelle_order, selection_key  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac",
                                                    "#0e3d7e"])
WIDTH = 6.9                                                    # inches: the page's text width


def organelle_color(o):
    return SERIES[ORGANELLES.index(o)] if o in ORGANELLES else NEUTRAL


def slot(i):
    return SERIES[i % len(SERIES)]


def _style():
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 7.5,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "lines.linewidth": 1.5,
        "lines.markersize": 4, "legend.frameon": False, "legend.fontsize": 7, "figure.dpi": 150,
        "savefig.bbox": "tight", "pdf.fonttype": 42})


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path


def _mark_epochs(ax, best=None, decay=None, stop=None):
    """Vertical guides: the start of the learning-rate decay, where training stopped, the best epoch."""
    if decay:
        ax.axvline(decay, color=NEUTRAL, lw=0.8, ls=":", zorder=0)
    if stop:
        ax.axvline(stop, color=NEUTRAL, lw=0.8, ls="--", zorder=0)
    if best:
        ax.axvline(best, color=TEXT2, lw=0.8, zorder=0)


def _series(epochs, key):
    pts = [(r["epoch"], r[key]) for r in epochs if r.get(key) is not None]
    return list(zip(*pts)) if pts else ([], [])


def run_training(run, path):
    """2 x 2: training losses, whole-image validation, learning rate, seconds per epoch."""
    _style()
    ep = run.epochs
    if not ep:
        return None
    best, _ = run.best
    stop = ep[-1]["epoch"] if run.summary.get("stopped_early") or run.log.early_stop else None
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.6))
    ax = axes[0, 0]
    keys = [k for k in ("loss_rec", "rec_l1", "rec_l2", "rec_ssim", "rec_pcc") if _series(ep, k)[0]]
    if not keys:
        keys = [k for k in ("loss_G_L1", "loss_G_GAN", "loss_D") if _series(ep, k)[0]]
    for i, k in enumerate(keys):
        ax.plot(*_series(ep, k), color=slot(i), label=k)
    ax.set_title("Training loss (unweighted terms)")
    if len(keys) > 1:
        ax.legend(ncol=2)
    ax = axes[0, 1]
    vk = selection_key(ep)
    whole = vk == "val_whole_ssim_pcc"
    names = (("val_whole_ssim", "SSIM"), ("val_whole_pcc", "PCC"), ("val_whole_ssim_pcc", "SSIM+PCC")) if whole \
        else (("val_ssim", "SSIM"), ("val_pcc", "PCC"), ("val_ssim_pcc", "SSIM+PCC"))
    for i, (k, label) in enumerate(names):
        x, y = _series(ep, k)
        if x:
            ax.plot(x, y, color=slot(i), label=label)
    if best is not None:
        x, y = _series(ep, vk)
        if best in x:
            ax.plot([best], [y[x.index(best)]], "o", color=slot(2), ms=6, mec="white", mew=1.2, zorder=5)
    _mark_epochs(ax, best, run.decay_start, stop)
    ax.set_title("Validation, whole images" if whole else "Validation, patches")
    ax.legend()
    ax = axes[1, 0]
    x, y = _series(ep, "lr")
    if x:
        ax.plot(x, y, color=slot(0))
    _mark_epochs(ax, best, run.decay_start, stop)
    ax.set_title("Learning rate")
    ax = axes[1, 1]
    x, y = _series(ep, "sec")
    if x:
        ax.plot(x, y, color=slot(0))
    ax.set_title("Seconds per epoch")
    for a in axes.flat:
        a.set_xlabel("epoch")
    fig.tight_layout()
    return _save(fig, path)


def run_organelles(run, path):
    """Whole-image validation per organelle over the epochs (SSIM, PCC), from the log."""
    _style()
    orgs = [o for o in ORGANELLES if any(r.get(f"whole_ssim_{o}") is not None for r in run.epochs)]
    if not orgs:
        return None
    best, _ = run.best
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharex=True)
    for ax, metric in zip(axes, ("ssim", "pcc")):
        for o in orgs:
            ax.plot(*_series(run.epochs, f"whole_{metric}_{o}"), color=organelle_color(o), label=o)
        _mark_epochs(ax, best, run.decay_start)
        ax.set_title(f"Validation {metric.upper()} per organelle")
        ax.set_xlabel("epoch")
    handles = [plt.Line2D([], [], color=organelle_color(o), lw=1.6) for o in orgs]
    fig.legend(handles, orgs, loc="lower center", ncol=len(orgs), bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, path)


def _boxes(ax, groups, labels, colors, positions_of):
    """Box plots: groups[i][j] = values of category i, series j."""
    for j, color in enumerate(colors):
        data = [g[j] for g in groups]
        pos = [positions_of(i, j) for i in range(len(groups))]
        keep = [(d, p) for d, p in zip(data, pos) if d]
        if not keep:
            continue
        bp = ax.boxplot([d for d, _ in keep], positions=[p for _, p in keep], widths=0.8 / len(colors) * 0.85,
                        patch_artist=True, showfliers=False, medianprops={"color": TEXT, "lw": 1.0},
                        whiskerprops={"color": TEXT2, "lw": 0.8}, capprops={"color": TEXT2, "lw": 0.8},
                        boxprops={"lw": 0.6, "edgecolor": "white"})
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)


def distributions(series, path, title_suffix=""):
    """Per-image SSIM and PCC per organelle as box plots, one box per series: [(label, per-image rows)]."""
    _style()
    series = [(label, rows) for label, rows in series if rows]
    if not series:
        return None
    orgs = sorted({r["organelle"] for _, rows in series for r in rows}, key=organelle_order)
    k = len(series)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    for ax, metric in zip(axes, ("ssim", "pcc")):
        groups = [[[r[metric] for r in rows if r["organelle"] == o and r.get(metric) is not None]
                   for _, rows in series] for o in orgs]
        _boxes(ax, groups, orgs, [slot(j) for j in range(k)], lambda i, j: i + (j - (k - 1) / 2) * 0.8 / k)
        ax.set_title(f"{metric.upper()} per image{title_suffix}")
    if k > 1:
        handles = [plt.Rectangle((0, 0), 1, 1, color=slot(j)) for j in range(k)]
        fig.legend(handles, [label for label, _ in series], loc="lower center", ncol=min(k, 5),
                   bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        fig.tight_layout()
    return _save(fig, path)


def studies(series, path):
    """Mean SSIM and PCC per study, one row of panels per organelle; one bar per series ([(label, rows)]) in each
    study."""
    _style()
    series = [(label, rows) for label, rows in series if rows]
    if not series:
        return None
    orgs = sorted({r["organelle"] for _, rows in series for r in rows}, key=organelle_order)
    k = len(series)
    fig, axes = plt.subplots(len(orgs), 2, figsize=(WIDTH, 1.55 * len(orgs) + 0.4), squeeze=False)
    for i, o in enumerate(orgs):
        studs = sorted({int(r["study"]) for _, rows in series for r in rows if r["organelle"] == o})
        for c, metric in enumerate(("ssim", "pcc")):
            ax = axes[i, c]
            w = 0.8 / k
            for j, (label, rows) in enumerate(series):
                by = group_rows([r for r in rows if r["organelle"] == o], ("study",))
                vals = [mean([r.get(metric) for r in by.get((str(s),), [])]) for s in studs]
                xs = [x + (j - (k - 1) / 2) * w for x in range(len(studs))]
                ax.bar([x for x, v in zip(xs, vals) if v is not None], [v for v in vals if v is not None],
                       width=w * 0.92, color=slot(j), label=label, edgecolor="white", linewidth=0.5)
            ax.set_xticks(range(len(studs)))
            ax.set_xticklabels([str(s) for s in studs], fontsize=6.5)
            ax.set_ylim(min(0, ax.get_ylim()[0]), 1)
            ax.set_title(f"{o}: {metric.upper()} per study", fontsize=7.5)
            if i == len(orgs) - 1:
                ax.set_xlabel("study")
    if k > 1:
        handles = [plt.Rectangle((0, 0), 1, 1, color=slot(j)) for j in range(k)]
        fig.legend(handles, [label for label, _ in series], loc="lower center", ncol=min(k, 5),
                   bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        fig.tight_layout()
    return _save(fig, path)


def folds_training(runs, path, labels=None):
    """Validation SSIM+PCC and training loss over the epochs, one line per run (fold), best epochs marked."""
    _style()
    runs = [r for r in runs if r.epochs]
    if not runs:
        return None
    labels = labels or [f"fold {r.fold}" for r in runs]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5))
    for j, (r, label) in enumerate(zip(runs, labels)):
        vk = selection_key(r.epochs)
        x, y = _series(r.epochs, vk)
        axes[0].plot(x, y, color=slot(j), label=label)
        best, _ = r.best
        if best in x:
            axes[0].plot([best], [y[x.index(best)]], "o", color=slot(j), ms=6, mec="white", mew=1.2, zorder=5)
        x, y = _series(r.epochs, "loss_rec") if _series(r.epochs, "loss_rec")[0] else _series(r.epochs, "loss_G_L1")
        axes[1].plot(x, y, color=slot(j), label=label)
    if runs[0].decay_start:
        for ax in axes:
            ax.axvline(runs[0].decay_start, color=NEUTRAL, lw=0.8, ls=":", zorder=0)
    axes[0].set_title("Validation SSIM+PCC (dot: best epoch)")
    axes[1].set_title("Training loss")
    for ax in axes:
        ax.set_xlabel("epoch")
    if len(runs) > 1:
        axes[0].legend()
    fig.tight_layout()
    return _save(fig, path)


def folds_organelles(runs, path, labels=None):
    """Whole-image validation per organelle over the epochs, one line per run: a row for SSIM, one for PCC."""
    _style()
    runs = [r for r in runs if r.epochs]
    orgs = [o for o in ORGANELLES if any(e.get(f"whole_ssim_{o}") is not None for r in runs for e in r.epochs)]
    if not orgs:
        return None
    labels = labels or [f"fold {r.fold}" for r in runs]
    fig, axes = plt.subplots(2, len(orgs), figsize=(WIDTH, 3.6), sharex=True, squeeze=False)
    for c, o in enumerate(orgs):
        for row, metric in enumerate(("ssim", "pcc")):
            ax = axes[row, c]
            for j, r in enumerate(runs):
                ax.plot(*_series(r.epochs, f"whole_{metric}_{o}"), color=slot(j), lw=1.2, label=labels[j])
            ax.set_title(f"{o} {metric.upper()}", fontsize=7.5)
            if row == 1:
                ax.set_xlabel("epoch")
    if len(runs) > 1:
        handles = [plt.Line2D([], [], color=slot(j), lw=1.6) for j in range(len(runs))]
        fig.legend(handles, labels, loc="lower center", ncol=min(len(runs), 6), bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
    else:
        fig.tight_layout()
    return _save(fig, path)


def compare_bars(entries, path):
    """Mean SSIM and PCC per organelle, one bar per compared entry, the spread over its folds as a line:
    entries [(label, {organelle: [value per fold]} for ssim, the same for pcc)]."""
    _style()
    if not entries:
        return None
    orgs = sorted({o for _, s, _ in entries for o in s}, key=organelle_order)
    k = len(entries)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    for ax, idx, metric in ((axes[0], 1, "SSIM"), (axes[1], 2, "PCC")):
        w = 0.8 / k
        for j, entry in enumerate(entries):
            vals = entry[idx]
            xs, ms, lo, hi = [], [], [], []
            for i, o in enumerate(orgs):
                v = [x for x in vals.get(o, []) if x is not None]
                if not v:
                    continue
                m = sum(v) / len(v)
                xs.append(i + (j - (k - 1) / 2) * w)
                ms.append(m)
                lo.append(m - min(v))
                hi.append(max(v) - m)
            ax.bar(xs, ms, width=w * 0.92, color=slot(j), label=entry[0], edgecolor="white", linewidth=0.5)
            if any(lo) or any(hi):
                ax.errorbar(xs, ms, yerr=[lo, hi], fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=1.5)
        ax.set_xticks(range(len(orgs)))
        ax.set_xticklabels(orgs)
        lows = [x for e in entries for o in orgs for x in e[idx].get(o, []) if x is not None]
        ax.set_ylim(max(0.0, min(lows, default=0.0) - 0.1), min(1.0, ax.get_ylim()[1] + 0.02))
        ax.set_title(f"Test {metric} per organelle")
    handles = [plt.Rectangle((0, 0), 1, 1, color=slot(j)) for j in range(k)]
    fig.legend(handles, [e[0] for e in entries], loc="lower center", ncol=min(k, 6), bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, path)


def compare_curves(entries, path, folds=None):
    """Validation SSIM+PCC over the epochs, the mean over each entry's folds (those in `folds` only, if given):
    entries [(label, [runs])]."""
    _style()
    fig, ax = plt.subplots(figsize=(WIDTH * 0.6, 2.6))
    drawn = 0
    for j, (label, runs) in enumerate(entries):
        by_epoch = {}
        for r in runs:
            if folds is not None and r.fold not in folds:
                continue
            vk = selection_key(r.epochs)
            for e in r.epochs:
                if e.get(vk) is not None:
                    by_epoch.setdefault(e["epoch"], []).append(e[vk])
        if not by_epoch:
            continue
        xs = sorted(by_epoch)
        ax.plot(xs, [sum(by_epoch[x]) / len(by_epoch[x]) for x in xs], color=slot(j), label=label)
        drawn += 1
    if not drawn:
        plt.close(fig)
        return None
    ax.set_title("Validation SSIM+PCC, mean over the folds")
    ax.set_xlabel("epoch")
    if drawn > 1:
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    return _save(fig, path)


def compare_heatmap(entries, metric, path):
    """Mean test score per study and entry, one panel per organelle: entries [(label, pooled per-image rows)]."""
    _style()
    entries = [(label, rows) for label, rows in entries if rows]
    if not entries:
        return None
    orgs = sorted({r["organelle"] for _, rows in entries for r in rows}, key=organelle_order)
    fig, axes = plt.subplots(len(orgs), 1, figsize=(WIDTH, (0.22 * len(entries) + 0.55) * len(orgs)), squeeze=False)
    for i, o in enumerate(orgs):
        ax = axes[i, 0]
        studs = sorted({int(r["study"]) for _, rows in entries for r in rows if r["organelle"] == o})
        grid = []
        for _, rows in entries:
            by = group_rows([r for r in rows if r["organelle"] == o], ("study",))
            grid.append([mean([r.get(metric) for r in by.get((str(s),), [])]) for s in studs])
        vals = [v for row in grid for v in row if v is not None]
        lo, hi = (min(vals), max(vals)) if vals else (0, 1)
        data = [[float("nan") if v is None else v for v in row] for row in grid]
        ax.imshow(data, cmap=BLUES, vmin=lo, vmax=hi if hi > lo else lo + 1e-6, aspect="auto")
        for y, row in enumerate(grid):
            for x, v in enumerate(row):
                if v is not None:
                    dark = (v - lo) / ((hi - lo) or 1) > 0.55
                    ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=5.8,
                            color="white" if dark else TEXT)
        ax.set_xticks(range(len(studs)))
        ax.set_xticklabels([str(s) for s in studs], fontsize=6.5)
        ax.set_yticks(range(len(entries)))
        ax.set_yticklabels([label for label, _ in entries], fontsize=6.5)
        ax.grid(False)
        ax.set_title(f"{o}: test {metric.upper()} per study (darker = higher)", fontsize=7.5)
    fig.tight_layout()
    return _save(fig, path)
