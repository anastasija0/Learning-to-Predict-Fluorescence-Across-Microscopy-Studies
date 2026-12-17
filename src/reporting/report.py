"""A PDF report (and its LaTeX) of a run folder, a cross-validation folder, or several folders compared.

    python -m reporting.report runs/lmc2_screen_loss                      # a CV folder: its folds, together
    python -m reporting.report runs/lmc2_screen_loss/unet_..._fold0_...   # one run
    python -m reporting.report runs/lmc2_screen_ref runs/lmc2_screen_loss runs/lmc2_screen_eq32   # compared
    python -m reporting.report runs/lmc2_screen_* --name lmc2_screen      # the same, with the report's name

A single folder's report goes to <folder>/report/ (report.pdf, report.tex, figures/), so it travels with the runs;
a comparison to <parent>/reports/<name>/ (name: --name, else what the folder names share). --out puts it elsewhere.
Unfinished folders are reported as far as they go (runs still training, folds not started, evaluations missing) and
can be reported again at any time: the report is rewritten.

Contents (lab report): a summary box, findings (statements computed from the files by fixed rules,
reporting/findings.py), the settings, the data split, the training curves, the scores (SSIM and PCC per organelle,
and for nucleus and mitochondria MAE, E_dist, C_dist; the leaderboard's 14 columns), breakdowns by modality, study and
focus band, and the evaluation's image panels. Best values are bold where entries (evaluations,
folds, folders) are compared; study means below 0.40 are red.

The PDF is compiled with Tectonic (reporting/latex.py: $TECTONIC, the PATH, or tools/tectonic next to the
repository); without it, or with --no-pdf, only the .tex and its figures are written.
"""
from __future__ import annotations

import argparse
import os
import shutil
import textwrap
from datetime import datetime
from pathlib import Path

from reporting import collect, figures, findings, latex
from reporting.collect import ORGANELLES, organelle_order
from reporting.latex import Doc, Raw, f3, f4g, fmt_metric, signed, tex
from reporting.stats import Entry, board_row, mean_over, per_group, scored, ssim_pcc
from validation import leaderboard

WEAK = {"ssim": findings.WEAK, "pcc": findings.WEAK}
SKIP_SETTINGS = ("run.", "data.db_path", "data.data_root", "data.lmdb_path", "preprocessing.cache_dir", "split.fold",
                 "model.meta_encoder", "boost.prev", "validation.n_samples", "validation.keep_every")


# ============================================================================ pieces shared by the reports
def organelle_line(organelles):
    return "; ".join(f"{o} {f3(v.get('ssim'))} / {f3(v.get('pcc'))}" for o, v in organelles.items()) or "--"


def settings_rows(c):
    """[(section, setting, value)] of a flat config: what defines the experiment."""
    rows = []

    def add(section, label, value):
        if value not in (None, "", [], {}):
            rows.append((section, label, value if isinstance(value, str) else str(value)))

    add("Data", "dataset", c.get("data.dataset"))
    add("Data", "organelles", ", ".join(c.get("data.organelles") or []))
    add("Data", "slices", c.get("preprocessing.z_mode"))
    add("Data", "training patches from", c.get("data.data_backend"))
    add("Model", "architecture", c.get("model.arch"))
    if c.get("model.equivariant"):
        add("Model", "equivariant", f"{c.get('model.group', 'D4')}, {c.get('model.eq_fields')} fields "
                                    f"(discriminator {c.get('model.eq_d_fields')}), kernel {c.get('model.eq_kernel')}")
    else:
        add("Model", "equivariant", "no" if c.get("model.equivariant") is False else None)
        add("Model", "width (ngf)", c.get("model.ngf"))
    terms = [f"{n} {c.get(f'model.loss_{k}'):g}" for k, n in (("l1", "L1"), ("l2", "L2"), ("ssim", "SSIM"),
                                                                ("pcc", "PCC")) if c.get(f"model.loss_{k}")]
    add("Model", "loss", ", ".join(terms))
    if c.get("model.arch") == "pix2pix":
        add("Model", "GAN", f"{c.get('model.gan_mode')}, lambda L1 {c.get('model.lambda_l1')}")
    if c.get("model.arch") == "vqgan":
        mult = c.get("vq.ch_mult") or [1, 2, 4]
        quant = (f"FSQ levels {c.get('vq.fsq_levels')}" if c.get("vq.quantizer") == "fsq" else
                 f"codebook {c.get('vq.codebook_size')} x {c.get('vq.code_dim')}"
                 f"{', l2-normalised' if c.get('vq.l2_norm') else ''}"
                 f"{', EMA ' + str(c.get('vq.ema')) if c.get('vq.ema') else ''}"
                 f", {c.get('vq.estimator')}, beta {c.get('vq.beta')}")
        add("Model", "VQGAN", f"f = {2 ** (len(mult) - 1)}, width {c.get('vq.ch')} x {mult}, "
                              f"{c.get('vq.res_blocks')} residual blocks per level, attention {c.get('vq.attention')}, "
                              f"{c.get('vq.norm')} norm")
        add("Model", "quantizer", quant)
        add("Model", "VQGAN losses", f"VQ x {c.get('vq.codebook_weight')}, LPIPS x {c.get('vq.lpips')}, GAN "
                                     f"{c.get('model.gan_mode')} x {c.get('vq.disc_weight')}"
                                     f"{' x adaptive' if c.get('vq.adaptive') else ''} from epoch "
                                     f"{c.get('vq.disc_start')}, discriminator "
                                     f"{'conditional' if c.get('vq.disc_conditional') else 'on the target alone'}")
    add("Model", "metadata (FiLM)", ", ".join(c.get("model.meta_features") or []))
    if c.get("boost.stages", 1) and (c.get("boost.stages") or 1) > 1 or c.get("boost.prev"):
        add("Model", "boosting", f"stages {c.get('boost.stages')}, shrinkage {c.get('boost.shrinkage')}, "
                                 f"previous prediction as input: {c.get('boost.prev_input')}")
    add("Training", "epochs", f"{c.get('training.epochs')} constant + {c.get('training.epochs_decay')} decay "
                              f"({c.get('training.lr_policy')})" if c.get("training.epochs") is not None else None)
    add("Training", "optimiser", f"{c.get('training.optimizer')}, lr {c.get('training.lr')}, beta1 "
                                 f"{c.get('training.beta1')}" if c.get("training.optimizer") else None)
    add("Training", "per epoch", f"{c.get('training.samples_per_epoch')} patches of {c.get('preprocessing.patch_size')} px, "
                                 f"batch {c.get('training.batch_images')}" if c.get("training.samples_per_epoch") else None)
    add("Training", "balance", f"study {c.get('training.study_balance')}, organelle "
                               f"{c.get('training.organelle_balance')}" if c.get("training.study_balance") else None)
    aug = [f"{k[len('preprocessing.aug_'):]} {c[k]:g}" for k in sorted(c) if k.startswith("preprocessing.aug_")
           and k != "preprocessing.aug_p" and isinstance(c[k], (int, float)) and c[k]]
    flips = "flips/rotations" if c.get("preprocessing.augment") else "none"
    add("Training", "augmentation", flips + (f"; p {c.get('preprocessing.aug_p')}: " + ", ".join(aug) if aug else ""))
    add("Training", "mixed precision", c.get("training.amp"))
    add("Validation", "checkpoint chosen on", f"{c.get('validation.best_metric')} of {c.get('validation.val_whole')} "
                                               "whole images" if c.get("validation.val_whole") else
        c.get("validation.best_metric"))
    if c.get("validation.early_stop_patience"):
        add("Validation", "early stopping", f"patience {c.get('validation.early_stop_patience')}, min delta "
                                            f"{c.get('validation.early_stop_min_delta')}, smoothing "
                                            f"{c.get('validation.early_stop_smooth')}")
    add("Evaluation", "test images", f"{c.get('evaluation.eval_pairs')} ({c.get('evaluation.eval_z_mode')} slices)"
        if c.get("evaluation.eval_pairs") is not None else None)
    add("Split", "by", f"{c.get('split.group_by')}, stratified by {', '.join(c.get('split.stratify_by') or []) or '-'}, "
                       f"balance {c.get('split.balance')}" if c.get("split.group_by") else None)
    add("Split", "folds", c.get("split.folds"))
    pin = c.get("split.pin")
    add("Split", "pinned", "; ".join(f"{k}: {', '.join(map(str, v)) if isinstance(v, (list, tuple)) else v}"
                                     for k, v in pin.items()) if isinstance(pin, dict) else pin)
    add("Split", "seed", c.get("split.seed"))
    return rows


def settings_table(doc, config, caption="Settings"):
    rows = settings_rows(config)
    if rows:
        out, last = [], None
        for s, k, v in rows:
            out.append([s if s != last else "", k, v])
            last = s
        doc.table(["", "Setting", "Value"], out, align="llp{0.62\\linewidth}", caption=caption)


def organelle_table(doc, ev, caption):
    """One evaluation per organelle: n, SSIM, PCC, MAE, E_dist, C_dist and the input-as-prediction SSIM, PCC."""
    orgs = ev.organelles()
    rows = [[o, int(v.get("n") or 0), v.get("ssim"), v.get("pcc"), v.get("mae"), v.get("ed"), v.get("cd"),
             v.get("base_ssim"), v.get("base_pcc")] for o, v in orgs.items()]
    doc.table(["Organelle", "n", "SSIM", "PCC", "MAE", "E_dist", "C_dist", "input SSIM", "input PCC"], rows,
              fmt={1: str, 4: f4g, 5: f4g}, caption=caption)


def fold_table(doc, by_fold, caption, mean_row=True):
    """Rows: folds (and their mean); columns: SSIM and PCC of each organelle, and their mean over the organelles."""
    if not by_fold:
        return
    orgs = sorted({o for d in by_fold.values() for o in d}, key=organelle_order)
    header = ["Fold"] + ["SSIM", "PCC"] * len(orgs) + ["SSIM+PCC"]
    groups = [("", 1)] + [(o, 2) for o in orgs] + [("mean", 1)]
    rows = [[f"fold {f}"] + [d.get(o, {}).get(m) for o in orgs for m in ("ssim", "pcc")] + [ssim_pcc(d)]
            for f, d in sorted(by_fold.items())]
    skip = ()
    if mean_row and len(by_fold) > 1:
        m = mean_over(by_fold.values())
        rows.append(["mean"] + [m.get(o, {}).get(k) for o in orgs for k in ("ssim", "pcc")] + [ssim_pcc(m)])
        skip = (len(rows) - 1,)
    doc.table(header, rows, best={c: "max" for c in range(1, len(header))}, skip_best=skip, caption=caption,
              groups=groups)


def board_table(doc, columns, caption, highlight=True):
    """The leaderboard's 14 columns (rows) of several results (columns: [(label, {column: value})]); each row's best
    in bold."""
    if not columns:
        return
    header = ["Column"] + [label for label, _ in columns]
    rows, best_rows = [], {}
    for i, (o, m) in enumerate(leaderboard.COLUMNS):
        name = leaderboard.column_name(o, m)
        rows.append([name] + [vals.get(name) for _, vals in columns])
        if highlight and all(row.get(name) is not None for _, row in columns):
            best_rows[i] = "max" if leaderboard.HIGHER_IS_BETTER[m] else "min"
    doc.table(header, rows, fmt={c: f4g for c in range(1, len(header))}, best_rows=best_rows, caption=caption)


def breakdown(doc, series, keys, caption, names):
    """Mean SSIM and PCC per group of per-image rows (keys, e.g. organelle and study), one pair of columns per series
    [(label, rows)]."""
    series = [(label, rows) for label, rows in series if rows]
    if not series:
        return
    groups, cells = {}, {}
    for j, (_, rows) in enumerate(series):
        for t in per_group(rows, keys):
            k = t[:len(keys)]
            groups.setdefault(k, t[len(keys)])
            cells[(k, j)] = t[len(keys) + 1:]
    order = sorted(groups, key=lambda k: (organelle_order(k[0]), [(int(v) if str(v).isdigit() else 10 ** 6, str(v))
                                                                   for v in k[1:]]))
    header = list(names) + ["n"] + [Raw(rf"{tex(label)} {m}") for label, _ in series for m in ("SSIM", "PCC")]
    rows = []
    last = None
    for k in order:
        first = k[0] if k[0] != last else ""
        last = k[0]
        rows.append([first, *k[1:], groups[k]] + [v for j in range(len(series)) for v in (cells.get((k, j)) or (None, None))])
    nk = len(keys)
    weak = {c: findings.WEAK for c in range(nk + 1, len(header))}
    doc.table(header, rows, fmt={nk: str}, weak=weak, caption=caption, align="l" * nk + "r" * (len(header) - nk))


def copy_panel(src, out_dir, prefix=""):
    dst = out_dir / "figures" / "panels" / f"{prefix}{src.name}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst.relative_to(out_dir)


def pick_panels(panels, n):
    """Up to n panels, spread over the organelles (round robin over their names' last part)."""
    by = {}
    for p in panels:
        org = next((o for o in ORGANELLES if p.stem.endswith(o)), "")
        by.setdefault(org, []).append(p)
    out, queues = [], [list(v) for _, v in sorted(by.items(), key=lambda kv: organelle_order(kv[0]))]
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop(0))
    return out


def log_lines(highlights, limit=80, width=128):
    """Log lines for a verbatim block, long ones wrapped under their text (no line runs off the page)."""
    return wrap_lines([f"{ts}  {text}" for ts, text in highlights[:limit]], width)


def wrap_lines(lines, width=128):
    """Lines of at most width characters: a longer one continues on indented lines (a timestamp's width)."""
    out = []
    for x in lines:
        out.extend(textwrap.wrap(x, width, subsequent_indent=" " * 21, break_on_hyphens=False,
                                 drop_whitespace=False) if len(x) > width else [x])
    return out


def run_facts(r):
    info = r.info[-1] if r.info else {}
    return info


# ============================================================================ one run
def run_report(run, out, panels=8, log=print):
    doc = Doc(f"Run report: {run.name}", f"{run.status}. Generated {datetime.now():%Y-%m-%d %H:%M} from {run.path}")
    fig = out / "figures"
    best, bv = run.best
    t, v = run.eval("test"), run.eval("validation")
    info = run_facts(run)
    box = [("Status", run.status),
           ("Model", run.log.model or f"{run.arch} ({run.params()})"),
           ("Best epoch", f"{best} (selection metric {f3(bv)})" if best is not None else "--")]
    for label, ev in (("Test", t), ("Validation", v)):
        if ev is not None:
            box.append((label + " (SSIM / PCC)", organelle_line(ev.organelles())))
    secs = [r["sec"] for r in run.epochs if r.get("sec")]
    if secs:
        box.append(("Training time", f"{sum(secs) / 3600:.1f} h, {sum(secs) / len(secs) / 60:.1f} min per epoch"))
    if info:
        box.append(("Machine", f"{info.get('gpu', info.get('device', ''))}, {info.get('host', '')}; commit "
                               f"{str(info.get('git_commit', ''))[:8]}{' (with local changes)' if info.get('git_dirty') else ''}"))
    doc.box("Summary", box)
    doc.section("Findings")
    doc.items(findings.training(run) + findings.scores(run))
    doc.section("Settings")
    settings_table(doc, run.config)
    split_section(doc, run)
    doc.section("Training")
    p = figures.run_training(run, fig / "training.pdf")
    if p:
        doc.figure(p.relative_to(out), "Training. Grey lines: best epoch (solid), end of the constant learning rate "
                                       "(dotted), where training stopped (dashed).")
    p = figures.run_organelles(run, fig / "organelles.pdf")
    if p:
        doc.figure(p.relative_to(out), "Whole-image validation per organelle over the epochs (the 48-image set that "
                                       "picks best.pt).")
    epoch_table(doc, run)
    sample = best_sample(run)
    if sample is not None:
        doc.figure(copy_panel(sample, out, "sample_"), f"Training sample at epoch {best} ({sample.name}).", width=0.95)
    doc.section("Scores")
    if not run.evals:
        doc.text("No evaluation yet.")
        doc.section("Log")
        doc.verbatim(log_lines(run.log.highlights))
        return doc
    for ev in run.evals:
        organelle_table(doc, ev, f"{ev.label} ({ev.name}, checkpoint {ev.checkpoint}): mean over the images; input = "
                                 "the transmitted-light image itself as the prediction.")
    board_table(doc, [(ev.label, board_row(ev.organelles())) for ev in run.evals],
                "The leaderboard's 14 columns (best per row in bold).")
    doc.section("Breakdowns")
    series_test = [("test", t.rows)] if t is not None else []
    dist = [(e.label, e.rows) for e in run.evals]
    p = figures.distributions(dist, fig / "distributions.pdf")
    if p:
        doc.figure(p.relative_to(out), "Per-image scores per organelle (boxes: quartiles, whiskers: 1.5 IQR).")
    p = figures.studies(series_test, fig / "studies_test.pdf")
    if p:
        doc.figure(p.relative_to(out), "Test: mean SSIM and PCC per study.")
    breakdowns(doc, series_test, "Test")
    if v is not None and v.rows:
        p = figures.studies([("validation", v.rows)], fig / "studies_val.pdf")
        if p:
            doc.figure(p.relative_to(out), "Validation: mean SSIM and PCC per study.")
        breakdowns(doc, [("validation", v.rows)], "Validation")
    if t is not None and t.panels and panels:
        doc.section("Image panels")
        doc.note(f"From {t.name}: transmitted light, prediction, ground truth.")
        for pnl in pick_panels(t.panels, panels):
            doc.figure(copy_panel(pnl, out), pnl.stem.replace("_", " "), width=0.95)
    doc.section("Log")
    doc.verbatim(log_lines(run.log.highlights))
    return doc


def best_sample(run):
    best, _ = run.best
    if best is None or not run.samples:
        return None
    for s in run.samples:
        if s.stem == f"epoch_{best:03d}":
            return s
    return None


def split_section(doc, run):
    """The run's split from split.json (the log's study table if there is none)."""
    sp = run.split or {}
    sets = sp.get("sets") or {}
    if not sets and not run.log.studies:
        return
    doc.section("Data split")
    order = ["train", "val", "test"]
    if sets:
        if sp.get("how"):
            doc.text(sp["how"] + ".")
        orgs = sorted({o for v in sets.values() for o in (v.get("targets") or {})}, key=collect.organelle_order)
        rows = [[k, len(v.get("studies") or []), v.get("inputs"), v.get("fovs"), v.get("share"),
                 *[(v.get("targets") or {}).get(o) for o in orgs]]
                for k, v in sorted(sets.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 9)]
        doc.table(["Set", "studies", "input images", "fields of view", "share", *orgs], rows,
                  fmt={c: str for c in (1, 2, 3, *range(5, 5 + len(orgs)))} | {4: lambda x: f"{x:.1%}".replace("%", r"\%")},
                  caption="The split (split.json): input images, and target images per organelle.")
        studies = [(d.get("study"), d.get("n_inputs"), d.get("n_fov"), d.get("modalities"), d.get("split"))
                   for d in sp.get("studies") or []]
    else:
        studies = [(s, inputs, fovs, mod, split) for s, inputs, fovs, mod, split in run.log.studies]
        counts = {}
        for s, inputs, fovs, mod, split in studies:
            c = counts.setdefault(split, [0, 0, 0])
            c[0] += 1
            c[1] += inputs
            c[2] += fovs
        doc.table(["Set", "studies", "input images", "fields of view"],
                  [[k, v[0], v[1], v[2]] for k, v in sorted(counts.items(), key=lambda kv: order.index(kv[0]))],
                  fmt={1: str, 2: str, 3: str}, caption="The split (the run's log).")
    rows = [[split, s, mod, inputs, fovs] for s, inputs, fovs, mod, split in
            sorted(studies, key=lambda r: (["val", "test", "train"].index(r[4]) if r[4] in order else 9, r[0]))
            if split in ("val", "test")]
    if rows:
        doc.table(["Set", "study", "modality", "input images", "fields of view"], rows,
                  fmt={1: str, 3: str, 4: str}, caption="Validation and test studies.", align="lllrr")


def epoch_table(doc, run):
    ep = run.epochs
    if not ep:
        return
    best, _ = run.best
    vk = collect.selection_key(ep)
    pre = "val_whole" if vk == "val_whole_ssim_pcc" else "val"
    keep = {1, ep[-1]["epoch"], best} | {e["epoch"] for e in ep if e["epoch"] % 5 == 0}
    rows = [[str(e["epoch"]) + (" (best)" if e["epoch"] == best else ""), e.get("lr"), e.get("loss_rec"),
             e.get(f"{pre}_ssim"), e.get(f"{pre}_pcc"), e.get(vk), e.get("sec")]
            for e in ep if e["epoch"] in keep]
    doc.table(["Epoch", "lr", "loss", "val SSIM", "val PCC", "val SSIM+PCC", "s"], rows,
              fmt={1: lambda x: f"{x:.2e}", 2: f4g, 6: lambda x: f"{x:.0f}"},
              best={5: "max"}, caption="Selected epochs (every 5th, the first, the best, the last).")


def breakdowns(doc, series, where):
    if not any(rows for _, rows in series):
        return
    has = lambda k: all(k in rows[0] for _, rows in series if rows)  # noqa: E731
    if has("modality"):
        breakdown(doc, series, ("organelle", "modality"), f"{where}: by organelle and modality.",
                  ("Organelle", "Modality"))
    if has("study"):
        breakdown(doc, series, ("organelle", "study", "modality") if has("modality") else ("organelle", "study"),
                  f"{where}: by organelle and study (below {findings.WEAK:.2f} in red).",
                  ("Organelle", "Study", "Modality") if has("modality") else ("Organelle", "Study"))
    if has("focus_band"):
        breakdown(doc, series, ("organelle", "focus_band"), f"{where}: by organelle and focus band (distance of the "
                  "input slice from the best focus; unknown: no focus information).", ("Organelle", "Focus band"))


# ============================================================================ a cross-validation
def entries_of(cv, short=None):
    """The CV's groups as entries, with their ensembles."""
    out = []
    groups = cv.groups()
    for i, (g, runs) in enumerate(groups.items()):
        label = short or cv.name
        if len(groups) > 1 and i > 0 or "_boost" in g:
            label = f"{label}/{g}"
        ens = {}
        finished = sorted(r.fold for r in runs if r.summary and r.fold is not None)
        for e in cv.ensembles:
            if e.metrics.get("fold_ids") is not None and sorted(e.metrics["fold_ids"]) != finished:
                continue
            if e.name[len("eval_ensemble_"):] == g:
                ens["network"] = e
        out.append(Entry(label, runs, cv.name, ens))
    return out


def cv_report(cv, out, panels=4, log=print):
    planned = cv.planned_folds()
    entries = entries_of(cv)
    finished = sum(r.finished for r in cv.runs)
    doc = Doc(f"Cross-validation report: {cv.name}",
              f"{finished} of {len(planned) * max(1, len(entries)) or len(cv.runs)} runs finished. Generated "
              f"{datetime.now():%Y-%m-%d %H:%M} from {cv.path}")
    fig = out / "figures"
    first = cv.runs[0] if cv.runs else None
    box = [("Folds", f"requested {', '.join(map(str, planned)) or '--'} of {len(cv.folds) or len(planned)} partitions; test studies "
                     f"{', '.join(map(str, cv.test_studies())) or '--'}")]
    if first is not None:
        box.append(("Model", first.log.model or f"{first.arch} ({first.params()})"))
    for e in entries:
        tag = f" [{e.label}]" if len(entries) > 1 else ""
        box.append((f"Runs{tag}", "; ".join(f"fold {r.fold}: {r.status}" for r in e.runs) or "--"))
        for split, label in (("test", "Test"), ("validation", "Validation")):
            folds = e.folds(split)
            if folds:
                box.append((f"{label}{tag}", f"{organelle_line(e.mean(split))} (mean of folds "
                                             f"{', '.join(map(str, folds))})"))
        for ev in e.ensembles.values():
            box.append((f"Ensemble{tag}", organelle_line(ev.organelles())))
    secs = [x["sec"] for r in cv.runs for x in r.epochs if x.get("sec")]
    if secs:
        box.append(("Training time", f"{sum(secs) / 3600:.1f} GPU-run hours in total"))
    doc.box("Summary (SSIM / PCC per organelle)", box)
    doc.section("Findings")
    for e in entries:
        if len(entries) > 1:
            doc.subsection(e.label)
        doc.items(findings.cv(e, planned))
    if cv.superseded:
        doc.note(f"Superseded attempts (not reported): {', '.join(r.name for r in cv.superseded)}.")
    doc.section("Settings")
    settings_table(doc, cv.config or (first.config if first else {}))
    folds_section(doc, cv, entries)
    for e in entries:
        doc.section(f"Training{' -- ' + e.label if len(entries) > 1 else ''}")
        tag = e.label.replace("/", "_")
        p = figures.folds_training(e.runs, fig / f"training_{tag}.pdf")
        if p:
            doc.figure(p.relative_to(out), "Every fold's validation SSIM+PCC and training loss. Dotted: end of the "
                                           "constant learning rate.")
        p = figures.folds_organelles(e.runs, fig / f"organelles_{tag}.pdf")
        if p:
            doc.figure(p.relative_to(out), "Whole-image validation per organelle, every fold.")
        doc.section(f"Scores{' -- ' + e.label if len(entries) > 1 else ''}")
        fold_table(doc, e.by_fold("test"), "Test: SSIM and PCC per organelle and fold (best fold in bold).")
        fold_table(doc, e.by_fold("validation"), "Validation (each fold on its own validation studies).")
        cols = [(f"fold {f}", board_row(d)) for f, d in sorted(e.by_fold("test").items())]
        if len(cols) > 1:
            cols.append(("mean", board_row(e.mean("test"))))
        for ev in e.ensembles.values():
            cols.append(("ensemble", board_row(ev.organelles())))
        board_table(doc, cols, "Test scores by fold, their mean and the folds' ensemble.", highlight=False)
        for ev in e.ensembles.values():
            organelle_table(doc, ev, f"Ensemble of the folds ({ev.name}).")
        doc.section(f"Breakdowns{' -- ' + e.label if len(entries) > 1 else ''}")
        series = [(f"fold {r.fold}", r.eval("test").rows) for r in e.runs if r.eval("test") is not None]
        p = figures.distributions(series, fig / f"distributions_{tag}.pdf", " (test)")
        if p:
            doc.figure(p.relative_to(out), "Test per-image scores per organelle, one box per fold.")
        p = figures.studies(series, fig / f"studies_{tag}.pdf")
        if p:
            doc.figure(p.relative_to(out), "Test: mean SSIM and PCC per study, one bar per fold.")
        breakdowns(doc, [(f"F{f[len('fold '):]}", rows) for f, rows in series], "Test")
        for r in e.runs:
            ve = r.eval("validation")
            if ve is not None and ve.rows:
                breakdown(doc, [(f"F{r.fold}", ve.rows)], ("organelle", "study", "modality"),
                          f"Validation of fold {r.fold}, by organelle and study.", ("Organelle", "Study", "Modality"))
        cv_panels(doc, e, out, panels)
    doc.section("Log")
    doc.verbatim(wrap_lines(cv.log[-60:]))
    return doc


def folds_section(doc, cv, entries):
    doc.section("Folds")
    rows = []
    for e in entries:
        for r in e.runs:
            best, bv = r.best
            secs = [x["sec"] for x in r.epochs if x.get("sec")]
            rows.append(([e.label] if len(entries) > 1 else []) + [
                str(r.fold), r.status, str(r.epochs[-1]["epoch"]) if r.epochs else "--", str(best) if best else "--",
                bv, (sum(secs) / len(secs) / 60) if secs else None, r.name[-15:]])
    if rows:
        lead = ["Group"] if len(entries) > 1 else []
        k = len(lead)
        doc.table(lead + ["Fold", "Status", "Epochs", "Best", "best value", "min/epoch", "started"], rows,
                  fmt={k + 5: lambda x: f"{x:.1f}"}, best={k + 4: "max"}, caption="Runs per fold.",
                  align="l" * (k + 3) + "rrrrl")
    if cv.folds:
        frows = [[k, ", ".join(map(str, v.get("val_studies", []))), v.get("train_inputs"), v.get("val_inputs"),
                  v.get("test_inputs")] for k, v in sorted(cv.folds.items(), key=lambda kv: int(kv[0]))]
        doc.table(["Fold", "validation studies", "train", "val", "test"], frows, fmt={2: str, 3: str, 4: str},
                  caption=f"folds.json: the validation studies of each fold (input images per set); test studies "
                          f"{', '.join(map(str, cv.test_studies()))} in every fold.",
                  align="lp{0.55\\linewidth}rrr")


def cv_panels(doc, entry, out, n):
    """The same test images in every fold, side by side."""
    evals = {r.fold: r.eval("test") for r in entry.runs}
    evals = {f: e for f, e in evals.items() if e is not None and e.panels}
    if not evals or not n:
        return
    names = set.intersection(*({p.name for p in e.panels} for e in evals.values()))
    chosen = pick_panels(sorted(p for p in next(iter(evals.values())).panels if p.name in names), n)
    if not chosen:
        return
    doc.section(f"Image panels{' -- ' + entry.label if '/' in entry.label else ''}")
    doc.note("The same test images predicted by every fold's model: transmitted light, prediction, ground truth.")
    for p in chosen:
        for f, e in sorted(evals.items()):
            src = e.path / "panels" / p.name
            doc.figure(copy_panel(src, out, f"fold{f}_"), f"Fold {f} ({e.name}): {p.stem.replace('_', ' ')}", 0.95)


# ============================================================================ several folders compared
def short_labels(names):
    """The folder names without what they all start with (lmc2_screen_ref, lmc2_screen_loss -> ref, loss)."""
    if len(names) < 2:
        return list(names)
    prefix = os.path.commonprefix(list(names))
    cut = prefix.rfind("_") + 1 if "_" in prefix else len(prefix)
    labels = [n[cut:] or n for n in names]
    return labels if len(set(labels)) == len(labels) else list(names)


def compare_report(items, out, name, log=print):
    labels = short_labels([i.name for i in items])
    entries = []
    for item, label in zip(items, labels):
        if isinstance(item, collect.CV):
            entries += entries_of(item, label)
        else:
            entries.append(Entry(label, [item], item.name))
    doc = Doc(f"Comparison: {name}", f"{len(entries)} entries from {len(items)} folders. Generated "
                                     f"{datetime.now():%Y-%m-%d %H:%M}")
    fig = out / "figures"
    have, common = scored(entries, "test")
    have_val, common_val = scored(entries, "validation")

    def folds_text(folds):
        return ", ".join(map(str, folds)) or "none"
    box = [("Entries", ", ".join(f"{e.label} ({e.source})" for e in entries)),
           ("Test folds compared", f"{folds_text(common)} ({len(have)} of {len(entries)} entries scored)")]
    if len(have) > 1 and common:
        table = {e.label: board_row(e.mean("test", folds=common)) for e in have}
        positions, mp = leaderboard.positions(table)
        observed = len(next(iter(positions.values())))
        if observed:
            order = sorted(table, key=lambda k: mp[k])
            box.append((f"Mean Position ({observed} columns)", ", ".join(f"{k} {mp[k]:.2f}" for k in order)))
    doc.box("Summary", box)
    doc.section("Findings")
    doc.items(findings.compare(entries))
    doc.section("Entries")
    rows = []
    for e in entries:
        bests = ", ".join(f"{r.fold}:{r.best[0]}" for r in e.runs if r.best[0] is not None)
        secs = [x["sec"] for r in e.runs for x in r.epochs if x.get("sec")]
        rows.append([e.label, e.source, ", ".join(str(r.fold) for r in e.runs if r.finished) or "--",
                     ", ".join(map(str, e.folds("test"))) or "--", bests or "--", e.runs[0].params() if e.runs else "", (sum(secs) / len(secs) / 60) if secs else None])
    doc.table(["Entry", "Folder", "finished", "test", "best epochs (fold:epoch)", "size", "min/epoch"], rows,
              fmt={6: lambda x: f"{x:.1f}"}, align="lllllrr",
              caption="What each entry holds: the folds finished and the folds scored on test.")
    settings_diff(doc, entries)
    doc.section("Scores")
    for split, hs, folds, what in (("test", have, common, "Test"), ("validation", have_val, common_val, "Validation")):
        if hs and folds:
            compare_table(doc, hs, split, folds, f"{what}: mean of folds {folds_text(folds)} (best per column in "
                                                        "bold)." + ("" if split == "test" else " Each fold on its own "
                                                                    "validation studies."))
    if have and common:
        board_table(doc, [(e.label, board_row(e.mean("test", folds=common))) for e in have],
                    f"Test, folds {folds_text(common)}: the leaderboard's 14 columns (best per row in bold).")
    ens = [(e.label, board_row(ev.organelles())) for e in entries for ev in e.ensembles.values()]
    if ens:
        board_table(doc, ens, "Ensembles of the folds.", highlight=False)
    doc.section("Figures")

    def per_fold(e, m):
        return {o: [d.get(o, {}).get(m) for f, d in sorted(e.by_fold("test").items()) if f in common] for o in ORGANELLES}
    bars = [(e.label, per_fold(e, "ssim"), per_fold(e, "pcc")) for e in have] if common else []
    p = figures.compare_bars(bars, fig / "bars.pdf") if bars else None
    if p:
        doc.figure(p.relative_to(out), f"Test, folds {folds_text(common)}: bars the mean over the folds, lines their range.")
    trained = [e for e in entries if any(r.epochs for r in e.runs)]
    curve_folds = sorted(set.intersection(*({r.fold for r in e.runs if r.epochs} for e in trained))) if trained else []
    p = figures.compare_curves([(e.label, e.runs) for e in trained], fig / "curves.pdf", folds=curve_folds or None)
    if p:
        doc.figure(p.relative_to(out), "Validation SSIM+PCC over the epochs, mean over folds "
                                       f"{folds_text(curve_folds) if curve_folds else 'of each entry'}.", 0.7)
    if common:
        pooled = [(e.label, e.rows("test", folds=common)) for e in have]
        for metric in ("ssim", "pcc"):
            p = figures.compare_heatmap(pooled, metric, fig / f"heatmap_{metric}.pdf")
            if p:
                doc.figure(p.relative_to(out), f"Test {metric.upper()} per study (mean over folds {folds_text(common)}).")
    every = sorted({f for e in have for f in e.folds("test")})
    if every:
        doc.section("Per fold")
        doc.note("Every fold with test scores, with the entries that have it.")
        for f in every:
            hs = [e for e in have if f in e.folds("test")]
            compare_table(doc, hs, "test", [f], f"Test, fold {f}.")
    return doc


def compare_table(doc, entries, split, folds, caption):
    orgs = sorted({o for e in entries for o in e.mean(split, folds=folds)}, key=organelle_order)
    header = ["Entry"] + ["SSIM", "PCC"] * len(orgs) + ["SSIM+PCC"]
    groups = [("", 1)] + [(o, 2) for o in orgs] + [("mean", 1)]
    rows = []
    for e in entries:
        m = e.mean(split, folds=folds)
        rows.append([e.label] + [m.get(o, {}).get(k) for o in orgs for k in ("ssim", "pcc")] + [ssim_pcc(m)])
    doc.table(header, rows, best={c: "max" for c in range(1, len(header))}, caption=caption, groups=groups)


def settings_diff(doc, entries):
    """The settings that differ between the entries (each entry's first run's config)."""
    configs = {e.label: (e.runs[0].config if e.runs else {}) for e in entries}
    keys = sorted({k for c in configs.values() for k in c if "." in k and not k.startswith(SKIP_SETTINGS)})
    rows = []
    for k in keys:
        vals = [configs[e.label].get(k) for e in entries]
        if len({repr(v) for v in vals}) > 1:
            rows.append([k] + ["--" if v is None else str(v) for v in vals])
    doc.section("Settings that differ")
    if rows:
        doc.table(["Setting"] + [e.label for e in entries], rows, align="l" * (len(entries) + 1),
                  caption="Settings that differ between the entries (everything else is the same).")
    else:
        doc.text("The entries' settings are the same (paths, names and fold aside).")


# ============================================================================ command line
def default_name(paths):
    names = [Path(p).name for p in paths]
    prefix = os.path.commonprefix(names).rstrip("_-")
    return prefix if len(prefix) >= 3 else f"compare_{datetime.now():%Y%m%d-%H%M%S}"


def write(doc, out, pdf=True, log=print):
    out.mkdir(parents=True, exist_ok=True)
    tex_path = out / "report.tex"
    tex_path.write_text(doc.render(), encoding="utf-8")
    log(f"  wrote {tex_path}")
    if pdf:
        p = latex.compile_pdf(tex_path, log)
        if p:
            log(f"  wrote {p}")
        return p
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="A PDF report of a run folder, a CV folder, or several folders "
                                                 "compared (see the module docstring).")
    parser.add_argument("paths", nargs="+", help="a run folder, a CV folder, or several of them to compare")
    parser.add_argument("--name", default="", help="a comparison's name (its folder under reports/)")
    parser.add_argument("--out", default="", help="where to write the report (default: see the docstring)")
    parser.add_argument("--panels", type=int, default=None, help="image panels to include (default 8 for a run, 4 "
                                                                 "per CV group)")
    parser.add_argument("--no-pdf", action="store_true", help="write the .tex and figures only")
    args = parser.parse_args(argv)
    paths = [Path(p) for p in args.paths]
    for p in paths:
        if not p.is_dir():
            raise SystemExit(f"{p}: not a folder")
    if len(paths) == 1:
        p = paths[0]
        out = Path(args.out) if args.out else p / "report"
        (out / "figures").mkdir(parents=True, exist_ok=True)
        if collect.is_cv(p):
            print(f"report of the cross-validation {p}")
            doc = cv_report(collect.read_cv(p), out, 4 if args.panels is None else args.panels)
        elif collect.is_run(p):
            print(f"report of the run {p}")
            doc = run_report(collect.read_run(p), out, 8 if args.panels is None else args.panels)
        else:
            raise SystemExit(f"{p}: neither a run folder (log.txt) nor a cross-validation folder (folds.json, cv_log.txt)")
    else:
        items = []
        for p in paths:
            if collect.is_cv(p):
                items.append(collect.read_cv(p))
            elif collect.is_run(p):
                items.append(collect.read_run(p))
            else:
                raise SystemExit(f"{p}: neither a run folder nor a cross-validation folder")
        name = args.name or default_name(paths)
        parent = Path(os.path.commonpath([str(p.resolve()) for p in paths]))
        parent = parent if parent not in [p.resolve() for p in paths] else parent.parent
        out = Path(args.out) if args.out else parent / "reports" / name
        (out / "figures").mkdir(parents=True, exist_ok=True)
        print(f"comparison of {len(items)} folders -> {out}")
        doc = compare_report(items, out, name)
    write(doc, out, pdf=not args.no_pdf)


if __name__ == "__main__":
    main()
