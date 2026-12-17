"""The report's findings: short statements computed from the folder's files by fixed rules (no interpretation beyond
the numbers). The thresholds below decide what is worth a line."""
from __future__ import annotations

from reporting.collect import mean, organelle_order, selection_key
from reporting.stats import Entry, board_row, per_study, scored, spread, ssim_pcc
from validation import leaderboard

GAP = 0.05            # validation vs test of one organelle worth flagging
WEAK = 0.40           # a study's mean SSIM or PCC below this is weak
DISAGREE = 0.25       # |SSIM - PCC| of a study worth flagging
SPREAD = 0.03         # fold-to-fold range of an organelle's test score worth flagging
FOLD_RANGE = 0.10     # fold-to-fold range of one study's score worth flagging


def _pair(a, b):
    return f"{a:.3f} / {b:.3f}" if a is not None and b is not None else "--"


def training(run):
    ep = run.epochs
    if not ep:
        return [f"No epoch finished yet ({run.status})."]
    out = []
    vk = selection_key(ep)
    last, planned = ep[-1]["epoch"], run.planned_epochs
    best, _ = run.best
    if run.summary.get("stopped_early") or run.log.early_stop:
        out.append(f"Early stopping at epoch {last} of {planned}; best.pt is epoch {best}.")
    elif run.finished:
        out.append(f"Ran {last} of {planned} epochs; best.pt is epoch {best}.")
    else:
        out.append(f"Still {run.status}; best epoch so far: {best}.")
    val = {r["epoch"]: r[vk] for r in ep if r.get(vk) is not None}
    if best in val:
        d = run.decay_start
        marks = [f"{val[e]:.3f} at {label}" for e, label in
                 ((1, "epoch 1"), (10, "epoch 10"), (d, f"epoch {d} (end of the constant learning rate)"))
                 if e and e in val and e < best]
        out.append("Validation SSIM+PCC: " + ", ".join(marks + [f"best {val[best]:.3f} at epoch {best}"])
                   + (f", last {val[last]:.3f}." if last in val and last != best else "."))
        if d and 10 in val and d in val and d > 10:
            gains = f"Gain from epoch 10 to {d}: {val[d] - val[10]:+.3f}"
            out.append(gains + (f"; from {d} to the best epoch: {val[best] - val[d]:+.3f}." if best > d else "."))
        if last in val and val[best] - val[last] >= 0.01:
            losses = [r.get("loss_rec") for r in ep[-6:] if r.get("loss_rec") is not None]
            falling = len(losses) >= 3 and losses[-1] < losses[0]
            out.append(f"Validation ended {val[best] - val[last]:.3f} below its best"
                       + (" while the training loss kept falling: the last epochs over-fit (best.pt keeps the best)."
                          if falling else "."))
    secs = [r["sec"] for r in ep if r.get("sec")]
    if secs:
        out.append(f"{mean(secs) / 60:.1f} min per epoch on average, {sum(secs) / 3600:.1f} h of training.")
    return out


def _gap_lines(test, val, what=None):
    """Test minus validation per organelle, and the gaps of GAP or more."""
    t, v = test, val
    parts, flags = [], []
    for o in sorted(set(t) & set(v), key=organelle_order):
        ds = None if t[o].get("ssim") is None or v[o].get("ssim") is None else t[o]["ssim"] - v[o]["ssim"]
        dp = None if t[o].get("pcc") is None or v[o].get("pcc") is None else t[o]["pcc"] - v[o]["pcc"]
        if ds is None or dp is None:
            continue
        parts.append(f"{o} {ds:+.3f} / {dp:+.3f}")
        for name, d in (("SSIM", ds), ("PCC", dp)):
            if abs(d) >= GAP:
                flags.append(f"{o} {name} {abs(d):.3f} {'higher' if d > 0 else 'lower'}")
    out = []
    if parts:
        out.append(f"Test minus validation ({what + ', ' if what else ''}SSIM / PCC): " + "; ".join(parts) + ".")
    if flags:
        out.append("On the test studies: " + ", ".join(flags) + " than on validation.")
    return out


def _study_lines(rows, where="test"):
    """The weakest studies per organelle, studies below WEAK, and studies where SSIM and PCC disagree."""
    s, p = per_study(rows, "ssim"), per_study(rows, "pcc")
    out, weak, disagree = [], [], []
    for o in sorted({o for o, _ in s}, key=organelle_order):
        studs = sorted((st for oo, st in s if oo == o), key=lambda st: ((s[(o, st)] or 0) + (p[(o, st)] or 0)))
        if len(studs) > 1:
            out.append(f"{o}, weakest {where} studies (SSIM / PCC): "
                       + ", ".join(f"{st} ({_pair(s[(o, st)], p[(o, st)])})" for st in studs[:2]) + ".")
        for st in studs:
            a, b = s[(o, st)], p[(o, st)]
            if a is not None and b is not None:
                if min(a, b) < WEAK:
                    weak.append(f"{o} {st} ({_pair(a, b)})")
                if abs(a - b) >= DISAGREE:
                    disagree.append(f"{o} {st} ({_pair(a, b)})")
    if weak:
        out.append(f"Below {WEAK:.2f} on SSIM or PCC: " + ", ".join(weak) + ".")
    if disagree:
        out.append(f"SSIM and PCC differ by {DISAGREE:.2f} or more: " + ", ".join(disagree) + ".")
    return out


def scores(run):
    out = []
    t, v = run.eval("test"), run.eval("validation")
    if t is None:
        return ["Not evaluated on the test set yet."]
    if v is not None:
        out += _gap_lines(t.organelles(), v.organelles())
    if t.rows:
        out += _study_lines(t.rows)
    return out


def cv(entry: Entry, planned):
    """Findings of one CV group (its runs by fold)."""
    out = []
    done = [r.fold for r in entry.runs if r.finished]
    rest = [f"fold {r.fold}: {r.status}" for r in entry.runs if not r.finished]
    missing = [f for f in planned if f not in {r.fold for r in entry.runs}]
    out.append(f"{len(done)} of {len(planned) or len(entry.runs)} folds finished"
               + (" (" + "; ".join(rest + [f"fold {f}: not started" for f in missing]) + ")" if rest or missing else "")
               + ".")
    bests = [(r.fold, r.best[0], r.epochs[-1]["epoch"] if r.epochs else None,
              bool(r.summary.get("stopped_early") or r.log.early_stop)) for r in entry.runs if r.epochs]
    if bests:
        out.append("Best epochs: " + ", ".join(f"fold {f} {b}" + (f" (stopped at {e})" if s else "")
                                              for f, b, e, s in bests) + ".")
    bf = entry.by_fold("test")
    if len(bf) > 1:
        parts, flags = [], []
        orgs = sorted({o for d in bf.values() for o in d}, key=organelle_order)
        for o in orgs:
            rs, rp = spread(bf, o, "ssim"), spread(bf, o, "pcc")
            if rs and rp:
                parts.append(f"{o} {rs[1] - rs[0]:.3f} / {rp[1] - rp[0]:.3f}")
                flags += [f"{o} {n}" for n, r in (("SSIM", rs), ("PCC", rp)) if r[1] - r[0] >= SPREAD]
        if parts:
            out.append("Fold-to-fold range of the test scores (SSIM / PCC): " + "; ".join(parts) + "."
                       + (f" Folds differ by {SPREAD:.2f} or more on: " + ", ".join(flags) + "." if flags else ""))
        rows_by_fold = {r.fold: r.eval("test").rows for r in entry.runs if r.eval("test") is not None}
        always, apart = {}, []
        for f, rows in rows_by_fold.items():
            s, p = per_study(rows, "ssim"), per_study(rows, "pcc")
            for o in {o for o, _ in s}:
                studs = sorted((st for oo, st in s if oo == o), key=lambda st: (s[(o, st)] or 0) + (p[(o, st)] or 0))
                always.setdefault(o, []).append(set(studs[:2]))
        common = {o: set.intersection(*v) for o, v in always.items() if len(v) == len(rows_by_fold)}
        flat = [f"{o} {st}" for o in sorted(common, key=organelle_order) for st in sorted(common[o])]
        if flat:
            out.append("Among the two weakest test studies in every fold: " + ", ".join(flat) + ".")
        by_study = {}
        for f, rows in rows_by_fold.items():
            for k, v in per_study(rows, "ssim").items():
                if v is not None:
                    by_study.setdefault(k, []).append(v)
        for (o, st), vals in by_study.items():
            if len(vals) > 1 and max(vals) - min(vals) >= FOLD_RANGE:
                apart.append((max(vals) - min(vals), o, st, min(vals), max(vals)))
        if apart:
            apart.sort(reverse=True)
            out.append("Folds disagree most (test SSIM range): " + ", ".join(
                f"{o} study {st} ({lo:.3f}-{hi:.3f})" for _, o, st, lo, hi in apart[:4]) + ".")
    folds_tv = sorted(set(entry.folds("test")) & set(entry.folds("validation")))
    if folds_tv:
        out += _gap_lines(entry.mean("test", folds=folds_tv), entry.mean("validation", folds=folds_tv),
                          f"mean of folds {', '.join(map(str, folds_tv))}")
    for e in entry.ensembles.values():
        ens, fm = e.organelles(), entry.mean("test")
        parts = [f"{o} {ens[o]['ssim'] - fm[o]['ssim']:+.3f} / {ens[o]['pcc'] - fm[o]['pcc']:+.3f}"
                 for o in ens if o in fm and None not in (ens[o].get("ssim"), ens[o].get("pcc"),
                                                          fm[o].get("ssim"), fm[o].get("pcc"))]
        if parts:
            out.append("Ensemble minus the fold mean on test (SSIM / PCC): " + "; ".join(parts) + ".")
    return out


def compare(entries):
    """Findings of several entries compared on the test folds that all the scored ones have."""
    have, common = scored(entries, "test")
    out = []
    missing = [e.label for e in entries if e not in have]
    if missing and have:
        out.append(f"No test scores yet: {', '.join(missing)} (left out of the ranking).")
    if len(have) < 2:
        return out + (["Fewer than two entries with test scores: nothing to rank."] if entries else [])
    if not common:
        return out + ["The entries with test scores share no fold: nothing to rank (see the per-fold tables)."]
    sets = {e.label: e.folds("test") for e in have}
    if len({tuple(v) for v in sets.values()}) > 1:
        out.append("Different folds evaluated (" + "; ".join(f"{k}: {', '.join(map(str, v))}" for k, v in sets.items())
                   + f"): the ranking uses the common folds {', '.join(map(str, common))}.")
    table = {e.label: board_row(e.mean("test", folds=common)) for e in have}
    pos, mp = leaderboard.positions(table)
    order = sorted(table, key=lambda k: mp[k])
    n_columns = len(next(iter(pos.values()), {}))
    if not n_columns:
        return out + ["No finite leaderboard columns are shared by these entries."]
    out.append(f"Mean Position over {n_columns} common leaderboard columns (folds {', '.join(map(str, common))}): "
               + ", ".join(f"{k} {mp[k]:.2f}" for k in order) + ".")
    wins = {k: sum(1 for p in pos[k].values() if p == 1) for k in table}
    out.append("Columns won: " + ", ".join(f"{k} {wins[k]}" for k in order) + f" (of {n_columns}; ties count for each).")
    per_fold = []
    for f in common:
        scores = {e.label: ssim_pcc(e.mean("test", folds=[f])) for e in have if f in e.folds("test")}
        scores = {k: v for k, v in scores.items() if v is not None}
        if len(scores) > 1:
            w = max(scores, key=scores.get)
            per_fold.append(f"fold {f}: {w} ({scores[w]:.3f}, of {len(scores)})")
    if per_fold:
        out.append("Best mean SSIM+PCC per fold: " + "; ".join(per_fold) + ".")
    return out
