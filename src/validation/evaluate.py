"""Validation during training (fixed patches) and the final evaluation on whole validation images.

The evaluation writes to its output folder: metrics.json (overall, the input-as-prediction baseline, per group
of eval_group_by: study, modality, microscope, label, cell line, pixel size, defocus band, and the 14 columns the
challenge ranks: leaderboard, validation/leaderboard.py), per_image.csv (metrics
and metadata of every image), predictions/*.tif and panels/*.png. Metrics are computed at each image's native
pixel size: with pixel_size_um the model predicts at the training pixel size and the prediction is resized back.

Every metric of the final evaluation is computed as the organisers do (metrics.compute_official): the raw target
and the prediction each normalised with their own percentiles 2 / 99.8, unclipped. Validation during training
(score) stays on the [0, 1] training normalisation of the patches; with validation.val_whole, a few whole validation
images are also predicted as here and scored as the organisers score (validate_whole, fast_metrics on the GPU), and
those scores pick best.pt.

The network's predictions are saved and scored as they are.
"""
from __future__ import annotations

import contextlib
import csv
import json
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
import torch

from validation.provenance import cohort, digest, json_metrics

from preprocessing import metadata as metadata_mod
from preprocessing.images import load_input, load_sample, resample, scale_of
from preprocessing.pairs import select_z, spread_subset
from preprocessing.triplets import net_pixel_size
from validation import fast_metrics, features, leaderboard, metrics, windows
from validation.figures import save_panel
from validation.stitching import predict_image, predict_padded

VAL_METRICS = ["ssim", "pcc", "mae", "psnr"]
WHOLE_METRICS = ["ssim", "pcc", "mae", "ed", "cd", "psnr"]  # val_whole: official metrics of whole images
META_COLUMNS = ["source", "set_no", "microscope", "label", "cell_line", "pixel_size", "defocus_um", "defocus_band",
                "organelle"]


def defocus_band(d):
    """|defocus| in bands of µm, as text that sorts in order."""
    if d is None:
        return "unknown"
    d = abs(d)
    return next((f"<={edge:g}um" for edge in (0.5, 1, 2, 5) if d <= edge), ">5um")


def focus_offset(p, placeholders=()):
    """(offset of the input slice from its stack's transmitted-light best focus, unit): in µm where the z step is
    known (and not one of `placeholders`), else in slices; (None, None) without the best focus."""
    if p.input_best_z is None:
        return None, None
    step = getattr(p, "z_step", None)
    known = step is not None and step > 0 and not any(abs(step - q) < 1e-9 for q in placeholders)
    return ((p.z - p.input_best_z) * step, "um") if known else (float(p.z - p.input_best_z), "sl")


def focus_band(offset, unit):
    """|offset| from the best focus in bands, as text: µm, or slices where the z step is unknown."""
    if offset is None:
        return "unknown"
    d = abs(offset)
    if unit == "um":
        return next((f"<={e:g}um" for e in (0.5, 1, 2, 5) if d <= e), ">5um")
    return next((f"<={e:g} slices" for e in (0, 1, 2, 5) if d <= e), ">5 slices")


def describe(p, focus_steps=None):
    """The metadata of a pair (one target) that metrics are grouped by (no None: summaries sort the groups).
    With focus_steps (the placeholder z steps), also its offset from the transmitted-light best focus and its band."""
    focus = {}
    if focus_steps is not None:
        offset, unit = focus_offset(p, focus_steps)
        focus = {"focus_offset": "" if offset is None else f"{offset:.3f}{unit}", "focus_band": focus_band(offset, unit)}
    return {**focus, "input_id": p.input_id, "target_id": p.target_id, "key": p.key, "organelle": p.organelle or "unknown", "study": p.study, "modality": p.modality, "z": p.z,
            "source": p.source or "unknown",
            "set_no": p.set_no, "microscope": p.microscope or "unknown", "label": p.label or "unknown",
            "cell_line": p.cell_line or "unknown",
            "pixel_size": f"{p.pixel_size:.4f}" if p.pixel_size else "unknown",
            "defocus_um": "" if p.defocus_um is None else round(p.defocus_um, 3),
            "defocus_band": defocus_band(p.defocus_um),
            **{f: "unknown" if v is None else str(v) for f, v in p.extra}}          # cell_type, vendor, ...


def predict_whole(model, s, x, cfg):
    """Prediction (C, H, W) of a sample's whole input x (native size, normalised): at the training pixel size,
    resized back."""
    scale = scale_of(s, cfg)
    if cfg.eval_whole:                                     # one pass, padded to an exact size
        from model.equivariant import depth_for
        whole = lambda img: predict_padded(model, img, depth_for(cfg.patch_size, cfg.unet_depth))
        if scale == 1.0:
            return whole(x)
        pred = whole(load_input(s, cfg, scale))
        return np.clip(np.stack([resample(c, size=x.shape) for c in pred]), 0, 1)
    if scale == 1.0:
        return predict_image(model, x, cfg.patch_size, cfg.eval_stride or None, cfg.eval_batch, cfg.eval_window)
    xs = load_input(s, cfg, scale)
    pred = predict_image(model, xs, cfg.patch_size, cfg.eval_stride or None, cfg.eval_batch, cfg.eval_window)
    return np.clip(np.stack([resample(c, size=x.shape) for c in pred]), 0, 1)


def predict_sample(model, s, x, cfg):
    """Prediction (C, H, W) of sample s's whole input x (native size, normalised), with the sample's modality and
    pixel size for a refocusing model and its metadata for one conditioned on them (model.meta_features)."""
    with contextlib.ExitStack() as stack:
        if hasattr(model, "using_input"):
            stack.enter_context(model.using_input(s.modality, net_pixel_size(s, cfg)))
        if hasattr(model, "using_meta") and cfg.meta_features:
            stack.enter_context(model.using_meta(metadata_mod.raw_of(s, cfg.meta_features)))
        return predict_whole(model, s, x, cfg)


def device_of(model):
    return getattr(model, "device", None) or torch.device("cpu")


def release(device):
    """Give the GPU memory PyTorch keeps cached back to the device: runs that share a GPU (training.cv --jobs 2
    --gpus 0 0) need what the other's whole-image predictions left reserved."""
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def macro_scores(per, names):
    values = {}
    for name in names:
        scores = [summary[name] for summary in per.values() if name in summary]
        if name == "psnr":
            scores = [v for v in scores if np.isfinite(v)] or scores
        values[name] = float(np.mean(scores)) if scores else float("nan")
    return metrics.with_composite(values)


def score(P, Y, M, organelles):
    """Validation metrics of predictions P against targets Y (N, C, P, P) where mask M (N, C) is set:
    ({metric: mean over the organelles, and ssim_pcc}, {organelle: summary}). With one organelle, its summary."""
    per = {}
    for j, organelle in enumerate(organelles):
        m = M[:, j]
        if bool(m.any()):
            rows = metrics.compute_batch(P[m, j].numpy(), Y[m, j].numpy(), VAL_METRICS)
            per[organelle] = metrics.summarize(rows, VAL_METRICS)
    return macro_scores(per, VAL_METRICS), per


def validate(model, VX, VY, VM, cfg, **inputs):
    """Validation metrics on the fixed patches; inputs: per-patch modality / pixel_size for a refocusing model."""
    inputs = {k: v for k, v in inputs.items() if v is not None}
    P = model.predict(VX, cfg.eval_batch, **inputs) if inputs else model.predict(VX, cfg.eval_batch)
    macro, per = score(P, VY, VM, cfg.organelles)
    return macro, per, P


def whole_val_set(samples_all, cfg, log=print):
    """The whole validation images of val_whole, loaded once: [(sample, x (native size, normalised),
    {organelle: raw target})], spread over the studies, of eval_z_mode."""
    samples = spread_subset(select_z(samples_all, cfg.eval_z_mode), cfg.val_whole, cfg.seed)
    out = []
    for s, x, _, raws, err in prefetch(samples, cfg):
        if err:
            log(f"  val_whole: skipping {s.key}: {err}")
            continue
        out.append((s, x, {o: raw for o, (raw, _) in raws.items()}))
    if not out:
        raise SystemExit("val_whole: no validation image could be read")
    log(f"validation on whole images: {len(out)} images ({cfg.eval_z_mode} slices, "
        f"{sum(len(r) for _, _, r in out)} targets), predicted as the final evaluation predicts, scored as the "
        "organisers score: they pick best.pt")
    return out


@torch.no_grad()
def validate_whole(model, VW, cfg):
    """Official metrics of the whole images of whole_val_set: ({metric: mean over the organelles, and ssim_pcc},
    {organelle: {metric: mean}})."""
    dev, rows = device_of(model), {}
    for s, x, raws in VW:
        pred = predict_sample(model, s, x, cfg)
        for p in s.pairs:
            target = torch.from_numpy(raws[p.organelle].astype(np.float32)).to(dev)
            out = torch.from_numpy(pred[cfg.organelles.index(p.organelle)]).to(dev)
            rows.setdefault(p.organelle, []).append(fast_metrics.compute_official(out, target, WHOLE_METRICS))
        del target, out
    release(dev)
    per = {o: metrics.summarize(r, WHOLE_METRICS) for o, r in rows.items()}
    return macro_scores(per, WHOLE_METRICS), per


def prefetch(pairs, cfg, depth=4):
    """Load pairs in background threads, a few ahead of the GPU, without holding them all in memory."""
    with ThreadPoolExecutor(depth) as pool:
        queue = deque()
        it = iter(pairs)

        def submit():
            p = next(it, None)
            if p is not None:
                queue.append((p, pool.submit(load_sample, p, cfg, False, True)))   # native size, raw targets

        for _ in range(depth):
            submit()
        while queue:
            p, fut = queue.popleft()
            submit()
            try:
                yield p, *fut.result(), None
            except Exception as e:
                yield p, None, None, None, f"{type(e).__name__}: {e}"


def evaluation_settings(cfg, checkpoint, split, label, cohort_id):
    inference = {k: getattr(cfg, k) for k in (
        "eval_whole", "eval_window", "eval_stride", "eval_batch", "patch_size", "pixel_size_um", "norm_lo", "norm_hi",
        "norm_from_catalog", "input_background", "input_background_grid", "input_background_degree", "flatfield",
        "segmentation_mask", "mask_radius", "rules", "families", "amp", "eq_export")}
    settings = {"inference_settings": inference, "inference_id": digest(inference),
                "sampling": {"eval_z_mode": cfg.eval_z_mode, "eval_pairs": cfg.eval_pairs, "seed": cfg.seed}}
    settings["evaluation_id"] = digest([checkpoint, split, label, cohort_id, settings, cfg.save_predictions,
                                        cfg.eval_group_by])
    return settings


def evaluate(model, samples_all, split_name, cfg, out, log, label, *, reuse=False):
    """Publish completed evaluations together and retain previous evaluations for reproducibility."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if reuse and (out / "metrics.json").is_file() and (out / "per_image.csv").is_file():
        samples = spread_subset(select_z(samples_all, cfg.eval_z_mode), cfg.eval_pairs, cfg.seed)
        expected = cohort(describe(p) for sample in samples for p in sample.pairs)
        saved = json.loads((out / "metrics.json").read_text())
        requested = evaluation_settings(cfg, model.checkpoint_id, split_name, label, expected)
        if saved.get("evaluation_id") == requested["evaluation_id"]:
            log(f"reusing {out}: checkpoint, examples and evaluation settings match")
            return saved
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / out.name
        result = _evaluate(model, samples_all, split_name, cfg, stage, log, label)
        from training.run import publish_evaluation
        publish_evaluation(stage, out)
    log(f"  saved {out}")
    return result


def _evaluate(model, samples_all, split_name, cfg, out, log, label):
    """Predict whole images of one set (test, or val) with Hann-blended tiles; score each target a sample has."""
    samples = spread_subset(select_z(samples_all, cfg.eval_z_mode), cfg.eval_pairs, cfg.seed)
    dev = device_of(model)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "panels").mkdir(exist_ok=True)
    how = ("each in one pass, padded to an exact size" if cfg.eval_whole else
           f"tiles of {cfg.patch_size} px every {cfg.eval_stride or cfg.patch_size // 2} px blended with "
           f"{windows.describe(cfg.eval_window)}")
    log(f"evaluation ({label}): {len(samples)} whole {split_name} images (z_mode={cfg.eval_z_mode}), {how}")
    one = len(cfg.organelles) == 1
    focus = (cfg.refocus_placeholder_z_steps if cfg.refocus_enabled or "focus_band" in cfg.eval_group_by else None)
    scorer = features.scorer_of(cfg, dev, log)            # evaluation.fm_weights: feature-space metrics
    if scorer is not None:
        log(f"  and in the features of a pretrained encoder ({scorer.describe()})")
    rows, base_rows, t0 = [], [], time.time()
    successful = invalid = 0
    for i, (s, x, ys, raws, err) in enumerate(prefetch(samples, cfg)):
        if err:
            log(f"  skipping {s.key}: {err}")
            continue
        try:
            pred = predict_sample(model, s, x, cfg)
            if not np.isfinite(pred).all():
                raise FloatingPointError("nonfinite prediction")
        except FloatingPointError as e:
            log(f"  skipping {s.key}: {e}")
            invalid += 1
            continue
        successful += 1
        name = s.key.replace("/", "_")
        for p in s.pairs:
            y, j = ys[p.organelle], cfg.organelles.index(p.organelle)
            info = describe(p, focus)
            raw = raws[p.organelle][0]                     # scored as the organisers do: raw target, 2 / 99.8
            rows.append({**info, **metrics.compute_official(pred[j], raw, shape=True)})   # + shape metrics
            base_rows.append({**info, **metrics.compute_official(x, raw, shape=True)})
            if scorer is not None:
                scorer.add(info, p, pred[j], raw, x)
            if i < cfg.save_predictions:
                save_panel(out / "panels" / (f"{name}.png" if one else f"{name}_{p.organelle}.png"), x, pred[j], y,
                           f"{s.key}{'' if one else ' ' + p.organelle}  SSIM {rows[-1]['ssim']:.3f}  "
                           f"PCC {rows[-1]['pcc']:.3f}")
        if i < cfg.save_predictions:                       # one channel per organelle of cfg.organelles
            tifffile.imwrite(out / "predictions" / f"{name}.tif", (pred[0] if one else pred).astype(np.float32))
        if (i + 1) % 20 == 0:
            log(f"  {i + 1}/{len(samples)} images, {time.time() - t0:.0f}s")
    release(dev)
    if not rows:
        raise ValueError(f"no image could be evaluated ({len(samples)} requested)")
    result = {"coverage": {"requested": len(samples), "successful": successful,
                           "skipped": len(samples) - successful, "invalid_predictions": invalid},
              "checkpoint": label, "split": split_name, "organelles": cfg.organelles, "z_mode": cfg.eval_z_mode,
              "window": windows.describe(cfg.eval_window), "stride": cfg.eval_stride or cfg.patch_size // 2,
              "model": metrics.summarize(rows), "baseline_input_as_prediction": metrics.summarize(base_rows),
              "by_organelle": metrics.summarize_by(rows, "organelle"),
              "by_study": metrics.summarize_by(rows, "study"), "by_modality": metrics.summarize_by(rows, "modality"),
              "by": {field: metrics.summarize_by(rows, field) for field in cfg.eval_group_by if field in rows[0]}}
    if hasattr(model, "fold_ids"):
        result["fold_ids"] = model.fold_ids
    elif cfg.split_folds:
        result["fold_ids"] = [cfg.split_fold]
    result["cohort_id"] = cohort(rows)
    result["checkpoint_id"] = getattr(model, "checkpoint_id", None)
    result.update(evaluation_settings(cfg, result["checkpoint_id"], split_name, label, result["cohort_id"]))
    result["leaderboard"] = leaderboard.columns(result)
    if scorer is not None:                                 # features_<encoder>.json, _per_image.csv, .npz
        result["features"] = scorer.finish(out, report=False)
    (out / "metrics.json").write_text(json.dumps(json_metrics(result), indent=1, allow_nan=False))
    with open(out / "per_image.csv", "w", newline="") as f:
        names = [*metrics.ALL, *metrics.SHAPE]
        w = csv.writer(f)
        families = [f for f in rows[0] if f not in META_COLUMNS and f not in names
                    and f not in ("key", "study", "modality", "z", "focus_offset", "focus_band")]
        families += [f for f in ("focus_offset", "focus_band") if f in rows[0]]     # refocus: at the end
        w.writerow(["key", "study", "modality", "z", *names, *[f"baseline_{n}" for n in names], *META_COLUMNS,
                    *families])
        for r, b in zip(rows, base_rows):
            w.writerow([r["key"], r["study"], r["modality"], r["z"],
                        *[f"{r[n]:.6g}" for n in names], *[f"{b[n]:.6g}" for n in names],
                        *[r[c] for c in META_COLUMNS], *[r.get(f, "unknown") for f in families]])
    m, b = result["model"], result["baseline_input_as_prediction"]
    log("  (official normalisation: percentiles 2 / 99.8 of each image, unclipped; MAE and E_dist: mean / median)")
    log(f"  model   : SSIM {m['ssim']:.4f}  PCC {m['pcc']:.4f}  MAE {m['mae']:.4g} / {m['mae_median']:.4g}  "
        f"E_dist {m['ed']:.4g} / {m['ed_median']:.4g}  PSNR {m['psnr']:.2f}")
    log(f"  baseline: SSIM {b['ssim']:.4f}  PCC {b['pcc']:.4f}  MAE {b['mae']:.4g} / {b['mae_median']:.4g}  "
        f"E_dist {b['ed']:.4g} / {b['ed_median']:.4g}  PSNR {b['psnr']:.2f}   (input used as the prediction)")
    if not one:
        for o, v in result["by_organelle"].items():
            log(f"  {o:<12}: n={v['n']:<4} SSIM {v['ssim']:.4f}  PCC {v['pcc']:.4f}  MAE {v['mae']:.4g}  "
                f"E_dist {v['ed']:.4g}  C_dist {v['cd']:.4f}")
    if "dice" in m:                                       # how the structures are predicted (metrics.SHAPE)
        log(f"  shapes  : SSIM foreground {m.get('ssim_fg', float('nan')):.4f} / background "
            f"{m.get('ssim_bg', float('nan')):.4f}  Dice {m['dice']:.4f}  foreground brightness "
            f"{m.get('fg_ratio', float('nan')):.3f}   (baseline: SSIM fg {b.get('ssim_fg', float('nan')):.4f}, "
            f"Dice {b.get('dice', float('nan')):.4f})")
        if not one:
            for o, v in result["by_organelle"].items():
                log(f"  {o:<12}: SSIM fg {v.get('ssim_fg', float('nan')):.4f}  bg {v.get('ssim_bg', float('nan')):.4f}"
                    f"  Dice {v.get('dice', float('nan')):.4f}  fg brightness {v.get('fg_ratio', float('nan')):.3f}")
    board = {k: v for k, v in result["leaderboard"].items() if v is not None}
    if board:
        log("  leaderboard columns: " + "  ".join(f"{k} {v:.4g}" for k, v in board.items()))
    for s, v in result["by_study"].items():
        log(f"  study {s:>3}: n={v['n']:<4} SSIM {v['ssim']:.4f}  PCC {v['pcc']:.4f}")
    if scorer is not None:
        scorer.report()
    return result
