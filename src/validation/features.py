"""Feature-space metrics: how close a prediction is to its target in the representation of an encoder pretrained on
fluorescence microscopy, next to the pixel metrics the challenge ranks.

Why. SSIM, PCC and MAE compare pixels. A blurred prediction keeps a high PCC; a sharp one that puts a filament a few
pixels off loses on all three; none of them says whether the prediction looks like the organelle. An encoder trained
on many fluorescence images represents what their structures look like (texture, shape, continuity), so distances in
its features measure that: the idea of perceptual metrics (LPIPS, Zhang et al. 2018; FID, Heusel et al. 2017) with
an encoder of the same domain instead of one trained on ImageNet. The encoders meant here are STED-FM's (Bilodeau et
al., Nature Methods 2026, doi:10.1038/s41592-026-03358-6; code github.com/FLClab/STED-FM): timm's vit_small_patch16_224
with one input channel, trained as a masked autoencoder (He et al. 2022; lightly's MAE in Lightning) on 224 px crops
of single-channel images scaled to [0, 1] (img / 255 of 8-bit images, no mean / std): what this module gives it with
fm_mean 0, fm_std 1. Their embedding of an image ("avg" pooling) is the mean of the patch tokens after the final
norm: fm_pool mean. The same network was pretrained on four datasets (validation/vit.py's PRESETS, fm_weights: jump,
hpa, sted, sim). The one to start from is jump: JUMP Cell Painting, high-throughput images of cultured cells whose
stains include DNA, mitochondria and actin, three of our four organelles (not tubulin), each channel an image of its
own, as ours are; its pretraining images were min-max scaled to [0, 1] each, ours are the organisers' percentiles
clipped to [0, 1]. sted (about a million STED super-resolution images, STED-FM itself) is further from our images.
None of them is a model of our task: an encoder here is an instrument that compares a prediction with its target
(both fluorescence), and how well its features transfer is measured rather than assumed (the probe's ceiling below,
the encoders against each other, and fm_weights: random, the same network with random weights, as the control).

The weights, Lightning checkpoints in zip archives whose encoder is under backbone.vit., are downloaded the first time
a preset is named, into LMC_MODELS_DIR (data/models); validation/vit.py reads them (src/validation/README.md).

What (evaluation.fm_weights; every whole image of the final evaluation):
  Each image (prediction, raw target, and the transmitted-light input as the baseline) is normalised as the
  organisers normalise (its own percentiles 2 / 99.8), clipped to [0, 1], resampled to fm_pixel_um if set, mapped
  to (image - fm_mean) / fm_std and cut into crops of fm_crop px: a grid over the whole image, its last row and column
  flush with the edges. Crops where the target has less foreground than a training tile must have (min_fg of its
  pixels above fg_thresh) are left out (all are kept when none has enough). The encoder gives each crop its patch
  tokens (16 x 16 px each) and one pooled embedding (fm_pool: their mean, or the class token).

  per image (features_per_image.csv; mean / median per organelle, study, modality in features.json):
    fm_cd     cosine distance between the pooled embeddings of the prediction's and the target's crops at the same
              place, mean over the crops                                       lower is better, 0 .. 2
    fm_tcd    the same per patch token, mean over the tokens: local, LPIPS-like  lower is better, 0 .. 2
    fm_probe  share of the prediction's crops the probe below takes for the organelle it should be
                                                                               higher is better, 0 .. 1
    each also for the input used as the prediction (baseline_*): the floor.
  per organelle (features.json):
    fd        Fréchet distance between the embeddings of the predicted crops and of the target crops (FID's formula):
              whether the predictions are distributed like real images; blur and invented structures both raise it.
              Biased upwards with few crops: compare runs scored on the same images. fd_baseline: the inputs'.
    probe     a linear classifier (multinomial logistic regression, L2, classes weighted) told the organelle from the
              embeddings of the TARGET crops of some studies and applied to the other studies (whole studies held
              out, PROBE_FOLDS folds): it never judges a study it was fitted on, and it doesn't depend on the run, so
              every run scored on the same images meets the same probe. Balanced accuracy on the held-out targets
              (how separable the organelles are in these features: the ceiling), predictions (does each predicted
              channel look like its organelle?) and inputs (the floor), and the confusion matrices (rows: the true
              organelle). Needs two organelles or more and two studies or more.

Files in the evaluation's folder, one set per encoder (<tag>: the preset's name, 'random', or the weights file's
stem): features_<tag>.json (all of the above, the encoder and the settings), features_<tag>_per_image.csv and
features_<tag>.npz (the pooled embeddings of up to KEEP crops per target, spread over the image: what fd and the
probe use, for further analyses). The evaluation's metrics.json also gets the main numbers, under "features".

Commands (no retraining: they predict the run's final evaluation images again, as its evaluation did, once for all
the encoders given):
    python -m validation.features --run runs/<run> --weights jump random          # eval_<checkpoint>/features_*
    python -m validation.features --cv runs/lmc2_screen_ref --weights jump random  # every fold run of a CV
    python -m validation.features --compare runs/a/eval_best runs/b/eval_best     # side by side, per encoder
    python -m validation.vit --check jump                                          # download, what the weights hold
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from preprocessing.images import resample, setting
from validation import metrics
from validation.vit import PRESETS

PER_IMAGE = ("fm_cd", "fm_tcd", "fm_probe")
HIGHER_IS_BETTER = {"fm_cd": False, "fm_tcd": False, "fm_probe": True, "fd": False}
KEEP = 16                     # crops per target kept for fd, the probe and features.npz
PROBE_FOLDS = 5               # whole studies held out per fold
PROBE_L2 = 1e-3               # the probe's weight decay (on standardised embeddings)
ORGANELLE_ORDER = ("Nucleus", "Mitochondria", "Tubulin", "Actin")
FIRST_COLUMNS = ("key", "study", "modality", "z", "organelle", "crops")
_ENCODERS = {}                # (weights, device) -> (encoder, info): each loaded once per process


def quiet(*_):
    pass


def encoder(weights, device, log=print):
    """(frozen ViT on `device`, {what was read}) of evaluation.fm_weights, loaded once per process (a preset
    downloaded the first time)."""
    key = (str(weights), str(device))
    if key not in _ENCODERS:
        from validation.vit import load_vit
        m, info = load_vit(str(weights), log=log)
        _ENCODERS[key] = (m.to(device), info)
    return _ENCODERS[key]


def encoder_tag(weights):
    """The encoder's name in file names: the preset's ('jump'), 'random' ('random1' for random:1), the file's stem."""
    w = str(weights or "")
    name = w if w in PRESETS else w.replace(":", "") if w.startswith("random") else Path(w).stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name) or "encoder"


def feature_files(folder):
    """{tag: features_<tag>.json} of an evaluation folder."""
    return {p.name[len("features_"):-len(".json")]: p for p in sorted(Path(folder).glob("features_*.json"))}


def organelle_key(o):
    return (ORGANELLE_ORDER.index(o), o) if o in ORGANELLE_ORDER else (len(ORGANELLE_ORDER), str(o))


# ============================================================================ images and crops
def official01(image):
    """The organisers' normalisation (percentiles 2 / 99.8 of the image, metrics.lmc_normalize), clipped to [0, 1]:
    the same for a prediction on any intensity scale and for a raw target."""
    return np.clip(metrics.lmc_normalize(image), 0, 1).astype(np.float32)


def starts(n, c):
    """Starts of crops of c px covering n px (n >= c): every c, the last one flush with the end."""
    s = list(range(0, n - c + 1, c))
    if s[-1] + c < n:
        s.append(n - c)
    return s


def crop_size(shape, crop, patch):
    """fm_crop, or the image's shorter side where it is smaller, as a multiple of the patch size."""
    c = min(crop, *shape)
    return max(patch, c - c % patch)


def pad_to(a, c):
    """a with zeros added below and right up to c x c where it is smaller."""
    h, w = a.shape
    return a if h >= c and w >= c else np.pad(a, ((0, max(0, c - h)), (0, max(0, c - w))))


def spread(n, k):
    """Indices of at most k of n items, evenly spread."""
    return np.unique(np.linspace(0, n - 1, min(n, k)).round().astype(int)) if n else np.zeros(0, int)


# ============================================================================ set-level statistics
def frechet(a, b):
    """Fréchet distance between Gaussians fitted to two sets of embeddings (n, D) (Heusel et al. 2017):
    |mu_a - mu_b|^2 + Tr(S_a + S_b - 2 (S_a S_b)^(1/2)); the trace of the root as the sum of the square roots of the
    eigenvalues of S_a^(1/2) S_b S_a^(1/2) (the same eigenvalues, symmetric, so no complex roots). None below 2 each."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 2 or len(b) < 2:
        return None
    s1, s2 = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    w, v = np.linalg.eigh(s1)
    r1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = r1 @ s2 @ r1
    root = np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum()
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * root)


def probe_folds(studies, k=PROBE_FOLDS):
    """({study: fold}, number of folds): whole studies in min(k, studies) folds, balanced by their number of crops
    (largest first, each to the lightest fold)."""
    counts = Counter(studies)
    k = min(k, len(counts))
    load, out = [0] * k, {}
    for s, n in sorted(counts.items(), key=lambda t: (-t[1], str(t[0]))):
        f = int(np.argmin(load))
        out[s] = f
        load[f] += n
    return out, k


def fit_probe(X, y, n_classes, l2=PROBE_L2, steps=100):
    """Multinomial logistic regression on standardised X (n, D), labels y (n,), each class weighted by the inverse
    of its count (L-BFGS, float64); returns predict(A) -> labels."""
    X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    counts = torch.bincount(y, minlength=n_classes).double()
    present = int((counts > 0).sum())
    weight = torch.where(counts > 0, len(y) / (present * counts.clamp(min=1)), torch.zeros_like(counts))
    W = torch.zeros(X.shape[1], n_classes, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(n_classes, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Z @ W + b, y, weight=weight) + l2 * (W * W).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    W, b = W.detach(), b.detach()
    return lambda A: (((torch.as_tensor(np.asarray(A), dtype=torch.float64) - mu) / sd) @ W + b).argmax(1).numpy()


def balanced_accuracy(conf):
    """Mean recall over the classes that occur (rows of the confusion matrix with any count)."""
    rows = conf.sum(1)
    return float(np.mean([conf[i, i] / rows[i] for i in range(len(conf)) if rows[i]])) if rows.any() else None


def probe(kept):
    """The organelle probe of `kept` ([{organelle, study, target, pred, input}], embeddings (k, D) each): the summary
    of features.json, and each entry's 'probe' / 'probe_base' (share of its predicted / input crops taken for its
    organelle) where its study was held out in a fold the probe could be fitted for."""
    classes = sorted({e["organelle"] for e in kept}, key=organelle_key)
    studies = {e["study"] for e in kept}
    if len(classes) < 2 or len(studies) < 2:
        why = "one organelle" if len(classes) < 2 else "one study"
        return {"skipped": f"needs two organelles and two studies: {why} only"}
    index = {o: i for i, o in enumerate(classes)}
    fold_of, k = probe_folds([e["study"] for e in kept for _ in range(len(e["target"]))])
    conf = {s: np.zeros((len(classes), len(classes)), dtype=int) for s in ("target", "prediction", "input")}
    fitted = 0
    for f in range(k):
        train = [e for e in kept if fold_of[e["study"]] != f and len(e["target"])]
        y = np.concatenate([np.full(len(e["target"]), index[e["organelle"]]) for e in train]) if train else []
        if len(set(np.asarray(y).tolist())) < 2:
            continue                                      # this fold's training studies have one organelle
        predict = fit_probe(np.concatenate([e["target"] for e in train]), y, len(classes))
        fitted += 1
        for e in kept:
            if fold_of[e["study"]] != f or not len(e["target"]):
                continue
            t = index[e["organelle"]]
            for name, part in (("target", "target"), ("prediction", "pred"), ("input", "input")):
                got = predict(e[part])
                np.add.at(conf[name], (np.full(len(got), t), got), 1)
                if part != "target":
                    e["probe" if part == "pred" else "probe_base"] = float((got == t).mean())
    if not fitted:
        return {"skipped": "no fold had two organelles among its training studies"}
    recall = {name: {o: (float(m[i, i] / m[i].sum()) if m[i].sum() else None) for i, o in enumerate(classes)}
              for name, m in conf.items()}
    return {"classes": classes, "folds": k, "folds_fitted": fitted, "studies": len(studies), "chance": 1 / len(classes),
            "balanced_accuracy": {name: balanced_accuracy(m) for name, m in conf.items()}, "recall": recall,
            "confusion": {name: m.tolist() for name, m in conf.items()}}


# ============================================================================ the scorer
class FeatureScorer:
    """The feature-space metrics of one evaluation: add() each (prediction, target) evaluate() scores, then
    finish(out) writes the files and returns the summary for metrics.json. `enc`: an (encoder, info) to use instead
    of loading cfg.fm_weights."""

    def __init__(self, cfg, device, log=print, enc=None):
        self.cfg, self.device, self.log = cfg, torch.device(device), log
        self.enc, self.info = enc if enc is not None else encoder(cfg.fm_weights, self.device, log)
        self.enc.to(self.device)
        self.tag = encoder_tag(cfg.fm_weights)
        self.rows, self.base_rows, self.kept, self.t0 = [], [], [], time.time()

    def describe(self):
        c = self.cfg
        return (f"{self.tag}: {self.info['arch']['dim']}-d {c.fm_pool} embeddings of {c.fm_crop} px crops"
                f"{f' at {c.fm_pixel_um:g} µm/px' if c.fm_pixel_um else ''}")

    def settings(self):
        c = self.cfg
        return {"weights": str(c.fm_weights), "tag": self.tag, "file": self.info.get("file"),
                "arch": self.info["arch"], "pool": c.fm_pool, "crop": c.fm_crop,
                "pixel_um": c.fm_pixel_um, "mean": c.fm_mean, "std": c.fm_std, "keep": KEEP,
                "normalisation": "percentiles 2 / 99.8 of each image, clipped to [0, 1]",
                "crops": "grid; kept where the target has min_fg of its pixels above fg_thresh"}

    def _embed(self, crops):
        """(pooled embeddings (N, D), patch tokens (N, h, w, D)) of crops (N, s, s) in [0, 1], float32."""
        pooled, tokens = [], []
        for i in range(0, len(crops), self.cfg.fm_batch):
            x = torch.from_numpy(np.ascontiguousarray(crops[i:i + self.cfg.fm_batch])).to(self.device)[:, None]
            x = (x - self.cfg.fm_mean) / self.cfg.fm_std
            if self.enc.in_chans > 1:
                x = x.expand(-1, self.enc.in_chans, -1, -1)
            cls, tok = self.enc(x)
            pooled.append(self.enc.pool(cls, tok, self.cfg.fm_pool).float())
            tokens.append(tok.float())
        return torch.cat(pooled), torch.cat(tokens)

    @torch.no_grad()
    def add(self, info, pair, pred, target_raw, x):
        """Score one prediction (H, W; any intensity scale) of `pair` against its raw target; x, the input (H, W),
        is scored the same way as the baseline. info: the row's metadata (evaluate.describe)."""
        images = [official01(a) for a in (pred, target_raw, x)]
        px = getattr(pair, "pixel_size", None)
        if self.cfg.fm_pixel_um and px:
            images = [np.clip(resample(a, px / self.cfg.fm_pixel_um), 0, 1) for a in images]
        c = crop_size(images[0].shape, self.cfg.fm_crop, self.enc.patch)
        images = [pad_to(a, c) for a in images]
        H, W = images[0].shape
        boxes = [(i, j) for i in starts(H, c) for j in starts(W, c)]
        thresh, min_fg = setting(pair, self.cfg, "fg_thresh"), setting(pair, self.cfg, "min_fg")
        fg = np.array([(images[1][i:i + c, j:j + c] > thresh).mean() for i, j in boxes])
        if (fg >= min_fg).any():
            boxes = [b for b, f in zip(boxes, fg) if f >= min_fg]
        crops = [np.stack([a[i:i + c, j:j + c] for i, j in boxes]) for a in images]
        (ep, tp), (et, tt), (ei, ti) = (self._embed(cr) for cr in crops)
        dist = lambda a, b: float((1 - F.cosine_similarity(a, b, dim=-1)).mean())
        self.rows.append({**info, "crops": len(boxes), "fm_cd": dist(ep, et), "fm_tcd": dist(tp, tt)})
        self.base_rows.append({**info, "crops": len(boxes), "fm_cd": dist(ei, et), "fm_tcd": dist(ti, tt)})
        pick = torch.from_numpy(spread(len(boxes), KEEP)).to(self.device)
        self.kept.append({"organelle": info.get("organelle", "unknown"), "study": info.get("study"),
                          "key": info.get("key", ""), "pred": ep[pick].cpu().numpy(),
                          "target": et[pick].cpu().numpy(), "input": ei[pick].cpu().numpy()})

    def finish(self, out, report=True):
        """Probe, Fréchet distances, summaries; writes features_<tag>.json, features_<tag>_per_image.csv and
        features_<tag>.npz in `out`; logs them (report, else later with report()); returns the summary for
        metrics.json (None without any image)."""
        if not self.rows:
            return None
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        pr = probe(self.kept)
        for r, b, e in zip(self.rows, self.base_rows, self.kept):
            r["fm_probe"], b["fm_probe"] = e.get("probe", float("nan")), e.get("probe_base", float("nan"))
        names = list(PER_IMAGE)
        by_organelle = {}
        for o in sorted({r["organelle"] for r in self.rows}, key=organelle_key):
            mine = [i for i, r in enumerate(self.rows) if r["organelle"] == o]
            stack = lambda part: np.concatenate([self.kept[i][part] for i in mine])
            s = metrics.summarize([self.rows[i] for i in mine], names)
            base = metrics.summarize([self.base_rows[i] for i in mine], names)
            s.update({f"baseline_{k}": base[k] for k in names if k in base})
            s.update({"crops_kept": int(len(stack("target"))), "fd": frechet(stack("pred"), stack("target")),
                      "fd_baseline": frechet(stack("input"), stack("target"))})
            by_organelle[o] = s
        result = {"encoder": self.settings(), "images": len({r["key"] for r in self.rows}), "targets": len(self.rows),
                  "crops": int(sum(r["crops"] for r in self.rows)),
                  "model": metrics.summarize(self.rows, names),
                  "baseline_input_as_prediction": metrics.summarize(self.base_rows, names),
                  "by_organelle": by_organelle, "probe": pr,
                  "by_study": metrics.summarize_by(self.rows, "study", names),
                  "by_modality": metrics.summarize_by(self.rows, "modality", names)}
        (out / f"features_{self.tag}.json").write_text(json.dumps(result, indent=1))
        self._write_rows(out / f"features_{self.tag}_per_image.csv", names)
        self._write_embeddings(out / f"features_{self.tag}.npz")
        self.result = result
        if report:
            self.report()
        return {"encoder": result["encoder"]["weights"], "files": f"features_{self.tag}.*",
                "model": {k: result["model"].get(k) for k in names},
                "baseline_input_as_prediction": {k: result["baseline_input_as_prediction"].get(k) for k in names},
                "by_organelle": {o: {k: v.get(k) for k in (*names, "fd", "fd_baseline")}
                                 for o, v in by_organelle.items()},
                "probe_balanced_accuracy": pr.get("balanced_accuracy", pr.get("skipped"))}

    def _write_rows(self, path, names):
        extra = [k for k in self.rows[0] if k not in FIRST_COLUMNS and k not in names]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([*FIRST_COLUMNS, *names, *[f"baseline_{n}" for n in names], *extra])
            for r, b in zip(self.rows, self.base_rows):
                w.writerow([r.get(k, "") for k in FIRST_COLUMNS] + [f"{r[n]:.6g}" for n in names]
                           + [f"{b[n]:.6g}" for n in names] + [r.get(k, "") for k in extra])

    def _write_embeddings(self, path):
        owner = np.concatenate([np.full(len(e["target"]), i) for i, e in enumerate(self.kept)])
        part = lambda p: np.concatenate([e[p] for e in self.kept]).astype(np.float16)
        np.savez_compressed(path, pred=part("pred"), target=part("target"), input=part("input"), row=owner,
                            key=np.array([e["key"] for e in self.kept]),
                            organelle=np.array([e["organelle"] for e in self.kept]),
                            study=np.array([str(e["study"]) for e in self.kept]))

    def report(self, log=None):
        """Log finish()'s results."""
        log, result = log or self.log, getattr(self, "result", None)
        if result is None:
            return
        m, b = result["model"], result["baseline_input_as_prediction"]
        fmt = lambda d, k: f"{d[k]:.4f}" if k in d else "-"
        log(f"  features ({self.describe()}; {result['crops']} crops, {time.time() - self.t0:.0f}s):")
        log(f"    model   : fm_cd {fmt(m, 'fm_cd')}  fm_tcd {fmt(m, 'fm_tcd')}  fm_probe {fmt(m, 'fm_probe')}")
        log(f"    baseline: fm_cd {fmt(b, 'fm_cd')}  fm_tcd {fmt(b, 'fm_tcd')}  fm_probe {fmt(b, 'fm_probe')}"
            "   (input used as the prediction)")
        for o, v in result["by_organelle"].items():
            fd = f"{v['fd']:.4g}" if v.get("fd") is not None else "-"
            fdb = f"{v['fd_baseline']:.4g}" if v.get("fd_baseline") is not None else "-"
            log(f"    {o:<12}: n={v['n']:<4} fm_cd {fmt(v, 'fm_cd')}  fm_tcd {fmt(v, 'fm_tcd')}  "
                f"fm_probe {fmt(v, 'fm_probe')}  FD {fd} (input {fdb})")
        pr = result["probe"]
        if "skipped" in pr:
            log(f"    organelle probe: skipped ({pr['skipped']})")
        else:
            acc = {k: ("-" if v is None else f"{v:.3f}") for k, v in pr["balanced_accuracy"].items()}
            log(f"    organelle probe ({len(pr['classes'])} organelles, {pr['folds_fitted']} folds by study), balanced "
                f"accuracy: targets {acc['target']}  predictions {acc['prediction']}  inputs {acc['input']}  "
                f"(chance {pr['chance']:.3f})")


def scorer_of(cfg, device, log=print):
    """A FeatureScorer for an evaluation with evaluation.fm_weights, else None."""
    return FeatureScorer(cfg, device, log) if getattr(cfg, "fm_weights", "") else None


# ============================================================================ existing runs
def checkpoint_name(run_dir, checkpoint):
    """(checkpoint to load, its name in folder names): best falls back to latest when the run has no best.pt."""
    if checkpoint in ("best", "latest"):
        if checkpoint == "best" and not (Path(run_dir) / "checkpoints" / "best.pt").exists():
            checkpoint = "latest"
        return checkpoint, checkpoint
    return checkpoint, Path(checkpoint).stem


def score_run(run_dir, weights, checkpoint="best", device="auto", eval_pairs=None, eval_z_mode=None, settings=None,
              log=print):
    """The feature-space metrics of a trained run's final evaluation images, predicted again as its evaluation
    predicted them (its split, eval_pairs, eval_z_mode, seed): written into eval_<checkpoint>/ next to that
    evaluation's own files. weights: one encoder or several (each prediction made once, scored by each); settings:
    other fm_* values ({flat name: value}). Returns each encoder's summary."""
    from inference.predict import load_run
    from preprocessing.pairs import select_z, spread_subset
    from preprocessing.split import load_splits
    from training.train import final_set
    from validation.evaluate import describe, device_of, predict_sample, prefetch, release

    run_dir = Path(run_dir).resolve()
    ckpt, name = checkpoint_name(run_dir, checkpoint)
    model, cfg, epoch = load_run(run_dir, ckpt, device)
    cfg.split_file = str(run_dir / "split.json")              # the run's split, even if more data arrived since
    weights = [weights] if isinstance(weights, (str, Path)) else list(weights)
    changes = {"fm_weights": str(weights[0]), **(settings or {})}
    changes.update({k: v for k, v in (("eval_pairs", eval_pairs), ("eval_z_mode", eval_z_mode)) if v is not None})
    cfg = cfg.replace(**changes)
    _, val_all, test_all, _ = load_splits(cfg, quiet)
    final, split_name = final_set(val_all, test_all)
    samples = spread_subset(select_z(final, cfg.eval_z_mode), cfg.eval_pairs, cfg.seed)
    other = eval_pairs is not None or eval_z_mode is not None
    out = run_dir / (f"eval_{name}" + (f"_{cfg.eval_z_mode}{cfg.eval_pairs}" if other else ""))
    dev = device_of(model)
    focus = cfg.refocus_placeholder_z_steps if cfg.refocus_enabled or "focus_band" in cfg.eval_group_by else None
    scorers = [FeatureScorer(cfg.replace(fm_weights=str(w)), dev, log) for w in weights]
    log(f"{run_dir.name}: {ckpt} (epoch {epoch}); {len(samples)} {split_name} "
        f"images ({cfg.eval_z_mode} slices) -> {out.name}/; " + "; ".join(sc.describe() for sc in scorers))
    with torch.no_grad():
        for i, (s, x, _, raws, err) in enumerate(prefetch(samples, cfg)):
            if err:
                log(f"  skipping {s.key}: {err}")
                continue
            pred = predict_sample(model, s, x, cfg)
            for p in s.pairs:
                for scorer in scorers:
                    scorer.add(describe(p, focus), p, pred[cfg.organelles.index(p.organelle)], raws[p.organelle][0], x)
            if (i + 1) % 20 == 0:
                log(f"  {i + 1}/{len(samples)} images")
    release(dev)
    return [scorer.finish(out) for scorer in scorers]


def cv_runs(cv_dir):
    """The fold runs of a cross-validation folder (not its pretraining runs)."""
    from training.cv import is_pretrain
    return [p for p in sorted(Path(cv_dir).iterdir())
            if (p / "summary.json").exists() and (p / "config.yaml").exists() and not is_pretrain(p)]


def compare(folders, encoders=None, log=print):
    """Each evaluation folder's features_<tag>.json side by side, a row per folder and encoder (only `encoders`'
    tags if given): per organelle fm_cd / fm_tcd / fm_probe / FD, and the probe's balanced accuracy on the
    predictions. Numbers of different encoders aren't on one scale: compare runs within an encoder."""
    found = []
    for f in folders:
        files = {t: p for t, p in feature_files(f).items() if not encoders or t in encoders}
        if not files:
            log(f"{f}: no features_<encoder>.json (python -m validation.features --run ...)")
        found += [(Path(f), t, json.loads(p.read_text())) for t, p in files.items()]
    if not found:
        return
    found.sort(key=lambda item: (item[1], str(item[0])))                   # grouped by encoder
    organelles = sorted({o for _, _, r in found for o in r["by_organelle"]}, key=organelle_key)
    num = lambda v, w=7: f"{v:>{w}.4f}" if isinstance(v, (int, float)) and math.isfinite(v) else f"{'-':>{w}}"
    log(f"{'':<48}{'':<10}" + "".join(f"{o:^36}" for o in organelles) + f"{'probe':>9}")
    log(f"{'evaluation':<48}{'encoder':<10}" + "".join(f"{'fm_cd':>9}{'fm_tcd':>9}{'probe':>9}{'FD':>9}"
                                                    for _ in organelles) + f"{'bal.acc':>9}")
    for f, tag, r in found:
        label = f"{f.parent.name}/{f.name}"[-47:]
        cells = ""
        for o in organelles:
            v = r["by_organelle"].get(o, {})
            cells += num(v.get("fm_cd"), 9) + num(v.get("fm_tcd"), 9) + num(v.get("fm_probe"), 9) + num(v.get("fd"), 9)
        acc = (r["probe"].get("balanced_accuracy") or {}).get("prediction")
        log(f"{label:<48}{tag[:9]:<10}{cells}{num(acc, 9)}")
    log("fm_cd, fm_tcd, FD: lower is better; probe (share of crops taken for the right organelle), bal.acc: higher")


def main():
    parser = argparse.ArgumentParser(description="Feature-space metrics of trained runs with a pretrained encoder "
                                                 "(see the module docstring).")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--run", nargs="+", help="run folders (runs/<run>)")
    what.add_argument("--cv", nargs="+", help="cross-validation folders: each of their fold runs")
    what.add_argument("--compare", nargs="+", help="evaluation folders with features_<encoder>.json, side by side")
    parser.add_argument("--weights", nargs="+", help=f"encoders: {' | '.join(PRESETS)} (STED-FM's ViT-S, downloaded "
                                                     "the first time), a checkpoint file, random (the control); "
                                                     "--compare: only these encoders' files")
    parser.add_argument("--checkpoint", default="best", help="best | latest | path to a .pt file")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--eval-pairs", type=int, default=None, help="other than the run's eval_pairs (0 = all): "
                                                                     "into eval_<...>_<z mode><pairs>/")
    parser.add_argument("--eval-z-mode", choices=["all", "middle", "best"], default=None,
                        help="other than the run's eval_z_mode")
    for flag, kind, default, text in (("--fm-pool", str, None, "mean | cls"), ("--fm-crop", int, None, "crop size (px)"),
                                      ("--fm-pixel-um", float, None, "resample to this pixel size (µm); 0 = native"),
                                      ("--fm-mean", float, None, "encoder input = (image - mean) / std"),
                                      ("--fm-std", float, None, "see --fm-mean"),
                                      ("--fm-batch", int, None, "crops per encoder batch")):
        parser.add_argument(flag, type=kind, default=default, help=f"{text} (default: the run's config's)")
    args = parser.parse_args()
    if args.compare:
        compare(args.compare, args.weights and [encoder_tag(w) for w in args.weights])
        return
    if not args.weights:
        parser.error("--weights is needed with --run / --cv")
    settings = {k: v for k, v in vars(args).items() if k.startswith("fm_") and v is not None}
    runs = [Path(r) for r in args.run] if args.run else [r for d in args.cv for r in cv_runs(d)]
    if not runs:
        raise SystemExit("no fold runs (folders with summary.json and config.yaml) there")
    for run in runs:
        score_run(run, args.weights, args.checkpoint, args.device, args.eval_pairs, args.eval_z_mode, settings)


if __name__ == "__main__":
    main()
