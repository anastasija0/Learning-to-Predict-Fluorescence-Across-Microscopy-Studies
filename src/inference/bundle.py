"""One file per ensemble: the fold models of a cross-validation as a single TorchScript network, for the submission.

    python -m inference.bundle runs/lmc2_screen_loss                  # -> runs/lmc2_screen_loss/ensemble_unet.pt
    python -m inference.bundle runs/cv_all_lmc1_study_5fold_lmdb      # one file per group: ensemble_pix2pix.pt, ...
    python -m inference.bundle runs/lmc2_screen_loss --archs unet --out /somewhere/loss.pt

The file holds the fold generators of a group (an architecture, as training.cv --ensemble groups them: the same
finished folds, each run's checkpoints/best.pt, the equivariant ones exported to plain PyTorch as model.eq_export
predicts with), traced into one module:

    tiles (N, C_in, P, P) in [0, 1]  ->  (N, C, P, P) in [0, 1]

the mean of the folds' outputs, each clamped to [0, 1] as a model's predict does: what --ensemble evaluates. C_in is
1 (the transmitted-light image), C the organelles in info["organelles"] order, P the patch size. Loading it needs
PyTorch only (>= the version that wrote it, info["torch"]): no escnn, no code of this repository.

    extra = {"lmc_ensemble.json": ""}
    net = torch.jit.load("ensemble_unet.pt", map_location="cuda", _extra_files=extra).eval()
    info = json.loads(extra["lmc_ensemble.json"])

With this repository it predicts as a run does (tiles, Hann blending), and --run takes it:

    python -m inference.predict --run runs/lmc2_screen_loss/ensemble_unet.pt --input image.ome.tiff --out pred/

lmc_ensemble.json, stored in the file next to the network, says how to use it:
- organelles, input_channels, patch_size, any_size (whether the trace also holds for other sizes than P x P),
  amp (the runs predicted under float16 autocast on a GPU);
- tiles: eval_stride (0 = P // 2) and eval_window, how the evaluation blended them;
- normalisation: norm_lo / norm_hi (each image's own percentiles to [0, 1]), pixel_size_um (0: native),
  input_background, flatfield;
- folds: each fold's run, epoch and validation score; scores: the ensemble's test scores, where evaluated;
- check: the traced module against the folds' own models on random tiles (largest absolute difference);
- config: the first fold's config.yaml, the settings inference.predict reads.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

FORMAT = "lmc-ensemble/1"
INFO = "lmc_ensemble.json"


class MeanOfFolds(nn.Module):
    """Tiles in [0, 1] -> the mean of the folds' predictions in [0, 1]: each network's [-1, 1] output scaled back and
    clamped as ImageModel.predict does, added in the folds' order as Ensemble.predict does."""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x01):
        x = x01 * 2 - 1
        total = None
        for net in self.nets:
            y = ((net(x) + 1) / 2).float()
            y = torch.where(y.isfinite(), y.clamp(0, 1), y)
            total = y if total is None else total + y
        return total / len(self.nets)


def unsupported(cfg):
    """Why a run can't be packed (None if it can): the module takes only the image tiles."""
    if getattr(cfg, "boost_prev", ""):
        return "a boosting stage after the first (it needs the previous stage's predictions)"
    if getattr(cfg, "refocus_enabled", False):
        return "a refocusing run (it needs each input's modality and pixel size)"
    if getattr(cfg, "meta_features", None):
        return "conditioned on metadata (model.meta_features)"
    return None


def _scores(path, checkpoint_id):
    """{organelle: {ssim, pcc}} and the leaderboard columns of an evaluation folder, if it was scored."""
    f = Path(path) / "metrics.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text())
    if m.get("checkpoint_id") != checkpoint_id:
        return None
    by = {o: {k: v.get(k) for k in ("n", "ssim", "pcc", "mae")} for o, v in m.get("by_organelle", {}).items()}
    return {"images": m.get("model", {}).get("n"), "checkpoint": m.get("checkpoint"), "by_organelle": by,
            "leaderboard": m.get("leaderboard")}


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).resolve().parent).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def pack(cv_dir, group, runs, out, log=print, check_tiles=3):
    """Write group's fold runs (training.cv.fold_groups) as one TorchScript file at `out`; returns its info."""
    import yaml
    from inference.predict import check_ensemble_input, load_run
    nets, folds = [], []
    cfg = None
    for r in runs:
        m, c, epoch = load_run(r, "best", "cpu")
        why = unsupported(c)
        if why:
            raise SystemExit(f"{cv_dir.name}/{group}: {why}: not packed")
        if cfg is None:
            cfg = c
        else:
            check_ensemble_input(cfg, c, r)
        nets.append(m.inference_generator().eval())       # exported to plain PyTorch when model.eq_export
        s = json.loads((r / "summary.json").read_text())
        folds.append({"fold": s.get("fold"), "checkpoint_id": m.checkpoint_id, "run": r.name, "epoch": epoch, "best_metric": s.get("best_metric"),
                      "best_value": s.get("best_value")})
        log(f"  fold {s.get('fold')}: {r.name}, epoch {epoch}")
    n_in = 1 + int(bool(getattr(cfg, "segmentation_mask", False)))
    P = cfg.patch_size
    module = MeanOfFolds(nets).eval()
    for p in module.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        traced = torch.jit.trace(module, torch.rand(2, n_in, P, P, generator=gen), check_trace=False)
        x = torch.rand(check_tiles, n_in, P, P, generator=gen)                  # another batch size than traced
        eager = sum(((net(x * 2 - 1) + 1) / 2).float().clamp(0, 1) for net in nets) / len(nets)
        diff = float((traced(x) - eager).abs().max())
        big = torch.rand(1, n_in, P + 64, P + 64, generator=gen)
        try:
            any_size = bool(torch.allclose(traced(big), module(big), atol=1e-5))
        except RuntimeError:
            any_size = False
    if diff > 1e-5:
        raise SystemExit(f"{cv_dir.name}/{group}: the traced module differs from the folds' models by {diff:.2e}")
    ens = Path(cv_dir) / f"eval_ensemble_{group}"
    from validation.provenance import ensemble_id
    checkpoint_ids = [f["checkpoint_id"] for f in folds]
    signature = ensemble_id([f["fold"] for f in folds], checkpoint_ids)
    info = {
        "format": FORMAT, "created": f"{datetime.now():%Y-%m-%d %H:%M}", "source": str(Path(cv_dir).resolve()),
        "group": group, "arch": cfg.arch, "equivariant": bool(cfg.equivariant), "commit": _commit(),
        "torch": torch.__version__, "organelles": list(cfg.organelles), "input_channels": n_in, "patch_size": P,
        "any_size": any_size, "amp": bool(cfg.amp),
        "tiles": {"eval_stride": cfg.eval_stride or P // 2, "eval_window": cfg.eval_window, "eval_batch": cfg.eval_batch},
        "normalisation": {"norm_lo": cfg.norm_lo, "norm_hi": cfg.norm_hi, "pixel_size_um": cfg.pixel_size_um,
                          "input_background": getattr(cfg, "input_background", None),
                          "flatfield": getattr(cfg, "flatfield", None)},
        "folds": folds, "checkpoint_id": signature,
        "scores": {k: v for k, v in {"network": _scores(ens, signature),
                                     "network_all300": _scores(f"{ens}_all300", signature)}.items() if v},
        "check": {"max_abs_diff": diff, "tiles": check_tiles},
        "config": yaml.safe_dump(cfg.model_dump(), sort_keys=False, allow_unicode=True),
    }
    out = Path(out)
    tmp = out.with_suffix(".tmp")
    torch.jit.save(traced, str(tmp), _extra_files={INFO: json.dumps(info, indent=1, default=str)})
    tmp.replace(out)
    log(f"  wrote {out} ({out.stat().st_size / 1e6:.0f} MB): {len(nets)} folds, traced = folds' models within "
        f"{diff:.1e}, other sizes {'too' if any_size else 'no (tiles of ' + str(P) + ' only)'}")
    return info


def read_info(path):
    """The lmc_ensemble.json of an ensemble file, without loading its network."""
    extra = {INFO: ""}
    torch.jit.load(str(path), map_location="cpu", _extra_files=extra)
    return json.loads(extra[INFO])


class BundleModel:
    """An ensemble file used as the pipeline uses a model (validation.stitching, inference.predict): predict(x01,
    batch) on tiles, device, cfg."""

    def __init__(self, path, device="auto"):
        from training import config as config_mod
        from training.run import pick_device
        self.device = pick_device(device)
        extra = {INFO: ""}
        self.net = torch.jit.load(str(path), map_location=self.device, _extra_files=extra).eval()
        self.info = json.loads(extra[INFO])
        if self.info.get("format") != FORMAT:
            raise SystemExit(f"{path}: not an ensemble file of inference.bundle ({self.info.get('format')})")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.yaml").write_text(self.info["config"])
            self.cfg = config_mod.load(Path(d) / "config.yaml")
        self.amp = bool(self.info.get("amp")) and self.device.type == "cuda"
        self.patch = self.info["patch_size"]

    @torch.no_grad()
    def predict(self, x01, batch=16):
        if not self.info.get("any_size") and tuple(x01.shape[-2:]) != (self.patch, self.patch):
            raise ValueError(f"this ensemble takes tiles of {self.patch} px, not {tuple(x01.shape[-2:])} "
                             "(predict in tiles: eval_whole false)")
        out = []
        for i in range(0, len(x01), batch):
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
                y = self.net(x01[i:i + batch].to(self.device))
            if not y.isfinite().all():
                raise FloatingPointError("nonfinite ensemble prediction")
            out.append(y.float().clamp(0, 1).cpu())
        return torch.cat(out)


def load(path, device="auto"):
    """(model, cfg, info) of an ensemble file."""
    model = BundleModel(path, device)
    return model, model.cfg, model.info


def main(argv=None):
    from training.cv import fold_groups
    parser = argparse.ArgumentParser(description="Pack a CV folder's fold models into one TorchScript file per "
                                                 "group (see the module docstring).")
    parser.add_argument("cv_dir", help="a cross-validation folder (runs/<cv>)")
    parser.add_argument("--archs", nargs="+", default=None, help="only these architectures (default: all)")
    parser.add_argument("--out", default="", help="the file to write (only with one group; default: "
                                                  "<cv_dir>/ensemble_<group>.pt)")
    parser.add_argument("--min-folds", type=int, default=2, help="skip groups with fewer finished folds")
    args = parser.parse_args(argv)
    cv_dir = Path(args.cv_dir)
    groups = {g: r for g, r in fold_groups(cv_dir, args.archs).items() if len(r) >= args.min_folds}
    if not groups:
        raise SystemExit(f"{cv_dir}: no group with {args.min_folds} or more finished folds")
    if args.out and len(groups) > 1:
        raise SystemExit(f"--out names one file, but {cv_dir.name} has {len(groups)} groups: {', '.join(groups)}")
    for group, runs in sorted(groups.items()):
        print(f"{cv_dir.name}/{group}: {len(runs)} folds")
        pack(cv_dir, group, runs, Path(args.out) if args.out else cv_dir / f"ensemble_{group}.pt")


if __name__ == "__main__":
    main()
