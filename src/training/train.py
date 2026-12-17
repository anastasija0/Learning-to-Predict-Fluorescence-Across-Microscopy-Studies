"""Train pix2pix or a U-Net on Light My Cells pairs, validate during training, and evaluate whole images at the end.

    python -m training.train --config configs/pix2pix_baseline/nucleus.yaml              # new run (pix2pix)
    python -m training.train --config configs/pix2pix_baseline/nucleus.yaml --arch unet  # the U-Net alone
    python -m training.train --config ... --split-folds 5 --split-fold 2                 # one fold of a 5-fold CV
                                                                          # (all folds: python -m training.cv)
    python -m training.train --config configs/pix2pix_baseline --organelle Tubulin       # the same, by folder
    python -m training.train --config configs/pix2pix_baseline/nucleus.yaml --epochs 5   # flags override
    python -m training.train --resume runs/<run>                          # continue (e.g. after the pod stopped)
    python -m training.train --eval-only runs/<run> [--checkpoint latest] # evaluate a trained model again
    python -m training.train --config ... --boost-prev runs/<stage 1 run>  # a boosting stage on top of a run
                                                                          # (the whole chain: training.cv)
    python -m training.train --config ... --no-eval                       # train only (training.hpo's trials)

Everything a run produces is in runs/<arch>_<run_name>_<dataset>[_fold<k>]_<timestamp>/:
    config.yaml            all settings (resume and eval-only read it back)
    run_info.json          git commit, torch version, GPU, start time
    split.json             the split: groups, strata, shares, and which studies are train / val / test
    split_images.json      every input image of train / val / test with its targets, which were scored, and what
                           was left out and why
    log.txt                everything printed
    metrics.csv            one row per epoch: losses, learning rate, validation metrics
    curves.png             losses and validation metrics over the epochs
    samples/epoch_XXX.png  input | prediction | target for a few fixed validation patches
    checkpoints/latest.pt  everything needed to resume (networks, optimisers, schedules, early stopping)
    checkpoints/best.pt    generator with the best validation <best_metric> (of the patches, or of the whole
                           images of val_whole, scored as the organisers score)
    summary.json           best epoch and score, epochs trained, whether early stopping stopped it
    eval_best/             whole-image evaluation on the test set (the validation set if there is none):
                           metrics.json (overall, per group, and the input-as-prediction baseline),
                           per_image.csv, predictions/*.tif, panels/*.png
    eval_best_val/         with split_folds: also the whole images of the validation fold (the CV estimate)
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, WeightedRandomSampler

import model as model_mod
from model import denoise as denoise_mod
from model.base import load_module
from model.boost import stage_of
from preprocessing import metadata as metadata_mod
from preprocessing import tiles
from preprocessing.augment import Augment
from preprocessing.dataset import balance_weights, mix_report, organelles_of, val_patches
from preprocessing.triplets import MODALITIES, make_dataset, net_pixel_size, val_stacks
from preprocessing.pairs import select_z, spread_subset
from preprocessing.split import Manifest, choose_dataset, load_splits, write_manifest
from training import config as config_mod
from training.early_stop import EarlyStopping
from training.run import (Log, append_csv, csv_fields, make_run_dir, pick_device, plot_curves, run_info,
                          save_atomic, seed_all)
from validation import metrics
from validation.evaluate import VAL_METRICS, WHOLE_METRICS, evaluate, score, validate, validate_whole, whole_val_set
from validation import refocus_diag, windows
from validation.figures import save_samples

LOG_EVERY = 50                                            # iterations between progress lines


def make_loader(ds, train_pairs, cfg, generator, log=None):
    """The training DataLoader of data_backend tiff: the input slices drawn uniformly, or by balance_weights
    (training.study_balance over balance_by, organelle_balance, rule weights)."""
    n = cfg.samples_per_epoch or len(train_pairs)
    if cfg.study_balance == "none" and cfg.organelle_balance == "none" and all(p.weight == 1.0 for p in train_pairs):
        sampler = RandomSampler(ds, replacement=n > len(ds), num_samples=n, generator=generator)
    else:
        weights = balance_weights(train_pairs, cfg.balance_by, cfg.study_balance, cfg.organelles,
                                  cfg.organelle_balance)
        if log:
            log(mix_report(weights, [p.study for p in train_pairs],
                           [organelles_of(p, cfg.organelles) for p in train_pairs], cfg.organelles))
        sampler = WeightedRandomSampler(weights, n, replacement=True, generator=generator)
    if log:
        log(f"augmentation: flips/rotations {'on' if cfg.augment else 'off'}, {Augment.of(cfg).describe()}"
            + (f"; transfer-function swap within the batch, λ ~ U(0, {cfg.aug_otf:g}) on a share {cfg.aug_p:g}"
               if cfg.aug_otf and cfg.augment else ""))
    return DataLoader(ds, batch_size=cfg.batch_images, sampler=sampler, num_workers=cfg.num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=True,
                      generator=generator)


def denoiser_batches(train_pairs, index, cfg):
    """A training loader of other draws than the run's (a sampler epoch / seed far from its own): the targets
    preprocessing.target_denoise n2v is trained on."""
    if cfg.data_backend == "lmdb":
        from preprocessing import patches
        return patches.make_loader(train_pairs, index, cfg, start=10_000, log=lambda *a, **k: None)
    g = torch.Generator().manual_seed(cfg.seed + 10_000)
    return make_loader(make_dataset(train_pairs, index, cfg), train_pairs, cfg, g)


def better(value, best, metric):
    if best is None:
        return True
    return value > best if metrics.HIGHER_IS_BETTER[metric] else value < best


def train(cfg, run_dir, log, device, resume):
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    (run_dir / "samples").mkdir(exist_ok=True)

    if 0 < cfg.samples_per_epoch < cfg.batch_images:
        raise SystemExit(f"samples_per_epoch={cfg.samples_per_epoch} is smaller than batch_images={cfg.batch_images}")
    manifest = Manifest()
    train_pairs, val_all, test_all, report = load_splits(cfg, log, manifest, exact_manifest=resume)
    if not resume or not (run_dir / "split.json").exists():
        (run_dir / "split.json").write_text(json.dumps(report, indent=1))

    # tile index first: it reads every training target once (in worker processes), then caches the result
    index = tiles.build_tile_index(train_pairs, cfg, log)
    before = train_pairs
    train_pairs = tiles.keep_with_tiles(train_pairs, index, cfg, log)
    manifest.step("train", before, train_pairs, "no foreground tile (or unreadable)")
    if cfg.data_backend == "lmdb":
        from preprocessing import patches
        effective = []
        loader_cfg = cfg.replace(meta_features=[]) if cfg.meta_features and not cfg.meta_encoder else cfg
        loader = patches.make_loader(train_pairs, index, loader_cfg, log=log, effective=effective)
        manifest.step("train", train_pairs, effective, "missing, stale or undersized LMDB channel")
        train_pairs = effective
    if resume and (run_dir / "split_images.json").exists():
        if [s.pairs for s in train_pairs] != [s.pairs for s in before]:
            raise SystemExit("training coverage changed since the saved manifest: repair the store and retry")
    else:
        write_manifest(run_dir / "split_images.json", cfg, report, {"train": train_pairs, "val": val_all, "test": test_all},
                       manifest)
    if len(train_pairs) < cfg.batch_images:
        raise SystemExit(f"only {len(train_pairs)} usable training pairs")
    if cfg.meta_features and not (resume and cfg.meta_encoder):   # the encoding of the metadata: from this
        cfg.meta_encoder = metadata_mod.encoder_for_run(cfg, train_pairs, log).to_dict()   # run's training set
        if cfg.data_backend == "lmdb":
            loader.dataset.index.meta = metadata_mod.encoder_of(cfg).encode_items(train_pairs)
    val_sel = spread_subset(select_z(val_all, cfg.z_mode), cfg.val_pairs, cfg.seed)
    VX, VY, VM, vkeys = val_patches(val_sel, cfg, log)
    base, base_per = score(VX[:, :1].expand(-1, len(cfg.organelles), -1, -1), VY, VM, cfg.organelles)
    log(f"validation: {len(VX)} patches from {len(val_sel)} images | input-as-prediction baseline: "
        + "  ".join(f"{m} {base[m]:.4f}" for m in VAL_METRICS))
    if len(cfg.organelles) > 1:
        log("  validation patches per organelle: " + ", ".join(f"{o} {int(VM[:, j].sum())}"
                                                             for j, o in enumerate(cfg.organelles)))
    show = np.linspace(0, len(VX) - 1, min(cfg.n_samples, len(VX))).round().astype(int)

    model = model_mod.build(cfg, device, log)
    VMETA = None                                          # the validation patches' metadata (model.meta_features)
    if model.meta is not None:
        by_key = {s.key: s for s in val_sel}
        VMETA = torch.from_numpy(model.meta.encode_items([by_key[k.split("#")[0]] for k in vkeys]))
    refocus, pretrain = cfg.refocus_enabled, cfg.stage == "pretrain_refocus"
    VW = whole_val_set(val_all, cfg, log) if cfg.val_whole and not pretrain else None
    whole_keys = [f"val_whole_{m}" for m in (*WHOLE_METRICS, "ssim_pcc")] if VW else []
    terms = [f"rec_{t}" for t in model.rec.weights] if len(model.rec.weights) > 1 else []   # each loss term
    terms += ["seg_bce", "seg_dice"] if getattr(cfg, "seg_head", False) else []
    terms += list(getattr(model, "csv_extra", []))       # the model's own losses (VQGAN)
    fields = csv_fields(cfg.organelles, ["val_ssim_pcc", *whole_keys, *terms])
    VS = VMOD = VPIX = None
    if refocus:                                           # diagnostics on a few validation stacks
        VS = val_stacks(val_all, cfg, log)
        fields = fields[:-2] + refocus_diag.fields(model) + fields[-2:]
        by_key = {s.key: s for s in val_sel}              # patch keys: <sample key>#<crop>
        VPIX = torch.tensor([net_pixel_size(by_key[k.split("#")[0]], cfg) for k in vkeys])
        if cfg.refocus_modality_film:
            VMOD = torch.tensor([MODALITIES.index(by_key[k.split("#")[0]].modality) for k in vkeys])
    n_g = sum(p.numel() for p in model.G.parameters()) / 1e6
    log(f"model: {cfg.arch}: {model.generator_text()} ({n_g:.1f}M params) with {model.n_out} output channel"
        f"{'s' if model.n_out > 1 else ''} ({', '.join(cfg.organelles)}), {model.describe()} "
        f"{model_mod.loss_text(cfg)}, device {device}, amp {model.amp}")
    # the validation metric that picks best.pt, steps a plateau schedule and stops early: the refocused bright
    # field's L1 in pretrain_refocus (no fluorescence yet), else best_metric (of the whole images with val_whole)
    metric, key = (("mae", "val_refocus_l1") if pretrain else
                   (cfg.best_metric, f"val_{'whole_' if VW else ''}{cfg.best_metric}"))
    stopper = EarlyStopping(cfg, higher=model.metric_higher())
    log(f"optimiser {cfg.optimizer} lr {cfg.lr:g} (beta1 {cfg.beta1:g}), lr policy {cfg.lr_policy}, "
        f"early stopping {stopper.describe()}")

    start, best, best_epoch = 0, None, None
    if resume and (ckpt_dir / "latest.pt").exists():
        state = torch.load(ckpt_dir / "latest.pt", map_location=device, weights_only=False)
        check_resume_settings(cfg, state.get("config", {}))
        model.load_state_dict(state["model"])
        start, best, best_epoch = state["epoch"], state["best"], state.get("best_epoch")
        stopper.load_state_dict(state.get("early_stop"))
        log(f"resumed from epoch {start} (best {key} {best})")
    elif cfg.init_from:                                   # e.g. a pretrain_refocus run: its generator
        src = Path(cfg.init_from) if Path(cfg.init_from).exists() else cfg.resolve(cfg.init_from)
        src = src / "checkpoints" / "latest.pt" if src.is_dir() else src
        if not src.is_file():
            raise SystemExit(f"init_from {cfg.init_from}: no run folder with checkpoints/latest.pt, nor a .pt file")
        state = torch.load(src, map_location=device, weights_only=False)
        load_module(model.G, state["model"]["G"] if "model" in state else state["G"])
        log(f"generator initialised from {src} (epoch {state.get('epoch')})")

    # Keep the old config intact until the restored model and optimizer have both loaded successfully.
    from training.cv import temp_path
    config_path = run_dir / "config.yaml"
    tmp = temp_path(config_path)
    config_mod.save(cfg, tmp)
    tmp.replace(config_path)

    if cfg.boost_prev and not start and not cfg.init_from:
        if VW:
            baseline, _ = validate_whole(model, VW, cfg)
        else:
            baseline, _, _ = validate(model, VX, VY, VM, cfg, modality=VMOD, pixel_size=VPIX, meta=VMETA)
        best, best_epoch = baseline[metric], 0
        save_atomic({"G": model.G.state_dict(), "epoch": 0, key[4:]: best, "arch": cfg.arch,
                     "config": cfg.flat()}, ckpt_dir / "best.pt")
        log(f"boosting: frozen previous stage scored {key} {best:.4f} at epoch 0")

    total = cfg.epochs + cfg.epochs_decay
    if stopper.stopped:
        log(f"stopped early at epoch {stopper.stopped}; nothing to train")
        total = start
    elif start >= total:
        log(f"already trained for {start} epochs (epochs + epochs_decay = {total}); nothing to train")
    else:
        if cfg.data_backend == "lmdb":                  # the tiled store: preprocessing/patches.py
            loader.sampler.set_epoch(start)
        else:
            g = torch.Generator().manual_seed(cfg.seed + start)
            loader = make_loader(make_dataset(train_pairs, index, cfg), train_pairs, cfg, g, log)
        if len(loader) == 0:
            raise SystemExit("no complete training batch")
        log(f"training epochs {start + 1}..{total}: {len(loader)} iterations of "
            f"{cfg.batch_images * cfg.patches_per_image} patches per epoch")
        if cfg.aug_fourier and cfg.augment:
            log(f"augmentation: Fourier amplitude mixing within the batch, weight ~ U(0, {cfg.aug_fourier:g}) with "
                f"probability {cfg.aug_p:g}, frequencies |f| <= {cfg.aug_fourier_beta:g} cycles/px")
        if cfg.target_denoise:                            # trained (n2v) on draws of their own, so that the
            model.target_denoiser = denoise_mod.build(    # training's patches are those of a run without it
                cfg, run_dir, lambda: denoiser_batches(train_pairs, index, cfg), device, log)

    updates = 0

    def count_update(optimizer, args, kwargs):
        nonlocal updates
        updates += 1

    handle = model.opt_G.register_step_post_hook(count_update)
    for epoch in range(start, total):
        before_updates = updates
        # Recreate every stochastic stream at the epoch boundary, including TIFF worker crop seeds.
        seed_all(cfg.seed + epoch)
        loader.generator.manual_seed(cfg.seed + epoch)
        t0 = time.time()
        sums, n, per = {}, 0, None
        for it, batch in enumerate(loader, 1):
            losses = model.train_batch(batch)
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
            if it % LOG_EVERY == 0:
                log(f"  epoch {epoch + 1} it {it}/{len(loader)}  "
                    + "  ".join(f"{k} {v / n:.4f}" for k, v in sums.items()) + f"  {time.time() - t0:.0f}s")
        if updates == before_updates:
            raise RuntimeError("training epoch completed without a generator optimizer step")
        row = {"epoch": epoch + 1, "lr": model.lr, **{k: v / n for k, v in sums.items()}}

        last, stop, val_metric = epoch + 1 == total, False, None
        if (epoch + 1) % cfg.val_every == 0 or last:
            if not pretrain:                              # pretrain_refocus: no fluorescence to validate
                val, per, P = validate(model, VX, VY, VM, cfg, modality=VMOD, pixel_size=VPIX, meta=VMETA)
                row.update({f"val_{m}": val[m] for m in (*VAL_METRICS, "ssim_pcc")})
                if len(cfg.organelles) > 1:
                    row.update({f"val_{m}_{o.lower()}": v[m] for o, v in per.items() for m in VAL_METRICS})
                save_samples(run_dir / "samples" / f"epoch_{epoch + 1:03d}.png", VX[show, 0].numpy(),
                             P[show].numpy(), VY[show].numpy(),
                             f"epoch {epoch + 1}  val SSIM {val['ssim']:.3f}  PCC {val['pcc']:.3f}",
                             VM[show].numpy(), cfg.organelles)
                if VW:                                    # whole images, official metrics: what picks best.pt
                    whole, whole_per = validate_whole(model, VW, cfg)
                    row.update({f"val_whole_{m}": whole[m] for m in (*WHOLE_METRICS, "ssim_pcc")})
                    if len(cfg.organelles) > 1:
                        log("  whole images: " + " | ".join(f"{o}: ssim {v['ssim']:.3f} pcc {v['pcc']:.3f}"
                                                            for o, v in whole_per.items()))
            if VS is not None:
                row.update(refocus_diag.diagnose(model, VS, cfg, run_dir / "refocus", epoch + 1, log))
            value = row.get(key)
            if value is not None and value == value:
                if better(value, best, metric):
                    best, best_epoch = value, epoch + 1
                    row["best"] = "*"
                    save_atomic({"G": model.G.state_dict(), "epoch": epoch + 1, key[4:]: best, "arch": cfg.arch,
                                 "config": cfg.flat()}, ckpt_dir / "best.pt")
                stop, val_metric = stopper.step(epoch + 1, value), value
        model.end_epoch(val_metric)                       # lr schedules (plateau: on the validation metric)
        row["sec"] = round(time.time() - t0, 1)

        save_atomic({"model": model.state_dict(), "epoch": epoch + 1, "best": best, "best_epoch": best_epoch,
                     "early_stop": stopper.state_dict(), "arch": cfg.arch, "config": cfg.flat()},
                    ckpt_dir / "latest.pt")
        if cfg.keep_every and (epoch + 1) % cfg.keep_every == 0:
            save_atomic({"G": model.G.state_dict(), "epoch": epoch + 1, "config": cfg.flat()},
                        ckpt_dir / f"G_epoch_{epoch + 1:03d}.pt")
        append_csv(run_dir / "metrics.csv", row, fields)
        plot_curves(run_dir / "metrics.csv", run_dir / "curves.png")
        log(f"epoch {epoch + 1}/{total}  " + "  ".join(
            f"{k} {v:.4g}" for k, v in row.items()
            if k not in ("epoch", "best") and (k in whole_keys or k == "val_ssim_pcc"
                                               or not (k.startswith("val_") and k.count("_") > 1)))  # organelles: below
            + (" (best)" if "best" in row else ""))
        if len(cfg.organelles) > 1 and per:
            log("  " + " | ".join(f"{o}: ssim {v['ssim']:.3f} pcc {v['pcc']:.3f}" for o, v in per.items()))
        if stop:
            log(f"early stopping at epoch {epoch + 1}: no improvement of the "
                f"{'smoothed ' if cfg.early_stop_smooth else ''}{key} since epoch "
                f"{stopper.best_epoch} (patience {cfg.early_stop_patience}); best.pt is epoch {best_epoch}")
            break

    epochs_run = epoch + 1 if total > start else start
    handle.remove()
    summary = {"arch": cfg.arch, "stage": cfg.stage if refocus else None, "organelles": cfg.organelles,
               "folds": cfg.split_folds, "selected_on": "whole images" if VW else "patches",
               "fold": cfg.split_fold if cfg.split_folds else None, "best_metric": key[4:],
               "best_value": best, "best_epoch": best_epoch, "epochs_run": epochs_run, "epochs_planned":
               cfg.epochs + cfg.epochs_decay, "stopped_early": bool(stopper.stopped),
               "early_stop_best_epoch": stopper.best_epoch if stopper.enabled else None,
               "boost_stage": stage_of(cfg), "boost_prev": cfg.boost_prev or None,
               "meta_features": list(cfg.meta_features)}
    from validation.provenance import json_metrics
    (run_dir / "summary.json").write_text(json.dumps(json_metrics(summary), indent=1, allow_nan=False))
    return model, val_all, test_all


def final_set(val_all, test_all):
    """The pairs the final evaluation scores: the test set, or the validation set when there is none."""
    return (test_all, "test") if test_all else (val_all, "val")


def read_checkpoint(run_dir, which, device="cpu"):
    from validation.provenance import checkpoint_path, file_digest
    with checkpoint_path(run_dir, which).open("rb") as checkpoint:
        ident = file_digest(checkpoint)
        checkpoint.seek(0)
        state = torch.load(checkpoint, map_location=device, weights_only=False)
    return state, ident


def load_generator(model, run_dir, which, device, loaded=None):
    state, model.checkpoint_id = loaded or read_checkpoint(run_dir, which, device)
    check_model_settings(model.cfg, state.get("config", {}))
    load_module(model.G, state["model"]["G"] if "model" in state else state["G"])
    return state.get("epoch")


def check_model_settings(cfg, saved):
    sections = {"model", "boost", "vq", "refocus"}
    keys = {k for k, (section, _) in config_mod.FLAT.items() if section in sections}
    keys.update(("organelles", "patch_size", "segmentation_mask", "stage", "dataset"))
    keys.difference_update(("boost_prev", "boost_stages", "eq_export"))
    changed = sorted(k for k in keys & saved.keys() if saved[k] != getattr(cfg, k))
    if changed:
        raise SystemExit("checkpoint settings can't change: " + ", ".join(changed))


def check_resume_settings(cfg, saved):
    check_model_settings(cfg, saved)
    keys = {"best_metric", "val_whole", "optimizer", "split_fold", "split_folds", "norm_lo", "norm_hi",
            "norm_from_catalog", "rules", "families", "pixel_size_um", "input_background", "input_background_grid",
            "input_background_degree", "flatfield", "mask_radius"}
    changed = sorted(k for k in keys & saved.keys() if getattr(cfg, k) != saved[k])
    if changed:
        raise SystemExit("resume settings differ from the saved experiment: " + ", ".join(changed))


def checkpoint_config(base, state):
    # The run folder supplies paths on this machine. The selected checkpoint defines its model and preprocessing.
    saved = state.get("config", {})
    settings = {k: v for k, v in saved.items() if k in config_mod.FLAT and
                config_mod.FLAT[k][0] in {"model", "preprocessing", "refocus", "vq", "boost", "evaluation"}
                and k not in {"boost_prev", "cache_dir", "flatfield_path", "variance_cache"}}
    settings.update({k: saved[k] for k in ("organelles", "dataset", "stage") if k in saved})
    return base.replace(**settings)


def main():
    parser = config_mod.build_parser("Train pix2pix on Light My Cells (see the module docstring).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", metavar="RUN_DIR", help="continue this run from checkpoints/latest.pt")
    mode.add_argument("--eval-only", metavar="RUN_DIR", help="only evaluate this run's model on whole images")
    parser.add_argument("--checkpoint", default="best", help="with --eval-only: best | latest | path to a .pt")
    parser.add_argument("--validation-only", action="store_true", help="score the validation fold only")
    parser.add_argument("--no-eval", action="store_true", help="train only, no final evaluation of whole images "
                                                               "(training.hpo's trials: they are scored on validation)")
    args = parser.parse_args()

    existing = args.resume or args.eval_only
    base = None
    if existing:
        run_dir = Path(existing).resolve()
        if not (run_dir / "config.yaml").exists():
            raise SystemExit(f"{run_dir} has no config.yaml: not a run folder")
        base = config_mod.load(run_dir / "config.yaml")
        if args.dataset and base.dataset and config_mod.dataset_name(args.dataset) != base.dataset:
            raise SystemExit(f"{run_dir.name} is on {base.dataset}: --dataset can't change for --resume / --eval-only")
        if args.eval_only:
            loaded = read_checkpoint(run_dir, args.checkpoint)
            base = checkpoint_config(base, loaded[0])
        cfg = config_mod.from_args(args, base=base)
        if args.resume:
            # Reject semantic changes before split or run files can be rewritten.
            check_resume_settings(cfg, base.flat())
            if not (run_dir / "checkpoints" / "latest.pt").is_file():
                raise SystemExit(f"{run_dir}: resume requires checkpoints/latest.pt")
        else:
            check_model_settings(cfg, loaded[0].get("config", {}))
        cfg.split_file = str(run_dir / "split.json")      # the same split, even if more data arrived since
        choose_dataset(cfg)                               # runs from before the choice, on the catalog: asked
    else:
        cfg = config_mod.from_args(args)
        choose_dataset(cfg)                               # before the run folder exists: an error leaves nothing
        run_dir = make_run_dir(cfg)

    log = Log(run_dir / "log.txt")
    device = pick_device(cfg.device)
    seed_all(cfg.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    if not args.eval_only:
        if not args.resume:
            config_mod.save(cfg, run_dir / "config.yaml")
        info_path = run_dir / "run_info.json"
        infos = json.loads(info_path.read_text()) if info_path.exists() else []
        info_path.write_text(json.dumps(infos + [run_info(device)], indent=1))
    log(f"{'resuming' if args.resume else 'eval-only' if args.eval_only else 'new run'}: {run_dir}")

    if args.eval_only:
        _, val_all, test_all, _ = load_splits(cfg, log, required=("val",) if args.validation_only else ("final",),
                                               exact_manifest=True)
        model = model_mod.build(cfg, device, inference_only=True)
        epoch = load_generator(model, run_dir, args.checkpoint, device, loaded)
        name = Path(args.checkpoint).stem if args.checkpoint not in ("best", "latest") else args.checkpoint
        if windows.describe(cfg.eval_window) != windows.describe(base.eval_window):   # its own folder per window
            name += "_" + re.sub(r"[^A-Za-z0-9.=]+", "_", windows.describe(cfg.eval_window)).strip("_")
        if cfg.eval_whole and not base.eval_whole:                                     # and for whole images
            name += "_whole"
        if cfg.seg_gate != base.seg_gate:                 # model.seg_head: predictions gated by mask^seg_gate
            name += f"_gate{cfg.seg_gate:g}"
        from validation.provenance import digest
        base_settings = base.flat()                       # any other changed setting: a digest of them
        changed = {k: v for k, v in cfg.flat().items()
                   if v != base_settings.get(k) and k not in ("split_file", "seg_gate")}
        if changed:
            name += "_" + digest(changed)[:12]
        if args.validation_only:
            name += "_val"
        cohort = (val_all, "val") if args.validation_only else final_set(val_all, test_all)
        evaluate(model, *cohort, cfg, run_dir / f"eval_{name}", log, f"{name} (epoch {epoch})")
        return

    if cfg.boost_stages > 1 and not cfg.boost_prev:
        log(f"boost.stages {cfg.boost_stages}: this is stage 1; training.cv trains the chain (--folds 0 for one "
            "split), or train each next stage with --boost-prev <this run> --run-name <name>_boost<k>")
    model, val_all, test_all = train(cfg, run_dir, log, device, resume=bool(args.resume))
    if args.no_eval:
        log("--no-eval: no final evaluation")
        log("done")
        return
    if cfg.stage == "pretrain_refocus":
        log("pretrain_refocus: no fluorescence decoder trained, no evaluation (train joint with --init-from "
            f"{run_dir})")
        log("done")
        return
    which = "best" if (run_dir / "checkpoints" / "best.pt").exists() else "latest"
    epoch = load_generator(model, run_dir, which, device)
    if not args.validation_only:
        evaluate(model, *final_set(val_all, test_all), cfg, run_dir / f"eval_{which}", log, f"{which} (epoch {epoch})")
    if args.validation_only or (cfg.split_folds and test_all):                      # the fold's own estimate: its validation images, whole
        evaluate(model, val_all, "val", cfg, run_dir / f"eval_{which}_val", log, f"{which} (epoch {epoch})")
    log("done")


if __name__ == "__main__":
    main()
