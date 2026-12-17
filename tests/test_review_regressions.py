"""Regression cases from the LMC2 experiment and implementation review."""
import json
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
import torch

from tests.test_pairs import make_cfg, quiet


def test_large_hann_reconstructs_corners_and_overlaps():
    from validation.stitching import predict_image
    from tests.test_windows import Constant
    for shape in ((513, 513), (570, 630)):
        result = predict_image(Constant(.7), np.ones(shape, np.float32), 513, 256, batch=2)
        np.testing.assert_allclose(result, .7, atol=1e-6)


def test_whole_prediction_preserves_shape_and_ome_axes(tmp_path):
    from inference.predict import predict_file
    from model import build
    from model.base import Ensemble
    from training.config import Config
    from preprocessing.images import pixel_size_of

    cfg = Config.from_flat(dict(arch="unet", patch_size=32, ngf=4, equivariant=False, eval_whole=True,
                                organelles=["Nucleus", "Mitochondria", "Tubulin", "Actin"]))
    model = Ensemble([build(cfg, torch.device("cpu"), inference_only=True)])
    written = set()
    for i, shape in enumerate(((33, 33), (65, 96), (97, 65))):
        path = tmp_path / f"field.{i}.ome.tiff"
        tifffile.imwrite(path, np.ones(shape, np.uint16), ome=True,
                         metadata={"axes": "YX", "PhysicalSizeX": 65, "PhysicalSizeXUnit": "nm",
                                   "PhysicalSizeY": .12, "PhysicalSizeYUnit": "µm"})
        for output in predict_file(model, cfg, path, tmp_path):
            assert output not in written
            written.add(output)
            with tifffile.TiffFile(output) as image:
                assert image.is_ome and image.series[0].shape == shape
            assert pixel_size_of(output) == pytest.approx(.065)
            assert pixel_size_of(output, "Y") == pytest.approx(.12)
    assert len(written) == 12


def test_catalog_units_match_file_measurements(tmp_path, catalog_db):
    from catalog.db import connect
    from preprocessing.pairs import find_pairs

    cfg = make_cfg(tmp_path, catalog_db)
    con = connect(cfg.db_path)
    with con:
        con.execute("UPDATE file_meta SET phys_x=65,phys_x_unit='nm',phys_z=500,phys_z_unit='nm'")
    con.close()
    pairs = find_pairs(cfg, quiet)
    assert pairs
    for p in pairs:
        assert p.pixel_size == pytest.approx(.065) and p.z_step == pytest.approx(.5)


def test_store_repairs_missing_and_replaced_targets(tmp_path, catalog_db, monkeypatch):
    from preprocessing import build_store, pairs, patches
    from preprocessing.store import TARGET_CHANNELS, TileStore, fov_name
    from tests.test_store import lmc1_cfg

    path = tmp_path / "store"
    cfg = lmc1_cfg(tmp_path, catalog_db)
    all_pairs = pairs.find_pairs(cfg, quiet)
    field = next(p for p in all_pairs if p.organelle == "Mitochondria")
    same = [p for p in all_pairs if fov_name(p) == fov_name(field)]
    original = [p for p in same if p.organelle == "Nucleus"]
    monkeypatch.setattr(pairs, "find_pairs", lambda *_: original)
    assert build_store.build(cfg, path, workers=0, log=quiet) == 1
    updated = [replace(p, target_id="new-focus", target=field.target) if p.organelle == "Nucleus" else p for p in same]
    monkeypatch.setattr(pairs, "find_pairs", lambda *_: updated)
    samples = pairs.group_samples(updated, cfg.organelles)
    with closing(TileStore(path)) as store:
        assert not patches.in_store(samples, store)
    assert build_store.build(cfg, path, workers=0, log=quiet) == 1
    assert build_store.build(cfg, path, workers=0, log=quiet) == 0
    with closing(TileStore(path)) as store:
        fid = store.fov_ids()[fov_name(field)]
        meta = store.meta(fid)
        assert len(patches.in_store(samples, store)) == len(samples)
        assert meta.channels[TARGET_CHANNELS["Nucleus"]].file == "new-focus"
        assert meta.expected[TARGET_CHANNELS["Mitochondria"]] == field.target_id
        raw = store.read(fid, [TARGET_CHANNELS["Nucleus"]], 0, 0, meta.height, meta.width)[0]
        np.testing.assert_array_equal(raw, tifffile.imread(field.target))


def test_saved_manifest_replays_images_in_order_after_catalog_growth(tmp_path, catalog_db, monkeypatch):
    from preprocessing import split
    cfg = make_cfg(tmp_path, catalog_db, val_studies=[2])
    train, val, test, report = split.load_splits(cfg, quiet)
    cfg.split_file = str(tmp_path / "split.json")
    (tmp_path / "split.json").write_text(json.dumps(report))
    split.write_manifest(tmp_path / "split_images.json", cfg, report,
                         {"train": train, "val": val, "test": test}, split.Manifest())
    ps = split.find_pairs(cfg, quiet)
    extra = replace(ps[0], input_id="new-field", set_no=99999)
    monkeypatch.setattr(split, "find_pairs", lambda *_: [extra, *reversed(ps)])
    assert split.load_splits(cfg, quiet)[:3] == (train, val, test)
    monkeypatch.setattr(split, "find_pairs", lambda *_: [p for p in ps if p.input_id != val[0].input_id])
    with pytest.raises(SystemExit, match="cannot restore val image"):
        split.load_splits(cfg, quiet)


def test_missing_copy_is_retryable(tmp_path, monkeypatch):
    from scraping.pipeline import steps
    calls = []
    monkeypatch.setattr(steps.rows, "mark_failed", lambda *_: calls.append("retry"))
    monkeypatch.setattr(steps.rows, "mark_done", lambda *_: calls.append("done"))
    job = SimpleNamespace(keeps=lambda _: False, upload=True, location=lambda _: "remote")
    steps.finish(None, job, {"file_id": 1}, tmp_path / "missing")
    assert calls == ["retry"]
    steps.finish(None, job, {"file_id": 1}, tmp_path / "missing", on_remote=True)
    assert calls == ["retry", "done"]


def test_perfect_psnr_json_and_mixed_batch():
    from validation import metrics
    from validation.evaluate import score
    from validation.provenance import json_metrics
    image = torch.ones(2, 1, 16, 16)
    mask = torch.ones(2, 1, dtype=torch.bool)
    macro, per = score(image, image, mask, ["Nucleus"])
    assert macro["psnr"] == float("inf") and per["Nucleus"]["psnr_perfect"] == 2
    assert json.loads(json.dumps(json_metrics(per), allow_nan=False))["Nucleus"]["psnr"] is None
    mixed = metrics.summarize([{"psnr": 12.0}, {"psnr": float("inf")}])
    assert mixed["psnr"] == 12 and mixed["psnr_perfect"] == 1


def test_noise2void_accepts_variance_batches():
    from model.denoise import fit_n2v
    batch = {"y": torch.ones(2, 1, 2, 33, 33), "mask": torch.tensor([[True, False], [True, True]]),
             "variance": torch.zeros(2, 1, 2, 33, 33)}
    assert not fit_n2v([batch], 2, 1, torch.device("cpu"), quiet, fraction=.1).training


def test_ensemble_uses_each_fold_once_and_discards_old_scores(tmp_path):
    from inference.bundle import _scores
    from training.cv import fold_groups
    from validation.provenance import ensemble_id

    for name, fold in [("unet_a_fold0_01", 0), ("unet_a_fold0_02", 0), ("unet_a_fold1_01", 1)]:
        run = tmp_path / name
        run.mkdir()
        (run / "summary.json").write_text(json.dumps({"fold": fold, "arch": "unet"}))
    assert [r.name for r in fold_groups(tmp_path)["unet"]] == ["unet_a_fold0_02", "unet_a_fold1_01"]
    before = ensemble_id([0, 1], ["a", "b"])
    after = ensemble_id([0, 1, 2], ["a", "b", "c"])
    (tmp_path / "metrics.json").write_text(json.dumps({"checkpoint_id": before}))
    assert _scores(tmp_path, before) and _scores(tmp_path, after) is None


def test_recovery_cannot_claim_an_active_hpo_study(tmp_path):
    from training.hpo import worker_lease
    with worker_lease(tmp_path, recover=False), worker_lease(tmp_path, recover=False):
        with pytest.raises(SystemExit, match="active"):
            with worker_lease(tmp_path, recover=True):
                pytest.fail("recovery entered an active study")
    with worker_lease(tmp_path, recover=True):
        with pytest.raises(SystemExit, match="active"):
            with worker_lease(tmp_path, recover=False):
                pytest.fail("another worker joined mid-recovery")


def test_run_prediction_does_not_initialize_lpips(tmp_path, monkeypatch):
    from inference.predict import load_run
    from model import build, perceptual
    from tests.test_vqgan import tiny_cfg
    from training.config import save
    cfg = tiny_cfg(vq_lpips=1)
    monkeypatch.setattr(perceptual, "PerceptualLoss", lambda *_: pytest.fail("initialized training-only LPIPS"))
    generator = build(cfg, torch.device("cpu"), inference_only=True).G
    save(cfg, tmp_path / "config.yaml")
    (tmp_path / "checkpoints").mkdir()
    torch.save({"G": generator.state_dict(), "epoch": 7}, tmp_path / "checkpoints" / "best.pt")
    model, _, epoch = load_run(tmp_path, device="cpu")
    assert epoch == 7 and not hasattr(model, "D")
    assert model.predict(torch.rand(1, 1, cfg.patch_size, cfg.patch_size)).shape[1] == len(cfg.organelles)


def test_eda_retry_and_foreground_settings(tmp_path):
    import pandas as pd
    from eda.collect import apply_cache, fg_settings, read_cache
    from training.config import Config
    cfg = Config.from_flat({})
    settings = fg_settings(cfg, .1)
    path = tmp_path / "measurements.jsonl"
    records = [{"key": "sample", "error": "old failure"},
               {"key": "sample", "fg_settings": settings, "fg": {"tiles_kept": 7}}]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    cache = read_cache(path)
    df = pd.DataFrame([{"key": "sample", "training_target": True, "pixel_size": .1, "fluor": "GFP", "stats_source": "catalog"}])
    apply_cache(df, cache, cfg)
    assert df.at[0, "read_error"] is None and df.at[0, "tiles_kept"] == 7
    apply_cache(df, cache, cfg.replace(fg_thresh=cfg.fg_thresh + .01))
    assert df.at[0, "tiles_kept"] is None
