"""Cross-stage regressions for checkpoint identity, cohort selection and image provenance."""
import csv
import json
import shutil
import sys

import numpy as np
import pytest
import tifffile
import torch
import yaml

from preprocessing.pairs import Pair, Sample
from tests.test_pairs import quiet
from training.config import Config


def test_standalone_input_rules_match_validation(tmp_path):
    from inference.predict import predict_array, predict_file
    from preprocessing.images import load_input
    from validation.evaluate import predict_sample

    class Identity:
        device = torch.device("cpu")

        def predict(self, x, batch):
            return x[:, :1]

    raw = np.arange(1024, dtype=np.uint16).reshape(32, 32)
    path = tmp_path / "image_7_Phase_z0.ome.tiff"
    tifffile.imwrite(path, raw, ome=True, metadata={"axes": "YX"})
    pair = Pair(1, 7, "PC", 0, str(path), str(path), organelle="Nucleus", overrides=(("norm_hi", 60.),))
    cfg = Config().replace(organelles=["Nucleus"], patch_size=32, train_tile=32, eval_stride=16,
                           equivariant=False, rules=[{"match": {"modality": "^PC$"}, "norm_hi": 60.}])
    s = Sample((pair,))
    expected = predict_sample(Identity(), s, load_input(s, cfg), cfg)[0]
    written, = predict_file(Identity(), cfg, path, tmp_path)
    np.testing.assert_array_equal(tifffile.imread(written), expected)
    np.testing.assert_array_equal(predict_array(Identity(), cfg, raw, modality="PC")["Nucleus"], expected)
    with pytest.raises(ValueError, match="modality"):
        predict_array(Identity(), cfg, raw)
    sql_rule = cfg.replace(rules=[{"where": """modality = "PC" AND z = '0'""", "norm_hi": 60.}])
    output, = predict_file(Identity(), sql_rule, path, tmp_path)
    np.testing.assert_array_equal(tifffile.imread(output), expected)
    target_rule = cfg.replace(rules=[{"where": '"target_z" = 4', "norm_hi": 81}])
    with pytest.raises(ValueError, match="target_z"):
        predict_file(Identity(), target_rule, path, tmp_path)


def test_empty_evaluation_preserves_previous_results(tmp_path):
    from validation.evaluate import evaluate

    cfg = Config().replace(organelles=["Nucleus"], patch_size=32, train_tile=32, equivariant=False)
    bad = str(tmp_path / "unreadable.tiff")
    samples = [Sample((Pair(1, 7, "BF", 0, bad, bad, organelle="Nucleus"),))]
    old = tmp_path / "eval" / "metrics.json"
    old.parent.mkdir()
    old.write_text("previous result")
    with pytest.raises(ValueError, match="no image could be evaluated"):
        evaluate(object(), samples, "test", cfg, old.parent, quiet, "test")
    assert old.read_text() == "previous result"


def test_nonfinite_pixels_cannot_score_as_perfect():
    from preprocessing.images import percentile_norm
    from validation import fast_metrics, metrics
    raw = np.ones((16, 16), np.float32)
    for value in (np.nan, np.inf, -np.inf):
        raw[0, 0] = value
        with pytest.raises((ValueError, FloatingPointError)):
            percentile_norm(raw)
        with pytest.raises(FloatingPointError):
            metrics.compute_official(raw, np.ones_like(raw), ["psnr"])
        with pytest.raises(FloatingPointError):
            fast_metrics.compute_official(torch.tensor(raw), torch.ones(raw.shape), ["psnr"])


def test_saved_cv_assignments_reconstruct_distinct_folds(tmp_path):
    from preprocessing.split import make_split
    from tests.test_split import fake_pairs, sides

    cfg = Config().replace(split_folds=3, split_ratios=[.6, .2, .2])
    pairs = fake_pairs()
    _, report = make_split(cfg, pairs, quiet)
    path = tmp_path / "split.json"
    path.write_text(json.dumps(report))
    seen = set()
    for i in range(3):
        expected, _ = make_split(cfg.replace(split_fold=i), pairs, quiet)
        actual, _ = make_split(cfg.replace(split_fold=i, split_file=str(path)), pairs, quiet)
        assert sides(actual) == sides(expected)
        studies = sides(actual)["val"]
        assert studies and not seen.intersection(studies)
        seen.update(studies)
    assert seen == {g["group"] for g in report["groups"] if g.get("fold") is not None}
    legacy = {k: v for k, v in report.items() if k not in ("folds", "fold", "groups")}
    path.write_text(json.dumps(legacy))
    c = cfg.replace(split_file=str(path))
    restored, _ = make_split(c, pairs, quiet, replay_partition=True)
    assert sides(restored)["val"] == set(report["val_studies"])
    with pytest.raises(SystemExit, match="saved group assignments"):
        make_split(c, pairs, quiet)


def test_repaired_target_and_flatfield_identities(tmp_path):
    from preprocessing import flatfield, tiles
    raw = np.zeros((64, 64), dtype=np.uint16)
    raw[:32, :32] = 1000
    path = tmp_path / "target.tif"
    p = Pair(1, 1, "BF", 1, str(path), str(path), target_id="recorded_target")
    cfg = Config().replace(cache_dir=str(tmp_path), patch_size=32, train_tile=32, train_stride=32,
                           norm_from_catalog=False, min_fg=.25, fg_thresh=.1, num_workers=0)
    from dataclasses import replace
    resampled = cfg.replace(pixel_size_um=.1)
    assert tiles.tile_key(replace(p, pixel_size=.2), resampled) != tiles.tile_key(replace(p, pixel_size=.3), resampled)
    key = tiles.tile_key(p, cfg)
    tifffile.imwrite(path, raw)
    a = tiles.build_tile_index([p], cfg, quiet)[key]
    tifffile.imwrite(path, np.flip(raw).copy())
    b = tiles.build_tile_index([p], cfg, quiet)[key]
    np.testing.assert_array_equal(a["origins"], [[0, 0]])
    np.testing.assert_array_equal(b["origins"], [[32, 32]])
    stores = [tmp_path / name / "store.lmdb" for name in ("a", "b")]
    assert len({flatfield.default_path(cfg.replace(lmdb_path=str(store))) for store in stores}) == 2
    store = stores[0]
    store.mkdir(parents=True)
    data = store / "data.mdb"
    data.write_bytes(b"first")
    info = [(0, 3, 64, 64, np.ones((2, 2)), [0., 1.], "plane-id")]
    maps = flatfield.Maps(flatfield.write_maps(info, tmp_path / "maps.npz", .2, [1, 99],
                                               flatfield.store_revision(store)))
    assert maps.matches(store, .2, [1, 99]) and maps.find(0, 3, "plane-id") == 0
    with pytest.raises(ValueError, match="plane identity"):
        maps.find(0, 3, "another")
    data.write_bytes(b"rebuilt")
    assert not maps.matches(store, .2, [1, 99])


def test_zero_weight_preserves_discriminator():
    from model import build
    from tests.test_vqgan import tiny_cfg
    cfg = tiny_cfg(vq_disc_start=0, vq_disc_weight=0., vq_adaptive=False)
    net = build(cfg, torch.device("cpu"))
    before = {k: v.detach().clone() for k, v in net.D.state_dict().items()}
    net.train_step(torch.rand(2, 1, 32, 32), torch.rand(2, 2, 32, 32))
    assert all(torch.equal(v, net.D.state_dict()[k]) for k, v in before.items())
    assert not net.opt_D.state


@pytest.mark.parametrize("backend", ["tiff", "lmdb"])
def test_empty_epoch_never_writes_best(tmp_path, catalog_db, backend, monkeypatch):
    from tests.test_training import run
    with pytest.raises(SystemExit, match="samples_per_epoch"):
        run(tmp_path, catalog_db, "empty", "--no-eval", dataset="lmc1", samples_per_epoch=1,
            batch_images=2, data_backend=backend, val_studies=[2])
    assert not list(tmp_path.rglob("*.pt"))
    if backend == "tiff":
        from model.base import ImageModel
        monkeypatch.setattr(ImageModel, "train_batch", lambda *_: {"loss_G": 0.})
        with pytest.raises(RuntimeError, match="without a generator optimizer step"):
            run(tmp_path, catalog_db, "skipped", "--no-eval", dataset="lmc1", arch="unet", equivariant=False,
                epochs=1, epochs_decay=0, samples_per_epoch=2, batch_images=2, val_studies=[2])
        assert not list(tmp_path.rglob("*.pt"))


@pytest.mark.parametrize("backend", ["tiff", "lmdb"])
def test_resume_replays_updates_and_preserves_channel_order(tmp_path, catalog_db, monkeypatch, backend):
    from inference.predict import load_run
    from tests.test_training import run
    from training import train
    args = dict(dataset="lmc1", arch="unet", ngf=4, equivariant=False, train_tile=32, train_stride=32,
                patches_per_image=1, samples_per_epoch=4, val_pairs=2, val_tiles_per_image=1, epochs=2,
                epochs_decay=0, val_studies=[2], test_studies=[3], studies=[1, 2, 3], lr_policy="constant",
                organelles=["Nucleus", "Mitochondria"], dropout=True)
    args.update(data_backend=backend, num_workers=1)
    if backend == "lmdb":
        from preprocessing.build_store import build
        from tests.test_store import lmc1_cfg
        store = tmp_path / "training.lmdb"
        build(lmc1_cfg(tmp_path, catalog_db), store, tile=32, workers=0, log=quiet)
        args["lmdb_path"] = str(store)
    full = run(tmp_path, catalog_db, "continuous", "--validation-only", **args)
    assert (full / "eval_best_val/metrics.json").is_file() and not (full / "eval_best").exists()

    def interrupt(*args):
        raise InterruptedError("after epoch checkpoint")

    with monkeypatch.context() as ctx:
        ctx.setattr(train, "plot_curves", interrupt)
        with pytest.raises(InterruptedError):
            run(tmp_path, catalog_db, "interrupted", "--no-eval", **args)
    saved = next((tmp_path / "runs").glob("unet_interrupted_*"))
    def resume(*flags):
        monkeypatch.setattr(sys, "argv", ["train", "--resume", str(saved), "--no-eval", *flags])
        train.main()
    resume()
    def weights(run_dir):
        return torch.load(run_dir / "checkpoints/latest.pt", map_location="cpu", weights_only=False)["model"]["G"]
    ref, resumed = weights(full), weights(saved)
    for k, v in ref.items():
        torch.testing.assert_close(v, resumed[k], rtol=0, atol=0)
    config_path = saved / "config.yaml"
    original = config_path.read_bytes()
    for flags in (["--organelles", "Mitochondria", "Nucleus"], ["--ngf", "8"]):
        with pytest.raises(SystemExit, match="checkpoint settings"):
            resume(*flags)
        assert config_path.read_bytes() == original
    damaged = yaml.safe_load(original)
    damaged["data"]["organelles"] = ["Mitochondria", "Nucleus"]
    config_path.write_text(yaml.safe_dump(damaged))
    assert load_run(saved, device="cpu")[1].organelles == args["organelles"]


def test_screening_reads_validation_and_recovers_archived_identities(tmp_path):
    from validation.leaderboard import comparable, validation_entries
    for name in ("a", "b"):
        for fold, values in ((0, [0., .6]), (1, [.9])):
            run = tmp_path / name / str(fold)
            folder = run / "eval_best_val"
            folder.mkdir(parents=True)
            (run / "summary.json").write_text(json.dumps({"fold": fold, "arch": "unet"}))
            (folder / "metrics.json").write_text(json.dumps({"split": "val"}))
            test = run / "eval_best"
            test.mkdir()
            (test / "metrics.json").write_text("test results must never be opened")
            rows, manifest = [], []
            for i, val in enumerate(values):
                key = f"field-{fold}-{i}"
                rows.append(dict(source="source", study=fold, key=key, modality="BF", z=3, organelle="Nucleus",
                                 ssim=val))
                manifest.append({"key": key, "input": f"source/{key}", "targets": {"Nucleus": f"source/{key}-z2"}})
            (run / "split_images.json").write_text(json.dumps({"val": manifest}))
            with (folder / "per_image.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    def score(name):
        item, = validation_entries(tmp_path / name)
        return item[1]
    a, b = score("a"), score("b")
    assert a["by_organelle"]["Nucleus"]["ssim"] == pytest.approx(.5)
    assert comparable([a, b])
    path = tmp_path / "b" / "0" / "split_images.json"
    path.write_text(path.read_text().replace("-z2", "-z5"))
    assert not comparable([a, score("b")])
    path.unlink()
    assert score("b")["cohort_id"] is None


def test_index_rejects_ambiguous_fields_and_reloads_edited_focus(catalog_db, tmp_path):
    from catalog import db, focus
    from scraping.archive.index import set_pk, study_pk
    path = tmp_path / "catalog.db"
    shutil.copy(catalog_db, path)
    con = db.connect(path)
    with con:
        source, field, study = con.execute("SELECT source_id, set_no, study_pk FROM acquisition_sets LIMIT 1").fetchone()
        other = study_pk(con, source, 10000)
        with pytest.raises(ValueError, match="multiple studies"):
            set_pk(con, source, field, other)
        fid, rel, _ = next(iter(focus.sources(con)))
        study = int(focus.FILE.search(rel)[1])
        for plane in (2, 3):
            content = f"image_id\tnZ\tNucleus_best_z\n765432\t5\t{plane}\n"
            con.execute("UPDATE aux_content SET content=? WHERE file_id=?", (content, fid))
            focus.sync(con, quiet)
            assert con.execute("SELECT best_z FROM focus WHERE study_no=? AND set_no=765432 AND channel='Nucleus'",
                               (study,)).fetchone()[0] == plane
    con.close()


def test_joined_hpo_study_reuses_all_folds(tmp_path, catalog_db):
    from tests.test_hpo import hpo
    from tests.test_training import TINY
    path = tmp_path / "catalog.db"
    shutil.copy(catalog_db, path)
    settings = {**TINY, "dataset": "lmc1", "arch": "unet", "ngf": 4, "equivariant": False,
                "epochs": 1, "epochs_decay": 0, "samples_per_epoch": 4, "lr": "opt",
                "index": "db", "db_path": str(path), "cache_dir": str(tmp_path / "cache"),
                "split_folds": 2, "split_ratios": [.5, .5, 0], "studies": [1, 2, 3, 4]}
    config = tmp_path / "study.yaml"
    config.write_text(yaml.safe_dump(settings))
    study = tmp_path / "study"
    common = ("--study-dir", str(study), "--poll", "0.15", "--pruner", "none")
    hpo(*common, "--config", str(config), "--trial-folds", "0", "1", "--trials", "1")
    # Old studies stored the fold list only in the worker log.
    (study / "trial_folds.json").unlink()
    hpo(*common, "--trials", "2")
    assert json.loads((study / "trial_folds.json").read_text()) == [0, 1]
    folds = sorted(json.loads(p.read_text())["fold"] for p in (study / "trials").glob("*/summary.json"))
    assert folds == [0, 0, 1, 1]
    with pytest.raises(SystemExit, match="this study uses trial folds"):
        hpo(*common, "--trial-folds", "1", "--trials", "3")
    with pytest.raises(SystemExit, match="distinct folds"):
        hpo(*common, "--trial-folds", "0", "0", "--trials", "3")


def test_screen_cv_scores_validation_without_test(tmp_path, catalog_db, monkeypatch):
    from tests.test_cv import cv
    from tests.test_training import TINY
    from training import train
    from validation.leaderboard import validation_entries

    db = tmp_path / "screen.db"
    shutil.copy(catalog_db, db)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        **TINY, "dataset": "lmc1", "db_path": str(db), "index": "db", "arch": "unet", "ngf": 4,
        "equivariant": False, "split_group_by": "fov", "split_ratios": [.5, .25, .25],
        "split_balance": "groups", "epochs_decay": 0, "eval_pairs": 1,
        "cache_dir": str(tmp_path / "cache"), "out_dir": str(tmp_path / "runs"),
    }))
    group = tmp_path / "cv"
    args = ("--config", str(config), "--cv-dir", str(group), "--folds", "2", "--run-folds", "0",
            "--validation-only")
    cv(*args)
    run = next(p.parent for p in group.glob("*/summary.json"))
    assert len(validation_entries(group)) == 1
    assert not (run / "eval_best").exists()
    cv(*args)
    assert "already done" in (group / "cv_log.txt").read_text()
    # Early runs saved split.json only. Even when the legacy loader returns both partitions,
    # --eval-only --validation-only must evaluate the actual validation rows.
    (run / "split_images.json").unlink()
    monkeypatch.setattr(sys, "argv", ["train", "--eval-only", str(run), "--validation-only"])
    train.main()
    result = json.loads((run / "eval_best_val/metrics.json").read_text())
    assert result["split"] == "val"
