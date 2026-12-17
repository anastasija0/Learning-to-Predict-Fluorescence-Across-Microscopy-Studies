"""Training data and a whole run on the synthetic catalog (needs torch, scikit-image, matplotlib)."""
import csv
import json
import shutil
import sys

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")
pytest.importorskip("matplotlib")

from preprocessing import dataset, pairs as P, tiles  # noqa: E402
from tests.test_pairs import make_cfg, quiet  # noqa: E402

TINY = dict(train_tile=64, train_stride=64, patch_size=32, patches_per_image=3, ngf=8, ndf=8, epochs=1,
            epochs_decay=1, samples_per_epoch=8, batch_images=2, num_workers=0, device="cpu", val_pairs=4,
            val_tiles_per_image=2, eval_pairs=4, eval_batch=4, save_predictions=2, n_samples=2)


def test_partial_reads_give_the_same_patches(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, **TINY, cache_dir=str(tmp_path / "cache"))
    samples = P.group_samples([p for p in P.find_pairs(cfg, quiet) if (p.study, p.set_no) != (4, 9)], ["Nucleus"])[:12]
    index = tiles.build_tile_index(samples, cfg, quiet)
    samples = tiles.keep_with_tiles(samples, index, cfg, quiet)
    fast = dataset.TrainPatches(samples, index, cfg)                      # stored percentiles: strips only
    cfg_slow = make_cfg(tmp_path, catalog_db, **TINY, norm_from_catalog=False)
    slow = dataset.TrainPatches(samples, index, cfg_slow)                 # whole images, percentiles computed
    for i in range(len(samples)):
        torch.manual_seed(i)
        xf, yf, mf = fast[i]
        torch.manual_seed(i)
        xs, ys, ms = slow[i]
        assert torch.allclose(xf, xs, atol=1e-6) and torch.allclose(yf, ys, atol=1e-6) and mf.tolist() == [1.0]


def test_balance_weights_by_group():
    class Q:
        def __init__(self, study, label):
            self.study, self.label = study, label
    ps = [Q(1, "a")] * 4 + [Q(2, "a")]
    assert dataset.balance_weights(ps, ["study"], "equal") == [0.25] * 4 + [1.0]
    assert dataset.balance_weights(ps, ["label"], "equal") == [0.2] * 5
    assert dataset.balance_weights(ps, ["study"], "none") == [1.0] * 5


def run(tmp_path, catalog_db, name, *flags, **over):
    from training import train
    db = tmp_path / f"{name}.db"
    shutil.copy(catalog_db, db)
    settings = {**TINY, "run_name": name, "index": "db", "db_path": str(db), "out_dir": str(tmp_path / "runs"),
                "cache_dir": str(tmp_path / f"cache_{name}"), **over}
    config = tmp_path / f"{name}.yaml"
    config.write_text(yaml.safe_dump(settings))
    argv, sys.argv = sys.argv, ["train", "--config", str(config), *flags]
    try:
        train.main()
    finally:
        sys.argv = argv
    arch = over.get("arch", "pix2pix")
    return max((tmp_path / "runs").glob(f"{arch}_{name}_*"))           # run folders: <arch>_<run_name>_...


BLANK = [{"name": "blank / dark", "where": "input_std = 0 OR input_p99_8 - input_p1 < 25",
          "drop_from": ["train", "val", "test"]}]


def test_whole_run_on_lmc1(tmp_path, catalog_db):
    out = run(tmp_path, catalog_db, "native", "--dataset", "lmc1", z_mode="all", max_defocus_um=1.0, val_studies=[2],
              rules=BLANK)
    assert out.name.startswith("pix2pix_native_lmc1_")
    split = json.loads((out / "split.json").read_text())
    assert {s["study"] for s in split["studies"]} == {1, 2, 3, 4} and split["dataset"] == "S-BIAD1047"
    metrics = json.loads((out / "eval_best" / "metrics.json").read_text())
    assert set(metrics["by"]) >= {"study", "label", "defocus_band"} and metrics["model"]["n"] > 0
    rows = list(csv.DictReader(open(out / "eval_best" / "per_image.csv")))
    assert rows and {"defocus_band", "label", "pixel_size"} <= set(rows[0]) and {r["source"] for r in rows} == {"S-BIAD1047"}
    log = (out / "log.txt").read_text()
    assert "dataset S-BIAD1047" in log and "within 1 µm" in log and "rules dropped 1 pairs" in log
    assert yaml.safe_load((out / "config.yaml").read_text())["data"]["dataset"] == "S-BIAD1047"   # resume keeps it
    with pytest.raises(SystemExit, match="can't change"):
        from training import train
        argv, sys.argv = sys.argv, ["train", "--resume", str(out), "--dataset", "LMC_2026"]
        try:
            train.main()
        finally:
            sys.argv = argv


def test_whole_run_on_lmc2_resampled(tmp_path, catalog_db):
    out = run(tmp_path, catalog_db, "resampled", dataset="LMC_2026", val_studies=[32], pixel_size_um=0.08,
              z_mode="best", balance_by=["cell_line"])
    split = json.loads((out / "split.json").read_text())
    assert {s["study"] for s in split["studies"]} == {1, 31, 32} and split["dataset"] == "LMC_2026"
    rows = list(csv.DictReader(open(out / "eval_best" / "per_image.csv")))
    assert rows and all(float(r["ssim"]) == float(r["ssim"]) for r in rows)      # metrics at native size, no NaN


def test_a_run_without_dataset_stops_before_making_a_folder(tmp_path, catalog_db, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit, match="--dataset"):
        run(tmp_path, catalog_db, "nodataset")
    assert not (tmp_path / "runs").exists()


def test_three_way_split_scores_the_test_set(tmp_path, catalog_db):
    out = run(tmp_path, catalog_db, "threeway", "--dataset", "lmc1", split_ratios=[0.5, 0.25, 0.25],
              split_balance="groups", split_shuffle=True, rules=BLANK + [{"where": "label = 'dapi'", "weight": 2.0}])
    split = json.loads((out / "split.json").read_text())
    test_studies = split["sets"]["test"]["studies"]
    assert len(test_studies) == 1 and not set(test_studies) & set(split["sets"]["train"]["studies"])
    metrics = json.loads((out / "eval_best" / "metrics.json").read_text())
    assert metrics["split"] == "test" and set(metrics["by_study"]) == {str(s) for s in test_studies}
    assert "whole test images" in (out / "log.txt").read_text()
