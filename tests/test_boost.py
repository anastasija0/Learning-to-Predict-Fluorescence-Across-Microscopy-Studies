"""Boosting (model/boost.py): a new stage starts as the stages before it, and training.cv chains the stages."""
import csv
import json
import shutil

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")
pytest.importorskip("matplotlib")

from model.boost import BoostedGenerator, zero_last_layer  # noqa: E402
from model.networks import UNetGenerator  # noqa: E402
from tests.test_cv import cv  # noqa: E402
from tests.test_training import TINY  # noqa: E402


@pytest.mark.parametrize("prev_input", [True, False])
def test_a_new_stage_starts_as_the_previous_and_only_it_trains(prev_input):
    torch.manual_seed(0)
    prev = UNetGenerator(1, 1, 5, 8)
    new = UNetGenerator(2 if prev_input else 1, 1, 5, 8)
    zero_last_layer(new)
    G = BoostedGenerator(prev, new, shrinkage=0.5, prev_input=prev_input).train()
    assert not prev.training and G.stages == 2
    x = torch.rand(2, 1, 32, 32) * 2 - 1
    with torch.no_grad():
        torch.testing.assert_close(G(x), prev(x).clamp(-1, 1))
    G(x).sum().backward()
    assert all(p.grad is None for p in prev.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in new.parameters())
    assert G.export() is not G


def test_two_boosting_stages_per_fold(tmp_path, catalog_db):
    db = tmp_path / "cv.db"
    shutil.copy(catalog_db, db)
    settings = {**TINY, "run_name": "bst", "index": "db", "db_path": str(db), "out_dir": str(tmp_path / "runs"),
                "cache_dir": str(tmp_path / "cache"), "dataset": "S-BIAD1047", "split_group_by": "fov",
                "split_ratios": [0.5, 0.25, 0.25], "split_balance": "groups", "split_shuffle": True}
    config = tmp_path / "bst.yaml"
    config.write_text(yaml.safe_dump(settings))
    cv("--config", str(config), "--folds", "2", "--archs", "unet", "--boost-stages", "2", "--run-folds", "0")
    cv_dir = next((tmp_path / "runs").glob("cv_bst_lmc1_2fold_*"))
    first = next(cv_dir.glob("unet_bst_lmc1_fold0_*"))
    second = next(cv_dir.glob("unet_bst_boost2_lmc1_fold0_*"))
    s2 = json.loads((second / "summary.json").read_text())
    assert s2["boost_stage"] == 2 and s2["boost_prev"] == str(first)
    assert yaml.safe_load((second / "config.yaml").read_text())["boost"]["prev"] == str(first)
    assert "boosting: stage 2" in (second / "log.txt").read_text()
    assert (second / "eval_best" / "metrics.json").exists()        # the chain F_2, scored
    rows = list(csv.DictReader(open(cv_dir / "cv_summary.csv")))
    assert sorted(r["arch"] for r in rows) == ["unet", "unet_boost2"]
    summary = json.loads((cv_dir / "cv_summary.json").read_text())
    assert any(k.startswith("test_ssim: unet - unet_boost2") or k.startswith("test_ssim: unet_boost2 - unet")
               for k in summary["paired"])
    cv("--config", str(config), "--folds", "2", "--archs", "unet", "--boost-stages", "2", "--run-folds", "0",
       "--cv-dir", str(cv_dir))                                     # again: both stages are done
    assert "skip  unet_fold0_boost2" in (cv_dir / "cv_log.txt").read_text(encoding="utf-8")

    moved = tmp_path / "copied" / cv_dir.name                      # trained on the pod, opened on the server
    moved.parent.mkdir()
    shutil.move(str(cv_dir), str(moved))
    from inference import predict
    model, cfg, _ = predict.load_run(moved / second.name)
    assert cfg.boost_prev == str(moved / first.name) and model.G.stages == 2


def test_boosting_on_top_of_a_finished_cv(tmp_path, catalog_db):
    """Also with several organelles: the new stage sees the image and the previous stages' prediction of each."""
    db = tmp_path / "cv.db"
    shutil.copy(catalog_db, db)
    settings = {**TINY, "run_name": "bst", "index": "db", "db_path": str(db), "out_dir": str(tmp_path / "runs"),
                "cache_dir": str(tmp_path / "cache"), "dataset": "S-BIAD1047", "split_group_by": "fov",
                "split_ratios": [0.5, 0.25, 0.25], "split_balance": "groups", "split_shuffle": True,
                "organelles": ["Nucleus", "Mitochondria"]}
    config = tmp_path / "bst.yaml"
    config.write_text(yaml.safe_dump(settings))
    args = ("--config", str(config), "--folds", "2", "--archs", "unet", "--run-folds", "0")
    cv(*args)                                                       # a CV without boosting
    cv_dir = next((tmp_path / "runs").glob("cv_bst_lmc1_2fold_*"))
    first = next(cv_dir.glob("unet_bst_lmc1_fold0_*"))
    cv(*args, "--boost-stages", "2", "--cv-dir", str(cv_dir))      # joined with a second stage
    assert list(cv_dir.glob("unet_bst_lmc1_fold0_*")) == [first]   # its run is stage 1, not trained again
    second = next(cv_dir.glob("unet_bst_boost2_lmc1_fold0_*"))
    assert json.loads((second / "summary.json").read_text())["boost_prev"] == str(first)
    assert (second / "eval_best" / "metrics.json").exists()
    with pytest.raises(SystemExit, match="other settings"):         # anything else is still another experiment
        cv(*args, "--boost-shrinkage", "0.5", "--cv-dir", str(cv_dir))


def test_boosting_and_refocusing_dont_mix():
    from training import config as C
    with pytest.raises(SystemExit, match="refocus"):
        C.Config().replace(boost_stages=2, refocus_enabled=True, equivariant=True, z_mode="all")
