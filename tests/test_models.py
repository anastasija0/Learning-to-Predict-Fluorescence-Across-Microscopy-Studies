"""The U-Net next to pix2pix: reconstruction losses, schedules, early stopping, ensembles, checkpoints."""
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")
pytest.importorskip("matplotlib")

import model as model_mod  # noqa: E402
from model import losses  # noqa: E402
from model.base import Ensemble  # noqa: E402
from model.pix2pix import Pix2Pix  # noqa: E402
from model.unet import UNet  # noqa: E402
from tests.test_pairs import make_cfg  # noqa: E402
from tests.test_training import TINY, run  # noqa: E402
from training.early_stop import EarlyStopping  # noqa: E402
from validation import metrics  # noqa: E402

BOTH = ["Nucleus", "Mitochondria"]
CPU = torch.device("cpu")


def test_ssim_and_pcc_match_the_metrics():
    rng = np.random.default_rng(0)
    a = rng.random((64, 64)).astype(np.float32)
    b = np.clip(a + 0.2 * rng.standard_normal((64, 64)), 0, 1).astype(np.float32)
    ta, tb = torch.from_numpy(a)[None], torch.from_numpy(b)[None]
    assert abs(float(losses.pcc(ta, tb)) - metrics.pcc(a, b)) < 1e-4
    assert abs(float(losses.ssim(ta, tb)) - metrics.ssim(a, b)) < 0.02        # same window; theirs pads the border
    assert abs(float(losses.ssim(ta, ta)) - 1) < 1e-5 and abs(float(losses.pcc(ta, ta)) - 1) < 1e-5


def test_reconstruction_loss_terms_and_mask(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, organelles=BOTH, loss_l1=0.16, loss_ssim=0.84, loss_pcc=1.0, loss_l2=0.5)
    rec = losses.ReconstructionLoss(cfg)
    y = torch.rand(3, 2, 32, 32) * 2 - 1
    total, parts = rec(y, y)
    assert set(parts) == {"l1", "l2", "ssim", "pcc"} and float(total) < 1e-4    # perfect prediction: ~0
    mask = torch.tensor([[1, 0], [1, 1], [0, 1]], dtype=torch.float32)
    fake = torch.rand(3, 2, 32, 32) * 2 - 1
    garbage = y.clone()
    garbage[mask == 0] = 7.0                                           # what a missing channel holds can't matter
    assert torch.allclose(rec(fake, y, mask)[0], rec(fake, garbage, mask)[0])
    l1_only = losses.ReconstructionLoss(make_cfg(tmp_path, catalog_db, organelles=BOTH))
    m = mask[:, :, None, None]                                         # the masked L1 of the earlier version
    old = (torch.abs(fake - y) * m).sum() / (m.sum() * 32 * 32)
    assert torch.allclose(l1_only(fake, y, mask)[0], old)


def test_otsu_foreground_matches_skimage():
    filters = pytest.importorskip("skimage.filters")
    rng = np.random.default_rng(0)
    imgs = [rng.random((40, 40)) ** 3, np.where(rng.random((40, 40)) < 0.2, 0.9, 0.1) + rng.normal(0, 0.05, (40, 40)),
            np.full((40, 40), 0.5)]
    r = torch.tensor(np.stack(imgs), dtype=torch.float32) * 2 - 1
    fg = losses.otsu_foreground(r).numpy()
    assert fg[2].all()                                                          # constant: all foreground
    for img, f in zip(r.numpy()[:2], fg[:2]):
        assert np.mean(f == (img > filters.threshold_otsu(img))) > 0.999


def test_foreground_l1_and_pixel_weights():
    from types import SimpleNamespace
    cfg = SimpleNamespace(loss_l1=1.0, loss_l2=0, loss_ssim=0, loss_pcc=0, loss_spectral=0, l1_mode="foreground")
    real = torch.full((2, 1, 8, 8), -1.0)
    real[:, :, 2:5, 2:5] = 1.0
    background, foreground = real.clone(), real.clone()
    background[:, :, 0, 0] += 1                                                 # an error off the cells only
    foreground[:, :, 3, 3] -= 1                                                 # on them
    rec = losses.ReconstructionLoss(cfg)
    assert float(rec(background, real)[0]) == 0
    assert float(rec(foreground, real)[0]) == pytest.approx(1 / 9)
    plain = losses.ReconstructionLoss(SimpleNamespace(**{**vars(cfg), "l1_mode": "standard"}))
    w = torch.ones_like(real)
    w[:, :, 0, 0] = 3
    assert float(plain(background, real, None, w)[0]) == pytest.approx(3 / 66)  # (target_variance's weights)
    assert float(plain(background, real)[0]) == pytest.approx(1 / 64)


def test_unet_learns_and_ignores_missing_targets(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, organelles=BOTH, **TINY, arch="unet", beta1=0.9, lr=1e-3, dropout=False)
    torch.manual_seed(0)
    x = torch.rand(4, 1, 32, 32)
    y = torch.cat([x, 1 - x], 1)                                       # learnable: the input and its negative
    mask = torch.tensor([[1, 1], [1, 0], [1, 0], [1, 1]], dtype=torch.float32)
    model = model_mod.build(cfg, CPU)
    assert isinstance(model, UNet) and not hasattr(model, "D")
    first = model.train_step(x, y, mask)["loss_rec"]
    for _ in range(60):
        last = model.train_step(x, y, mask)["loss_rec"]
    assert last < 0.75 * first
    garbage = y.clone()
    garbage[mask == 0] = 7.0
    out = []
    for target in (y, garbage):
        torch.manual_seed(0)
        m = UNet(cfg, CPU)
        out.append(m.train_step(x, target, mask))
    assert out[0] == out[1]
    assert model.predict(x).shape == (4, 2, 32, 32)


def test_pix2pix_reports_the_unweighted_reconstruction_loss(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, **TINY, loss_l1=0.5, loss_ssim=0.5)
    model = model_mod.build(cfg, CPU)
    assert isinstance(model, Pix2Pix)
    out = model.train_step(torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32))
    assert math.isclose(out["loss_G_L1"], cfg.lambda_l1 * out["loss_rec"], rel_tol=1e-5)
    assert {"rec_l1", "rec_ssim", "loss_D"} <= set(out)


@pytest.mark.parametrize("arch", ["pix2pix", "unet"])
def test_checkpoints_round_trip(tmp_path, catalog_db, arch):
    cfg = make_cfg(tmp_path, catalog_db, **TINY, arch=arch, lr_policy="plateau")
    a = model_mod.build(cfg, CPU)
    a.train_step(torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32))
    a.end_epoch(0.5)
    b = model_mod.build(cfg, CPU)
    b.load_state_dict(a.state_dict())
    x = torch.rand(2, 1, 32, 32)
    assert torch.allclose(a.predict(x), b.predict(x)) and b.sched[0].best == 0.5


def test_lr_policies(tmp_path, catalog_db):
    def lrs(policy, metrics=None, **over):
        cfg = make_cfg(tmp_path, catalog_db, **{**TINY, "epochs": 4, "epochs_decay": 4, "lr": 1.0, "arch": "unet",
                                                "lr_policy": policy, **over})
        m = model_mod.build(cfg, CPU)
        out = []
        for e in range(8):
            out.append(m.lr)
            m.end_epoch(None if metrics is None else metrics[e])
        return out

    assert lrs("linear") == pytest.approx([1, 1, 1, 1, 0.8, 0.6, 0.4, 0.2])
    cos = lrs("cosine")
    assert cos[0] == 1 and all(a > b for a, b in zip(cos, cos[1:])) and cos[4] == pytest.approx(0.5)
    assert lrs("constant") == [1.0] * 8
    flat = lrs("plateau", metrics=[0.1, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], plateau_patience=2, plateau_factor=0.5)
    assert flat[:5] == [1, 1, 1, 1, 1] and flat[5] == 0.5             # 3 validations without a gain: halved


def test_early_stopping(tmp_path, catalog_db):
    def stops(values, **over):
        es = EarlyStopping(make_cfg(tmp_path, catalog_db, **{"early_stop_patience": 3, "early_stop_start": 0, **over}))
        for epoch, v in enumerate(values, 1):
            if es.step(epoch, v):
                return epoch, es.best_epoch
        return None, es.best_epoch

    assert stops([0.1, 0.2, 0.3, 0.3, 0.3, 0.3, 0.9]) == (6, 3)           # 3 epochs without a gain after epoch 3
    assert stops([0.1, 0.2, 0.3, 0.3, 0.3, 0.3], early_stop_patience=0) == (None, 3)   # off
    assert stops([0.5, 0.5005, 0.501, 0.5015, 0.502], early_stop_min_delta=0.01) == (4, 1)
    late = stops([0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], early_stop_start=4)
    assert late == (7, 1)                                              # the wait counts only after epoch 4
    auto = EarlyStopping(make_cfg(tmp_path, catalog_db, early_stop_patience=3, epochs=50, lr_policy="linear"))
    assert auto.start == 50                                            # auto: from the start of the decay
    assert EarlyStopping(make_cfg(tmp_path, catalog_db, early_stop_patience=3, lr_policy="plateau")).start == 0
    mae = stops([0.5, 0.4, 0.45, 0.45, 0.45], best_metric="mae")       # lower is better
    assert mae == (5, 2)


def test_ensembles_average_their_models(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, **TINY, arch="unet")
    a, b = UNet(cfg, CPU), UNet(cfg, CPU)
    x = torch.rand(3, 1, 32, 32)
    assert torch.allclose(Ensemble([a, b]).predict(x), (a.predict(x) + b.predict(x)) / 2)


def test_whole_unet_run_stops_early(tmp_path, catalog_db):
    out = run(tmp_path, catalog_db, "plain", "--dataset", "lmc1", arch="unet", val_studies=[2], test_studies=[3],
              epochs=6, epochs_decay=0, lr=1e-9, lr_policy="constant", early_stop_patience=2, early_stop_start=0,
              early_stop_min_delta=0.5)
    assert out.name.startswith("unet_plain_lmc1_")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["arch"] == "unet" and summary["stopped_early"] and summary["epochs_run"] == 3
    assert summary["best_epoch"] >= 1 and summary["epochs_planned"] == 6
    log = (out / "log.txt").read_text(encoding="utf-8")
    assert "model: unet" in log and "early stopping at epoch 3" in log
    metrics_json = json.loads((out / "eval_best" / "metrics.json").read_text())
    assert metrics_json["split"] == "test"
    from training import train
    import sys
    argv, sys.argv = sys.argv, ["train", "--resume", str(out)]          # a stopped run stays stopped
    try:
        train.main()
    finally:
        sys.argv = argv
    assert "stopped early at epoch 3; nothing to train" in (out / "log.txt").read_text(encoding="utf-8")
