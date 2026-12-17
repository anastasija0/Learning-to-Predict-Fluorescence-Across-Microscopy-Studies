"""Shape-aware training: the new reconstruction terms (MS-SSIM, gradient, Dice, foreground weighting, the Fourier terms
of feat/vqgan), the segmentation head, and the shape metrics of the evaluation."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
skimage = pytest.importorskip("skimage")

import model as model_mod  # noqa: E402
from model import losses, seghead  # noqa: E402
from tests.test_pairs import make_cfg  # noqa: E402
from tests.test_training import TINY  # noqa: E402
from training import config as C  # noqa: E402
from validation import metrics  # noqa: E402

BOTH = ["Nucleus", "Mitochondria"]
CPU = torch.device("cpu")


def blobs(n=4, size=64, seed=0, k=3):
    """(n, size, size) images in [0, 1]: a dark background and k bright discs each."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    out = np.full((n, size, size), 0.05, np.float32)
    for i in range(n):
        for _ in range(k):
            cy, cx, r = rng.uniform(10, size - 10), rng.uniform(10, size - 10), rng.uniform(4, 8)
            out[i][(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = rng.uniform(0.6, 1.0)
    return torch.from_numpy(out + rng.normal(0, 0.01, out.shape).astype(np.float32)).clamp(0, 1)


def test_loss_terms_list_is_the_configs():
    assert C.LOSS_TERMS == losses.TERMS


def test_otsu_is_skimages():
    from skimage.filters import threshold_otsu
    imgs = blobs(5, seed=1)
    fg, t = losses.otsu(imgs)
    for img, ti, f in zip(imgs.numpy(), t.numpy(), fg.numpy()):
        sk = threshold_otsu(img)
        assert abs(ti - sk) <= (img.max() - img.min()) / 256 + 1e-6
        assert np.array_equal(f, img > ti)
    flat_fg, _ = losses.otsu(torch.full((1, 16, 16), 0.3))
    assert not flat_fg.any()                                            # a flat image has no foreground


def test_informative_leaves_out_empty_patches():
    r = torch.cat([blobs(2), torch.rand(1, 64, 64) * 0.02])           # two with discs, one empty (noise only)
    fg, _ = losses.otsu(r)
    assert losses.informative(r, fg).tolist() == [True, True, False]


def test_ms_ssim():
    a = blobs(3, size=96)
    assert torch.allclose(losses.ms_ssim(a, a), torch.ones(3), atol=1e-4)
    blur = torch.nn.functional.avg_pool2d(a[:, None], 5, 1, 2)[:, 0]
    worse = torch.nn.functional.avg_pool2d(a[:, None], 11, 1, 5)[:, 0]
    s1, s2 = losses.ms_ssim(blur, a), losses.ms_ssim(worse, a)
    assert (s1 < 1).all() and (s2 < s1).all()
    assert torch.isfinite(losses.ms_ssim(a[:, :24, :24], a[:, :24, :24].flip(-1))).all()   # few scales fit


def test_dice_punishes_a_blank_prediction_more_than_l1_does(tmp_path, catalog_db):
    """The point of the shape terms: on a sparse target, a blank (background-only) prediction is nearly as good as a
    blurred one for L1, but the worst there is for Dice."""
    t = blobs(4, k=2) * 2 - 1
    t = t[:, None]
    blank = torch.full_like(t, float(t.quantile(0.2)))
    blurred = torch.nn.functional.avg_pool2d(t, 7, 1, 3)
    cfg = lambda **w: make_cfg(tmp_path, catalog_db, organelles=["Nucleus"], loss_l1=0.0, **w)
    l1 = losses.ReconstructionLoss(make_cfg(tmp_path, catalog_db, organelles=["Nucleus"]))
    dice = losses.ReconstructionLoss(cfg(loss_dice=1.0))
    assert dice(t, t)[0] < 0.15 and dice(blank, t)[0] > 0.9 and dice(blurred, t)[0] < 0.5
    l1_ratio = float(l1(blank, t)[0] / l1(blurred, t)[0])
    dice_ratio = float(dice(blank, t)[0] / dice(blurred, t)[0])
    assert dice_ratio > 2 * l1_ratio


def test_foreground_weight(tmp_path, catalog_db):
    t = blobs(2)[:, None] * 2 - 1
    fake = t.clone()
    fg, _ = losses.otsu((t[:, 0] + 1) / 2)
    fake[:, 0][fg] -= 0.5                                              # wrong on the foreground only
    plain = losses.ReconstructionLoss(make_cfg(tmp_path, catalog_db, organelles=["Nucleus"]))
    weighted = losses.ReconstructionLoss(make_cfg(tmp_path, catalog_db, organelles=["Nucleus"], loss_fg_weight=4.0))
    share = float(fg.float().mean())
    assert float(plain(fake, t)[0]) == pytest.approx(0.5 * share, rel=1e-4)
    assert float(weighted(fake, t)[0]) == pytest.approx(0.5 * 5 * share / (1 + 4 * share), rel=1e-4)
    with pytest.raises(SystemExit, match="loss_fg_weight"):
        C.Config.from_flat({"loss_l1": 0.0, "loss_ssim": 1.0, "loss_fg_weight": 2.0})


def test_every_term_with_a_mask_and_gradients(tmp_path, catalog_db):
    weights = {f"loss_{t}": 1.0 for t in losses.TERMS}
    rec = losses.ReconstructionLoss(make_cfg(tmp_path, catalog_db, organelles=BOTH, loss_fg_weight=2.0, **weights))
    y = torch.cat([blobs(3, seed=2)[:, None], torch.rand(3, 1, 64, 64) * 0.02], 1) * 2 - 1   # mito: empty
    fake = (torch.rand(3, 2, 64, 64) * 2 - 1).requires_grad_(True)
    mask = torch.tensor([[1, 1], [1, 0], [0, 1]], dtype=torch.float32)
    total, parts = rec(fake, y, mask)
    assert set(parts) == set(losses.TERMS) and torch.isfinite(total)
    total.backward()
    assert torch.isfinite(fake.grad).all() and fake.grad[mask == 0].abs().sum() == 0
    assert float(rec(y, y)[1]["l1"]) == 0.0 and float(rec(y, y)[1]["msssim"]) < 1e-3
    assert "Dice" in model_mod.loss_text(rec_cfg := make_cfg(tmp_path, catalog_db, loss_dice=0.5, loss_fg_weight=2.0))
    assert "foreground x3" in model_mod.loss_text(rec_cfg)


@pytest.mark.parametrize("arch", ["unet", "pix2pix"])
def test_segmentation_head_trains_and_predicts_intensities_only(tmp_path, catalog_db, arch):
    cfg = make_cfg(tmp_path, catalog_db, organelles=BOTH, **TINY, arch=arch, seg_head=True, loss_seg=1.0,
                   beta1=0.9, lr=1e-3, dropout=False)
    torch.manual_seed(0)
    model = model_mod.build(cfg, CPU)
    assert isinstance(model.G, seghead.MaskedGenerator)
    x = blobs(4, size=32, seed=3)[:, None]
    y = torch.cat([x, x], 1)
    mask = torch.tensor([[1, 1], [1, 0], [1, 0], [1, 1]], dtype=torch.float32)
    first = model.train_step(x, y, mask)
    assert {"seg_bce", "seg_dice"} <= set(first) and all(np.isfinite(v) for v in first.values())
    for _ in range(40):
        last = model.train_step(x, y, mask)
    assert last["seg_bce"] < first["seg_bce"]
    assert model.predict(x).shape == (4, 2, 32, 32)                    # intensities only
    masks = seghead.predict_masks(model, x)
    assert masks.shape == (4, 2, 32, 32) and float(masks.min()) >= 0 and float(masks.max()) <= 1
    state = model.state_dict()
    again = model_mod.build(cfg, CPU)
    again.load_state_dict(state)
    assert torch.allclose(again.predict(x), model.predict(x))
    gated = model_mod.build(cfg.replace(seg_gate=2.0), CPU)
    gated.load_state_dict(state)
    assert (gated.predict(x) <= model.predict(x) + 1e-6).all()        # p^2 <= 1: background only goes down
    with pytest.raises(SystemExit, match="seg_head"):
        C.Config.from_flat({"seg_head": True, "boost_stages": 2})


def test_shape_metrics():
    """The case SSIM hides: the background right, one of the organelles missed."""
    from skimage.measure import label
    t = blobs(1, size=96, seed=4, k=3)[0].numpy() * 1000 + 100
    good = metrics.shape_official(t * 2 + 5, t)                       # any intensity scale: the same shapes
    assert good["dice"] > 0.99 and good["ssim_fg"] > 0.99 and abs(good["fg_ratio"] - 1) < 1e-6
    objects = label(t > 400)
    biggest = np.argmax(np.bincount(objects.ravel())[1:]) + 1
    missed = t.copy()
    missed[objects == biggest] = np.median(t)                         # the largest object predicted as background
    m = metrics.shape_official(missed, t)
    full = metrics.compute_official(missed, t, shape=True)
    assert m["dice"] < 0.8 and m["ssim_fg"] < m["ssim_bg"] - 0.3
    assert full["ssim"] > 0.8                                         # SSIM barely notices
    assert {k: full[k] for k in metrics.SHAPE} == m
    assert full["ssim"] == pytest.approx(metrics.compute_official(missed, t)["ssim"], abs=1e-12)
    assert set(metrics.SHAPE) == set(good)


@pytest.mark.parametrize("arch,over", [
    ("pix2pix", dict(seg_head=True, loss_ssim=1.0, loss_pcc=1.0)),
    ("unet", dict(seg_head=True, loss_fg_weight=4.0, loss_dice=0.5)),
    ("pix2pix", dict(loss_ssim=1.0, loss_pcc=1.0, loss_complex_fourier=0.1, target_denoise="gaussian:1.0")),
], ids=["pix2pix-seghead", "unet-seghead-fgdice", "pix2pix-lmc2-terms"])
def test_a_whole_run_with_the_new_terms(tmp_path, catalog_db, arch, over):
    """train.main end to end (training, metrics.csv, evaluation with the shape metrics), as the screening steps run
    it: a step of train_step alone misses what training reads off the generator (its depth, ...)."""
    import csv
    import json
    from tests.test_training import run
    out = run(tmp_path, catalog_db, "terms", "--dataset", "lmc1", z_mode="all", val_studies=[2], arch=arch, **over)
    metrics = json.loads((out / "eval_best" / "metrics.json").read_text())
    assert metrics["model"]["n"] > 0
    header = next(csv.reader(open(out / "metrics.csv")))
    if over.get("seg_head"):
        assert {"seg_bce", "seg_dice"} <= set(header)
    assert "rec_l1" in header
