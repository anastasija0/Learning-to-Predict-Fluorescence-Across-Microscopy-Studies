"""Steps toward studies the model hasn't seen: balanced sampling (training.study_balance with data_backend lmdb,
training.organelle_balance) and the augmentation of preprocessing.aug_* (preprocessing/augment.py)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lmdb")
pytest.importorskip("zstandard")
pytest.importorskip("scipy")

from preprocessing import augment as A  # noqa: E402
from preprocessing import dataset, patches  # noqa: E402
from tests.test_pairs import quiet  # noqa: E402
from tests.test_store import built, index_of, toy_index  # noqa: E402,F401
from training import config as C  # noqa: E402


# ============================================================================ the augmentation itself
def test_zoom_sizes_and_input_augmentation():
    aug = A.Augment(p=1.0, scale=0.4)
    rng = np.random.default_rng(0)
    sizes = np.array([aug.size(rng, 100, 1000) for _ in range(4000)])
    assert sizes.min() >= round(100 * math.exp(-0.4)) and sizes.max() <= round(100 * math.exp(0.4))
    assert abs(np.median(np.log(sizes / 100))) < 0.03                  # log-uniform around 1
    assert max(aug.size(rng, 100, 110) for _ in range(200)) == 110     # capped: the tile, the image
    assert all(A.Augment(p=0.0, scale=0.4).size(rng, 100, 1000) == 100 for _ in range(50))
    half = A.Augment(p=0.5, blur=1.0, noise=0.05)
    drawn = [half.params(rng) for _ in range(4000)]
    assert abs(np.mean(["blur" in d for d in drawn]) - 0.5) < 0.03
    assert all(0 <= d.get("noise", 0) <= 0.05 and ("noise" in d) == ("noise_seed" in d) for d in drawn)
    assert not A.Augment() and A.Augment().describe() == "none" and "zoom 0.67x-1.49x" in aug.describe()

    a = np.random.default_rng(1).random((64, 64)).astype(np.float32)
    assert A.apply(a, {}) is a                                         # nothing drawn: the patch itself
    blurred = A.apply(a, {"blur": 2.0})
    assert blurred.std() < 0.5 * a.std() and abs(blurred.mean() - a.mean()) < 0.01
    low = A.apply(a, {"contrast": -0.7})
    assert low.std() < a.std() and abs(low.mean() - a.mean()) < 1e-3
    assert np.all(A.apply(a, {"gamma": 0.5}) <= a + 1e-6)              # gamma > 1 darkens [0, 1]
    noisy = A.apply(a, {"noise": 0.1, "noise_seed": 3})
    assert np.array_equal(noisy, A.apply(a, {"noise": 0.1, "noise_seed": 3})) and not np.array_equal(noisy, a)
    for p in ({"brightness": 0.5}, {"brightness": -0.5}, {"contrast": 0.7}, {"noise": 1, "noise_seed": 1}):
        out = A.apply(a, p)
        assert out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1
    flat = np.full((3, 80, 80), 0.25, np.float32)
    small = A.resize(flat, 48)
    assert small.shape == (3, 48, 48) and np.allclose(small, 0.25) and A.resize(a, 64) is a
    assert A.resize(a, 97).shape == (97, 97)


# ============================================================================ balanced sampling
def test_organelle_and_group_weights():
    sets = [{"Nucleus"}] * 90 + [{"Nucleus", "Tubulin"}] * 9 + [{"Actin"}]
    for mode, rare in (("none", 0.01), ("sqrt", None), ("equal", None)):
        w = np.asarray(dataset.organelle_factors([1.0] * 100, sets, mode))
        share = {o: w[[o in s for s in sets]].sum() / w.sum() for o in ("Nucleus", "Tubulin", "Actin")}
        if mode == "none":
            assert abs(share["Actin"] - rare) < 1e-9
        elif mode == "sqrt":
            assert 0.01 < share["Actin"] < share["Tubulin"] < share["Nucleus"]
        else:                                                         # each about as often as the commonest
            assert share["Actin"] > 0.3 and share["Tubulin"] > 0.3
    assert dataset.group_weights(["a", "a", "a", "a", "b"], "sqrt") == [0.5] * 4 + [1.0]
    samples = [SimpleNamespace(study=1, organelles=["Nucleus"], weight=1.0)] * 3 + \
              [SimpleNamespace(study=2, organelles=["Nucleus", "Actin"], weight=2.0)]
    w = dataset.balance_weights(samples, ["study"], "equal", ["Nucleus", "Actin"], "equal")
    assert w[:3] == [1 / 3] * 3 and w[3] > 2.0                        # study 2: its rule weight, then Actin's
    report = dataset.mix_report(w, [s.study for s in samples], [dataset.organelles_of(s, ["Nucleus", "Actin"])
                                                                for s in samples], ["Nucleus", "Actin"])
    assert "Nucleus 100.0%" in report and "2 studies" in report


def test_lmdb_rows_weighted_by_study_organelle_and_rules():
    # 3 fields of view of study 7 (one slice each), 1 of study 8 with 3 slices and tubulin, rule weight 2 on one
    fov = np.array([1, 2, 3, 4, 4, 4])
    samples = [SimpleNamespace(study=7, weight=1.0)] * 3 + [SimpleNamespace(study=8, weight=w) for w in (1.0, 1.0, 2.0)]
    sets = [{"Nucleus"}] * 3 + [{"Nucleus", "Tubulin"}] * 3
    cfg = SimpleNamespace(study_balance="none", organelle_balance="none", balance_by=["study"])
    rule_free = [SimpleNamespace(study=s.study, weight=1.0) for s in samples]
    assert patches.row_weights(rule_free, fov, sets, cfg) is None      # uniform fields of view: the old draws
    w = patches.row_weights(samples, fov, sets, cfg)
    assert np.allclose(w[:3], 1.0) and np.allclose(w[3:], np.array([1, 1, 2]) / 4 * (4 / 3))
    cfg.study_balance = "equal"
    w = patches.row_weights(rule_free, fov, sets, cfg)
    assert np.isclose(w[:3].sum(), w[3:].sum())                        # each study as often, a field once
    cfg.study_balance, cfg.organelle_balance = "none", "equal"
    w = patches.row_weights(rule_free, fov, sets, cfg)
    assert w[3:].sum() > w[:3].sum()                                   # the tubulin field of view gains

    index = toy_index()                                                # fields of view of 1, 2 and 7 slices
    index.weights = np.r_[3.0, 0.0, 1.0, np.zeros(7)]
    recs = np.concatenate(list(patches.PatchSampler(index, 8000, 0, 48, 64, 1)))
    assert set(recs[:, patches.ROW]) == {0, 2} and abs(np.mean(recs[:, patches.ROW] == 0) - 0.75) < 0.02
    index.weights = np.zeros(10)
    with pytest.raises(ValueError, match="weight is 0"):
        patches.PatchSampler(index, 1, 0, 48, 64, 1)


def test_the_sampler_with_augmentation():
    index, P = toy_index(), 48
    plain = np.concatenate(list(patches.PatchSampler(index, 300, 4, P, 64, 2)))
    same = np.concatenate(list(patches.PatchSampler(index, 300, 4, P, 64, 2, aug=A.Augment())))
    assert np.array_equal(plain, same) and (plain[:, patches.SIZE] == P).all() and not plain[:, patches.SEED].any()
    aug = A.Augment(p=0.5, scale=0.3, blur=1.0)
    recs = np.concatenate(list(patches.PatchSampler(index, 3000, 4, P, 64, 2, aug=aug)))
    Q = recs[:, patches.SIZE]
    H, W = index.shape[recs[:, patches.ROW]].T
    assert (Q <= np.minimum(64, np.minimum(H, W))).all() and Q.min() >= round(P * math.exp(-0.3))
    assert 0.3 < np.mean(Q != P) < 0.55                                # drawn with p (some capped back to P)
    assert (recs[:, patches.Y] >= 0).all() and (recs[:, patches.Y] + Q <= H).all()
    assert (recs[:, patches.X] >= 0).all() and (recs[:, patches.X] + Q <= W).all()
    assert (recs[:, patches.SEED] != 0).all()                          # a seed: params drawn with p in the reader
    index.augment[:] = False                                           # augment off: none of aug_* either
    off = np.concatenate(list(patches.PatchSampler(index, 300, 4, P, 64, 2, aug=aug)))
    assert (off[:, patches.SIZE] == P).all() and not off[:, patches.SEED].any()


def test_store_and_tiffs_give_the_same_augmented_patches(built):
    cfg, out = built
    index = index_of(cfg, out)
    aug = A.Augment(p=0.7, scale=0.3, blur=1.0, contrast=0.3, brightness=0.1, gamma=0.3, noise=0.03)
    lmdb = patches.LmdbPatches(index, out, 48, aug=aug)
    tiff = patches.TiffPatches(index, 48, aug=aug)
    zoomed = 0
    for rec in patches.PatchSampler(index, 25, 2, 48, 64, 3, aug=aug):
        x, y, m = lmdb[rec]
        x2, y2, m2 = tiff[rec]
        assert x.shape == (3, 1, 48, 48) and y.shape == (3, len(cfg.organelles), 48, 48)
        assert torch.equal(x, x2) and torch.equal(y, y2) and torch.equal(m, m2)
        assert 0 <= float(x.min()) and float(x.max()) <= 1 and 0 <= float(y.min()) and float(y.max()) <= 1
        zoomed += int((rec[:, patches.SIZE] != 48).sum())
        plain = rec.copy()
        plain[:, patches.SEED] = 0                                     # the same windows, input unaugmented
        x0, y0, _ = lmdb[plain]
        assert torch.equal(y0, y)                                      # the targets are never touched
    assert zoomed > 0


def test_elastic_warps_input_targets_and_masks_alike():
    rng = np.random.default_rng(0)
    a = rng.random((48, 48)).astype(np.float32)
    mask = (a > 0.5).astype(np.float32)
    aug = A.Augment(elastic_p=1.0, elastic_alpha=3.0, elastic_sigma=6.0)
    wa, wb, none, wm = A.elastic([a, np.stack([a, 1 - a]), None, mask], 5, aug, nearest=(False, False, False, True))
    assert none is None and wa.shape == a.shape and wb.shape == (2, 48, 48)
    assert np.allclose(wb[0], wa) and np.allclose(wb[1], 1 - wa, atol=1e-6)     # one field for every plane
    assert not np.allclose(wa, a)                                               # it moved
    assert set(np.unique(wm)) <= {0.0, 1.0}                                     # nearest neighbour: still a mask
    assert np.array_equal(A.elastic([a], 5, aug)[0], wa)                        # the seed decides


def test_elastic_draws_leave_the_other_draws_unchanged():
    base = A.Augment(p=0.5, blur=1.0, noise=0.1)
    with_elastic = A.Augment(p=0.5, blur=1.0, noise=0.1, elastic_p=0.5)
    hits = 0
    for s in range(400):
        p0, p1 = base.params(np.random.default_rng(s)), with_elastic.params(np.random.default_rng(s))
        assert {k: v for k, v in p1.items() if k != "elastic_seed"} == p0
        hits += "elastic_seed" in p1
    assert 140 < hits < 260
    a = np.full((4, 4), 0.3, np.float32)
    assert A.apply(a, {"elastic_seed": 1}) is a and A.apply(a, None) is a       # nothing input-only drawn
    index = toy_index()
    recs = np.concatenate(list(patches.PatchSampler(index, 200, 4, 48, 64, 2, aug=A.Augment(elastic_p=0.5))))
    assert (recs[:, patches.SEED] != 0).all() and (recs[:, patches.SIZE] == 48).all()
    assert "elastic with probability 0.5" in A.Augment(elastic_p=0.5).describe()


def test_elastic_in_the_store_and_tiff_readers(built):
    cfg, out = built
    index = index_of(cfg, out)
    aug = A.Augment(elastic_p=1.0, elastic_alpha=4.0, elastic_sigma=5.0)
    lmdb, tiff = patches.LmdbPatches(index, out, 48, aug=aug), patches.TiffPatches(index, 48, aug=aug)
    for rec in patches.PatchSampler(index, 10, 2, 48, 64, 3, aug=aug):
        x, y, m = lmdb[rec]
        x2, y2, _ = tiff[rec]
        assert torch.equal(x, x2) and torch.equal(y, y2)
        plain = rec.copy()
        plain[:, patches.SEED] = 0                                              # the same windows, not warped
        x0, y0, _ = lmdb[plain]
        assert not torch.equal(x0, x) and not torch.equal(y0, y)                # input and targets warped


# ============================================================================ runs
def test_runs_with_balance_and_augmentation(tmp_path, catalog_db):
    pytest.importorskip("skimage")
    from preprocessing import build_store
    from tests.test_pairs import make_cfg
    from tests.test_training import run
    store = tmp_path / "s.lmdb"
    build_store.build(make_cfg(tmp_path, catalog_db, train_tile=64, train_stride=64, patch_size=32, num_workers=0),
                      store, tile=32, log=quiet)
    robust = dict(organelles=list(C.ORGANELLES), study_balance="sqrt", organelle_balance="equal", aug_p=0.8,
                  aug_scale=0.3, aug_blur=1.0, aug_contrast=0.3, aug_brightness=0.1, aug_gamma=0.3, aug_noise=0.03,
                  dataset="S-BIAD1047", val_studies=[2], arch="unet")
    out = run(tmp_path, catalog_db, "rob_lmdb", data_backend="lmdb", lmdb_path=str(store), **robust)
    log = (out / "log.txt").read_text()
    assert "training mix (share of the draws)" in log and "organelle_balance equal" in log
    assert "zoom 0.74x-1.35x" in log and (out / "eval_best" / "metrics.json").exists()
    out = run(tmp_path, catalog_db, "rob_tiff", **robust)                                   # data_backend tiff
    log = (out / "log.txt").read_text()
    assert "training mix (share of the draws)" in log and "augmentation: flips/rotations on, each with" in log
    assert (out / "eval_best" / "metrics.json").exists()


def test_config_checks_and_search_ranges():
    with pytest.raises(SystemExit, match="refocus"):
        C.Config().replace(aug_scale=0.3, refocus_enabled=True, equivariant=True, z_mode="all")
    with pytest.raises(SystemExit, match="pixel_size out of"):
        C.Config().replace(aug_scale=0.3, meta_features=["pixel_size"])
    C.Config().replace(aug_scale=0.3, meta_features=["modality"], organelle_balance="sqrt")
    from training import search_space
    assert search_space.parse("aug_blur", "opt", "test").high == 2.0
    assert search_space.parse("organelle_balance", "opt", "test").choices == ("none", "sqrt", "equal")
