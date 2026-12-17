"""The leaderboard's metrics and ranking: our official metrics equal the organisers' code (SSIM with their data range,
C_dist), the 14 columns, positions and Mean Position, and the command line."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")

from validation import fast_metrics, leaderboard, metrics  # noqa: E402


def organisers(organelle, img_gt, img_pred):
    """get_img_metrics of the organisers' 01_organisation/evaluation/metrics.py (codeberg FranceBioImaging/
    LightMyCellsChallenge, MIT), without its prints: the reference our metrics must equal."""
    from scipy.stats import pearsonr
    from skimage.metrics import structural_similarity as ssim
    from sklearn.metrics import mean_absolute_error
    from sklearn.metrics.pairwise import cosine_distances, euclidean_distances

    def percentile_normalization(image, pmin=2, pmax=99.8, axis=None):
        low_p = np.percentile(image, pmin, axis=axis, keepdims=True)
        high_p = np.percentile(image, pmax, axis=axis, keepdims=True)
        return image if low_p == high_p else (image - low_p) / (high_p - low_p)

    img_gt, img_pred = percentile_normalization(img_gt), percentile_normalization(img_pred)
    PCC, _ = pearsonr(img_gt.ravel(), img_pred.ravel())
    out = {"PCC": 0 if np.isnan(PCC) else PCC,
           "SSIM": ssim(img_gt, img_pred, data_range=np.maximum(img_pred.max() - img_pred.min(),
                                                                img_gt.max() - img_gt.min()))}
    if any(x in organelle for x in ["nucleus", "mitochondria"]):
        out["MAE"] = mean_absolute_error(img_gt, img_pred)
        out["E_dist"] = euclidean_distances(img_gt.ravel().reshape(1, -1), img_pred.ravel().reshape(1, -1))[0, 0]
        out["C_dist"] = np.abs(cosine_distances(img_gt.ravel().reshape(1, -1), img_pred.ravel().reshape(1, -1))[0, 0])
    return out


def blobs(shape, rng, n=12, width=4.0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    img = np.zeros(shape)
    for _ in range(n):
        cy, cx = rng.random(2) * shape
        img += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * width ** 2))
    return img / img.max()


CASES = ["structured", "mostly_empty_target", "dim_prediction"]


@pytest.mark.parametrize("case", CASES)
def test_official_metrics_equal_the_organisers_code(case):
    pytest.importorskip("sklearn")
    pytest.importorskip("scipy")
    rng = np.random.default_rng(CASES.index(case))
    shape = (96, 120)
    gt = (blobs(shape, rng) * 3000 + rng.normal(100, 5, shape)).clip(0).astype(np.uint16)
    pred = (blobs(shape, rng) * 0.8 + rng.normal(0, 0.02, shape)).astype(np.float32)
    if case == "mostly_empty_target":                     # p2..p99.8 a few counts apart: blows up to thousands
        gt = (rng.gamma(1.0, 3.0, shape) * (rng.random(shape) > 0.995)).astype(np.uint16) + 100
    if case == "dim_prediction":
        pred = (pred * 1e-3 + 0.5).astype(np.float32)
    ref = organisers("nucleus", gt, pred)
    ours = metrics.compute_official(pred, gt)
    fast = fast_metrics.compute_official(torch.from_numpy(pred), torch.from_numpy(gt.astype(np.float32)))
    for theirs, mine in (("SSIM", "ssim"), ("PCC", "pcc"), ("MAE", "mae"), ("E_dist", "ed"), ("C_dist", "cd")):
        tol = 1e-7 * max(1.0, abs(ref[theirs]))
        assert abs(ours[mine] - ref[theirs]) <= tol, (theirs, ours[mine], ref[theirs])
        assert abs(fast[mine] - ref[theirs]) <= tol, (theirs, fast[mine], ref[theirs])
    assert organisers("actin", gt, pred).keys() == {"PCC", "SSIM"}      # the distances: nucleus, mitochondria only


def test_the_data_range_matters():
    """The organisers' SSIM is not skimage's with data_range 1: our old number differs on the same images."""
    rng = np.random.default_rng(3)
    gt = (blobs((80, 80), rng) * 1000).astype(np.uint16)
    pred = blobs((80, 80), rng).astype(np.float32)
    a, b = metrics.lmc_normalize(pred), metrics.lmc_normalize(gt)
    assert metrics.official_range(a, b) > 1.0
    assert abs(metrics.ssim(a, b, data_range=None) - metrics.ssim(a, b, data_range=1.0)) > 1e-3
    assert metrics.compute_official(pred, gt)["ssim"] == pytest.approx(metrics.ssim(a, b, data_range=None))
    assert metrics.cosine_distance(np.zeros(5), np.ones(5)) == 1.0 and not metrics.HIGHER_IS_BETTER["cd"]


def result(values, n=10):
    """A metrics.json with by_organelle from {organelle: {metric: value}}."""
    return {"organelles": [o.capitalize() for o in values],
            "by_organelle": {o.capitalize(): {"n": n, **v} for o, v in values.items()}}


def test_columns_positions_and_mean_position():
    assert len(leaderboard.COLUMNS) == 14
    assert leaderboard.organelle_metrics("Nucleus") == ("ssim", "mae", "pcc", "ed", "cd")
    assert leaderboard.organelle_metrics("tubulin") == ("pcc", "ssim")
    assert leaderboard.organelle_metrics("Golgi") == ()
    full = {"nucleus": {"ssim": .6, "pcc": .5, "mae": 3.0, "ed": 900.0, "cd": .2},
            "mitochondria": {"ssim": .5, "pcc": .6, "mae": 2.0, "ed": 800.0, "cd": .3},
            "actin": {"ssim": .4, "pcc": .5}, "tubulin": {"ssim": .2, "pcc": .3}}
    cols = leaderboard.columns(result(full))
    assert list(cols)[:3] == ["nucleus.SSIM", "nucleus.MAE", "nucleus.PCC"] and cols["tubulin.SSIM"] == .2
    better = {o: {m: v + (.1 if metrics.HIGHER_IS_BETTER[m] else -.1) for m, v in d.items()} for o, d in full.items()}
    worse_mae = {o: dict(d) for o, d in better.items()}
    worse_mae["nucleus"]["mae"] = 9.0
    table = {"a": cols, "b": leaderboard.columns(result(better)), "c": leaderboard.columns(result(worse_mae))}
    pos, mean = leaderboard.positions(table)
    assert pos["b"]["nucleus.SSIM"] == 1 and pos["c"]["nucleus.SSIM"] == 1 and pos["a"]["nucleus.SSIM"] == 3
    assert pos["c"]["nucleus.MAE"] == 3 and pos["b"]["nucleus.MAE"] == 1      # lower is better for distances
    assert mean["b"] < mean["c"] < mean["a"]
    missing = leaderboard.columns(result({"nucleus": full["nucleus"]}))
    assert missing["actin.PCC"] is None
    _, mean2 = leaderboard.positions({"a": cols, "m": missing})
    assert mean2["m"] == 1.0                              # ranked only on the columns it has


def test_command_line_ranks_cv_folders(tmp_path, capsys):
    good = {"nucleus": {"ssim": .6, "pcc": .5, "mae": 3.0, "ed": 900.0, "cd": .2, "ssim_median": .6},
            "tubulin": {"ssim": .2, "pcc": .3}}
    bad = {o: {m: (v - .1 if metrics.HIGHER_IS_BETTER.get(m.replace("_median", ""), True) else v + .1)
               for m, v in d.items()} for o, d in good.items()}
    for cv, values, n in (("cv_good", good, 10), ("cv_bad", bad, 20)):      # cv_bad: other test images
        (tmp_path / cv / "eval_ensemble_unet").mkdir(parents=True)
        (tmp_path / cv / "eval_ensemble_unet" / "metrics.json").write_text(json.dumps({**result(values, n=n), "cohort_id": cv, "fold_ids": [0, 1, 2]}))
        for fold in range(3):
            run = tmp_path / cv / f"unet_fold{fold}"
            (run / "eval_best").mkdir(parents=True)
            (run / "summary.json").write_text(json.dumps({"arch": "unet", "boost_stage": 1, "fold": fold}))
            (run / "eval_best" / "metrics.json").write_text(json.dumps({**result(values, n=n), "cohort_id": cv, "fold_ids": [fold]}))
    items = leaderboard.entries(tmp_path / "cv_good")
    labels = [label for label, _ in items]
    assert labels == ["cv_good/eval_ensemble_unet", "cv_good/unet (mean of 3 folds)"]
    leaderboard.main([str(tmp_path / "cv_good"), str(tmp_path / "cv_bad" / "eval_ensemble_unet")])
    out = capsys.readouterr().out
    assert "Mean Position" in out and "nucleus.C_dist" in out
    assert "Mean Position unavailable" in out and "different numbers of images" in out
    leaderboard.main([str(tmp_path / "cv_good")])
    matched = capsys.readouterr().out
    assert "over 7 of 14 common columns" in matched and "unavailable" not in matched
