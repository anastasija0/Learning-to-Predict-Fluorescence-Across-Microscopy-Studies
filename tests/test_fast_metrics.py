"""The torch metrics agree with metrics.py; whole-image validation picks best.pt and the run predicts new images."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")
pytest.importorskip("matplotlib")

from validation import fast_metrics, metrics  # noqa: E402
from tests.test_training import run  # noqa: E402


@pytest.mark.parametrize("shape", [(7, 9), (64, 80), (257, 300)])
def test_torch_metrics_agree_with_metrics_py(shape):
    rng = np.random.default_rng(shape[0])
    pred = rng.random(shape).astype(np.float32)
    raw = (rng.gamma(1.0, 50.0, shape) * (rng.random(shape) > 0.7)).astype(np.uint16)   # mostly empty: blows up
    ref = metrics.compute_official(pred, raw)
    got = fast_metrics.compute_official(torch.from_numpy(pred), torch.from_numpy(raw.astype(np.float32)))
    assert set(got) == set(ref)
    assert all(abs(got[k] - ref[k]) <= 1e-9 * max(1.0, abs(ref[k])) for k in ref), (got, ref)
    flat = np.full(shape, 7, np.uint16)                   # equal percentiles: scored as it is
    assert np.array_equal(fast_metrics.lmc_normalize(torch.from_numpy(flat.astype(np.float32))).numpy(),
                          metrics.lmc_normalize(flat))
    t = torch.from_numpy(pred.astype(np.float64))
    assert np.allclose([float(v) for v in fast_metrics.percentiles(t, (2, 50, 99.8))],
                       np.percentile(pred.astype(np.float64), [2, 50, 99.8]), rtol=0, atol=1e-15)


def test_ssim_pcc_composite():
    s = metrics.summarize([{"ssim": 0.5, "pcc": 0.9, "mae": 1.0}, {"ssim": 0.7, "pcc": 0.7, "mae": 2.0}])
    assert s["ssim_pcc"] == pytest.approx(0.7) and metrics.HIGHER_IS_BETTER["ssim_pcc"]
    assert "ssim_pcc" not in metrics.with_composite({"ssim": 0.5})


def test_whole_image_validation_picks_best_and_the_run_predicts(tmp_path, catalog_db, capsys):
    run_dir = run(tmp_path, catalog_db, "vw", dataset="S-BIAD1047", organelles=["Nucleus", "Mitochondria"],
                  val_whole=2, best_metric="ssim_pcc", epochs=2, epochs_decay=0)
    header = (run_dir / "metrics.csv").read_text().splitlines()[0].split(",")
    assert {"val_ssim_pcc", "val_whole_ssim", "val_whole_pcc", "val_whole_ssim_pcc", "val_whole_ed"} <= set(header)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["best_metric"] == "whole_ssim_pcc" and summary["selected_on"] == "whole images"
    best = torch.load(run_dir / "checkpoints" / "best.pt", weights_only=False)
    assert "whole_ssim_pcc" in best
    assert "validation on whole images: 2 images" in (run_dir / "log.txt").read_text()

    from inference import predict
    img = next(Path(catalog_db).parent.rglob("image_0_BF_z2.ome.tiff"))
    argv, sys.argv = sys.argv, ["predict", "--run", str(run_dir), "--input", str(img), "--out", str(tmp_path / "pred")]
    try:
        predict.main()
    finally:
        sys.argv = argv
    assert "done in" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "pred").iterdir())
