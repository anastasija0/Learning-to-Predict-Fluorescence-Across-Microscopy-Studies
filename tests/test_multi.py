"""One model for several organelles: samples with partial labels, masked losses, per-organelle evaluation."""
import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")
pytest.importorskip("matplotlib")

from model.pix2pix import Pix2Pix  # noqa: E402
from preprocessing import dataset, pairs as P, tiles  # noqa: E402
from tests.conftest import MITO_FOVS  # noqa: E402
from tests.test_pairs import make_cfg, quiet  # noqa: E402
from tests.test_training import TINY, run  # noqa: E402
from validation.stitching import predict_image  # noqa: E402

BOTH = ["Nucleus", "Mitochondria"]


def test_samples_carry_the_targets_they_have(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, organelles=BOTH)
    samples = P.group_samples(P.find_pairs(cfg, quiet), BOTH)
    lmc1 = [s for s in samples if s.source == "S-BIAD1047"]
    assert len(lmc1) == 12 * 5                                          # one sample per input slice
    for s in lmc1:
        assert s.organelles == (("Nucleus", "Mitochondria") if s.set_no in MITO_FOVS else ("Nucleus",))
        assert s.input == s.pairs[0].input and s.key == s.pairs[0].key   # the input's attributes
    s = next(s for s in lmc1 if len(s.pairs) == 2)
    assert s.label == "hoechst+mitotracker red" and s.weight == 1.0
    assert len(P.near_focus([s], 0.0, quiet)[0].pairs) in (1, 2)       # a target too far out: only that one goes


def test_training_items_mask_the_missing_targets(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, organelles=BOTH, **TINY, cache_dir=str(tmp_path / "cache"))
    samples = P.group_samples(P.find_pairs(cfg, quiet), BOTH)
    index = tiles.build_tile_index(samples, cfg, quiet)
    samples = [s for s in tiles.keep_with_tiles(samples, index, cfg, quiet) if s.study in (1, 2)]
    ds = dataset.TrainPatches(samples, index, cfg)
    for i, s in enumerate(samples):
        x, y, m = ds[i]
        k = TINY["patches_per_image"]
        assert x.shape == (k, 1, 32, 32) and y.shape == (k, 2, 32, 32)
        assert m.tolist() == [1.0, 1.0 if s.set_no in MITO_FOVS else 0.0]
        if not m[1]:
            assert float(y[:, 1].abs().sum()) == 0.0                     # a missing target: zeros
    slow = dataset.TrainPatches(samples, index, make_cfg(tmp_path, catalog_db, organelles=BOTH, **TINY,
                                                         norm_from_catalog=False))
    torch.manual_seed(3)
    a = ds[0]
    torch.manual_seed(3)
    b = slow[0]
    assert all(torch.allclose(u, v, atol=1e-6) for u, v in zip(a, b))   # partial reads, several targets


def test_a_missing_target_changes_nothing(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, organelles=BOTH, **TINY)
    x = torch.rand(4, 1, 32, 32)
    y = torch.rand(4, 2, 32, 32)
    mask = torch.tensor([[1, 1], [1, 0], [1, 0], [1, 1]], dtype=torch.float32)
    garbage = y.clone()
    garbage[mask == 0] = 7.0                                            # what a missing channel holds can't matter
    losses = []
    for target in (y, garbage):
        torch.manual_seed(0)
        model = Pix2Pix(cfg, torch.device("cpu"))
        torch.manual_seed(1)
        losses.append(model.train_step(x, target, mask))
    assert losses[0] == losses[1]
    assert model.D.model[0].in_channels == 2 + 2                        # input, one target, which organelle
    assert model.predict(x).shape == (4, 2, 32, 32)
    assert predict_image(model, np.random.rand(70, 50).astype(np.float32), 32).shape == (2, 70, 50)


def test_one_organelle_is_plain_pix2pix(tmp_path, catalog_db):
    model = Pix2Pix(make_cfg(tmp_path, catalog_db, **TINY), torch.device("cpu"))
    assert model.n_out == 1 and model.D.model[0].in_channels == 2       # as before: older checkpoints load


def test_whole_run_with_two_organelles(tmp_path, catalog_db):
    out = run(tmp_path, catalog_db, "multi", "--dataset", "lmc1", "--organelles", "Nucleus", "Mitochondria",
              val_studies=[3], test_studies=[2])
    log = (out / "log.txt").read_text()
    assert "2 output channels (Nucleus, Mitochondria)" in log
    assert "WARNING: val has no Mitochondria target" in log             # study 3 has none
    metrics = json.loads((out / "eval_best" / "metrics.json").read_text())
    assert metrics["split"] == "test" and set(metrics["by_organelle"]) == set(BOTH)
    assert metrics["by_organelle"]["Mitochondria"]["n"] == 1             # test study 2: one fov, middle slice
    rows = list(csv.DictReader(open(out / "eval_best" / "per_image.csv")))
    assert {r["organelle"] for r in rows} == set(BOTH)
    header = next(csv.reader(open(out / "metrics.csv")))
    assert "val_ssim_nucleus" in header and "val_ssim" in header
    import tifffile
    saved = next((out / "eval_best" / "predictions").glob("*.tif"))
    assert tifffile.imread(saved).shape[0] == 2                         # one channel per organelle
