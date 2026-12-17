"""inference.bundle: a CV's fold models as one TorchScript file that predicts exactly as their Ensemble does."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("escnn")

from tests.test_equivariant import cfg_with  # noqa: E402


def fake_cv(tmp_path, folds=2, **over):
    """A CV folder of `folds` untrained fold runs (each its own random weights), as training.cv leaves them:
    config.yaml, summary.json and checkpoints/best.pt (the generator in eval mode)."""
    import model as model_mod
    from training import config as config_mod
    cv_dir = tmp_path / "cv"
    models = []
    for k in range(folds):
        torch.manual_seed(k)
        cfg = cfg_with(**{"organelles": ["Nucleus", "Actin"], "device": "cpu", "split_folds": folds,
                          "split_fold": k, **over})
        m = model_mod.build(cfg, torch.device("cpu"))
        m.G.eval()
        run = cv_dir / f"{cfg.arch}_tiny_lmc2_fold{k}_20261206-000000"
        (run / "checkpoints").mkdir(parents=True)
        config_mod.save(cfg, run / "config.yaml")
        torch.save({"G": m.G.state_dict(), "epoch": 3 + k, "ssim_pcc": 0.5, "arch": cfg.arch},
                   run / "checkpoints" / "best.pt")
        (run / "summary.json").write_text(json.dumps({"arch": cfg.arch, "fold": k, "best_epoch": 3 + k,
                                                      "best_metric": "ssim_pcc", "best_value": 0.5}))
        models.append(m)
    return cv_dir, models


@pytest.mark.parametrize("over", [dict(equivariant=True, arch="unet", patch_size=33, eq_fields=2),
                                  dict(equivariant=False, arch="pix2pix", patch_size=32, ngf=8, ndf=8)],
                         ids=["equivariant-unet", "plain-pix2pix"])
def test_the_file_predicts_as_the_ensemble_of_its_folds(tmp_path, over):
    from inference import bundle
    from model.base import Ensemble
    from training.cv import fold_groups
    from validation.stitching import predict_image
    cv_dir, models = fake_cv(tmp_path, **over)
    groups = fold_groups(cv_dir)
    assert list(groups) == [over["arch"]] and len(groups[over["arch"]]) == 2
    bundle.main([str(cv_dir)])
    path = cv_dir / f"ensemble_{over['arch']}.pt"
    info = bundle.read_info(path)
    assert info["format"] == bundle.FORMAT and info["organelles"] == ["Nucleus", "Actin"]
    assert [f["fold"] for f in info["folds"]] == [0, 1] and [f["epoch"] for f in info["folds"]] == [3, 4]
    assert info["check"]["max_abs_diff"] < 1e-5 and info["patch_size"] == over["patch_size"]
    net = torch.jit.load(str(path))                     # plain PyTorch: no class of this repository needed
    assert net(torch.rand(1, 1, over["patch_size"], over["patch_size"])).shape[1] == 2

    model, cfg, _ = bundle.load(path, "cpu")
    assert cfg.organelles == ["Nucleus", "Actin"]
    P = over["patch_size"]
    x = torch.rand(5, 1, P, P)
    with torch.no_grad():
        want = Ensemble(models).predict(x, batch=2)
    got = model.predict(x, batch=3)
    assert got.shape == (5, 2, P, P) and float((got - want).abs().max()) < 1e-5
    image = np.random.default_rng(0).random((70, 90)).astype(np.float32)     # a whole image, in blended tiles
    with torch.no_grad():
        a = predict_image(Ensemble(models), image, P, None, 4, cfg.eval_window)
        b = predict_image(model, image, P, None, 4, cfg.eval_window)
    assert a.shape == b.shape == (2, 70, 90) and np.abs(a - b).max() < 1e-5


def test_runs_it_cannot_pack_and_groups_too_small(tmp_path):
    from types import SimpleNamespace

    from inference import bundle
    from training import config as config_mod
    cv_dir, _ = fake_cv(tmp_path, folds=2, equivariant=True, arch="unet", patch_size=33, eq_fields=2)
    run = sorted(p for p in cv_dir.iterdir() if p.is_dir())[0]
    assert bundle.unsupported(config_mod.load(run / "config.yaml")) is None
    assert "boosting" in bundle.unsupported(SimpleNamespace(boost_prev=str(run)))
    assert "refocusing" in bundle.unsupported(SimpleNamespace(refocus_enabled=True))
    assert "metadata" in bundle.unsupported(SimpleNamespace(meta_features=["modality"]))
    with pytest.raises(SystemExit, match="no group with 3"):
        bundle.main([str(cv_dir), "--min-folds", "3"])
    bundle.main([str(cv_dir), "--out", str(tmp_path / "x.pt")])
    assert [f["fold"] for f in bundle.read_info(tmp_path / "x.pt")["folds"]] == [0, 1]
