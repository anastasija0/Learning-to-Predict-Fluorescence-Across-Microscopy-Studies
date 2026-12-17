"""model/vqgan.py, quantize.py, perceptual.py: the VQGAN translator, its quantizers and LPIPS. No escnn needed,
except for the last test (inference.bundle's helpers live with the equivariant tests)."""
import argparse

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training import config as C  # noqa: E402


def cfg_with(**over):
    ns = argparse.Namespace(**{f.name: None for f in C.fields()}, config=None, organelle=None)
    cfg = C.from_args(ns)
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


TINY = dict(arch="vqgan", equivariant=False, patch_size=32, vq_ch=8, vq_ch_mult=[1, 2], vq_res_blocks=1,
            vq_z_channels=8, vq_code_dim=4, vq_codebook_size=64, vq_lpips=0.0, vq_disc_start=1, ndf=8,
            organelles=["Nucleus", "Actin"], device="cpu")


def tiny_cfg(**over):
    return cfg_with(**{**TINY, **over})


# ---------------------------------------------------------------- quantizers
@pytest.mark.parametrize("estimator", ["ste", "rotation"])
@pytest.mark.parametrize("l2", [False, True])
def test_vq_forward_is_the_nearest_code_and_gradients_reach_both(estimator, l2):
    from model.quantize import VectorQuantizer
    torch.manual_seed(0)
    vq = VectorQuantizer(50, 6, beta=0.25, l2_norm=l2, estimator=estimator).train()
    z = torch.randn(2, 6, 5, 7, requires_grad=True)
    out, loss, stats = vq(z)
    codes = vq.codebook()
    want = codes[stats["indices"]].permute(0, 3, 1, 2)
    assert out.shape == z.shape and torch.allclose(out, want, atol=1e-6)
    feats = z.detach().permute(0, 2, 3, 1).reshape(-1, 6)
    feats = torch.nn.functional.normalize(feats, dim=1) if l2 else feats
    assert torch.equal(stats["indices"].flatten(), torch.cdist(feats, codes.detach()).argmin(1))
    assert loss > 0 and 0 < stats["usage"] <= 1 and 1 <= stats["perplexity"] <= 50
    ((out - 1) ** 2).sum().add(loss).backward()
    assert z.grad.abs().sum() > 0 and vq.embedding.weight.grad.abs().sum() > 0
    vq.eval()
    out_eval, loss_eval, _ = vq(z.detach())
    assert torch.allclose(out_eval, want, atol=1e-6) and float(loss_eval) == 0.0


def test_rotation_trick_moves_the_gradient_as_the_paper_says():
    """STE copies the gradient at q to e; the rotation trick rotates it with the rotation of e onto q and scales it
    by |q| / |e|: the angle between q and the gradient at q is the angle between e and the gradient at e."""
    from model.quantize import rotate_to
    torch.manual_seed(1)
    e = torch.randn(64, 8, requires_grad=True)
    q = torch.randn(64, 8)
    g = torch.randn(64, 8)
    out = rotate_to(e, q)
    assert torch.allclose(out, q, atol=1e-6)
    (out * g).sum().backward()
    cos = lambda a, b: (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
    assert torch.allclose(cos(e.detach(), e.grad), cos(q, g), atol=1e-5)
    assert torch.allclose(e.grad.norm(dim=1), g.norm(dim=1) * q.norm(dim=1) / e.detach().norm(dim=1), rtol=1e-5)
    e2 = e.detach().clone().requires_grad_(True)            # e = -q: no plane of rotation, still q forward
    assert torch.allclose(rotate_to(e2, -2 * e2.detach()), -2 * e2.detach(), atol=1e-5)


def test_the_nearest_code_over_chunks_of_the_codebook():
    from model.quantize import CHUNK, VectorQuantizer
    torch.manual_seed(2)
    k = 2 * CHUNK + 300
    vq = VectorQuantizer(k, 5)
    z, codes = torch.randn(4000, 5), torch.randn(k, 5)
    assert torch.equal(vq.nearest(z, codes), torch.cdist(z, codes).argmin(1))


def test_ema_codebook_moves_to_its_features_without_gradients():
    from model.quantize import VectorQuantizer
    torch.manual_seed(3)
    vq = VectorQuantizer(4, 2, ema=0.5).train()
    assert not vq.embedding.weight.requires_grad
    target = torch.tensor([3.0, -2.0])
    z = target.view(1, 2, 1, 1) + 0.01 * torch.randn(1, 2, 4, 4)       # 16 features near one point
    for _ in range(20):
        _, loss, stats = vq(z)
    used = stats["indices"].unique()
    assert len(used) == 1 and torch.allclose(vq.embedding.weight[used[0]], target, atol=0.05)
    assert loss < 0.25 * 0.01                                # the commitment term alone, features ~ their code


def test_fsq_rounds_to_its_grid():
    from model.quantize import FSQ
    torch.manual_seed(4)
    levels = [8, 5, 5, 3]
    fsq = FSQ(levels).train()
    z = (3 * torch.randn(2, 4, 6, 6)).requires_grad_(True)
    q, loss, stats = fsq(z)
    assert float(loss) == 0.0 and fsq.k == 600
    for i, L in enumerate(levels):
        values = (q[:, i] * (L // 2)).detach()
        assert torch.allclose(values, values.round(), atol=1e-5)
        assert values.unique().numel() <= L and values.min() >= -(L // 2) and values.max() <= (L - 1) // 2 + 0.01
    idx = stats["indices"]
    assert idx.min() >= 0 and idx.max() < fsq.k
    grid = torch.stack(torch.meshgrid(*[torch.arange(L) for L in levels], indexing="ij"), 0).reshape(4, -1).float()
    codes = (grid - torch.tensor([L // 2 for L in levels], dtype=torch.float32)[:, None]) / \
        torch.tensor([L // 2 for L in levels], dtype=torch.float32)[:, None]
    assert fsq.indices(codes.t()[:, :, None, None]).flatten().unique().numel() == fsq.k    # one index per code
    q.sum().backward()
    assert z.grad.abs().sum() > 0                           # straight-through rounding


# ---------------------------------------------------------------- generator
@pytest.mark.parametrize("over", [dict(), dict(quantizer="fsq", fsq_levels=(5, 5, 3)), dict(attention=False),
                                  dict(norm="batch"), dict(ema=0.99, l2_norm=False, estimator="ste")],
                         ids=["vq", "fsq", "no-attention", "batchnorm", "ema-ste"])
def test_generator_shapes_and_range(over):
    from model.vqgan import VQGANGenerator
    torch.manual_seed(5)
    kw = dict(in_ch=2, out_ch=3, ch=8, ch_mult=(1, 2, 2), res_blocks=1, z_channels=8, codebook_size=32, code_dim=4)
    G = VQGANGenerator(**{**kw, **over})
    assert G.factor == 4
    x = torch.rand(3, 2, 32, 48) * 2 - 1
    G.train()
    y, loss, stats = G.forward_train(x)
    assert y.shape == (3, 3, 32, 48) and y.abs().max() <= 1 and stats["indices"].shape == (3, 8, 12)
    G.eval()
    with torch.no_grad():
        assert torch.allclose(G(x), G.forward_train(x)[0], atol=1e-6)


# ---------------------------------------------------------------- the model
def test_training_steps_warm_up_then_add_the_adaptive_gan_term():
    import model as model_mod
    torch.manual_seed(6)
    cfg = tiny_cfg()
    m = model_mod.build(cfg, torch.device("cpu"))
    assert type(m).__name__ == "VQGAN" and m.d_in == 1 + 1 + 2      # input, one target, which of 2 organelles
    x = torch.rand(4, 1, 32, 32)
    y = torch.rand(4, 2, 32, 32)
    mask = torch.tensor([[1, 0], [1, 1], [0, 1], [1, 0]], dtype=torch.bool)
    before = [p.detach().clone() for p in m.G.parameters()]
    d_before = [p.detach().clone() for p in m.D.parameters()]
    out = m.train_step(x, y, mask)
    assert {"loss_rec", "loss_vq", "vq_usage", "vq_perplexity"} <= set(out) and "loss_D" not in out
    assert any(not torch.equal(a, b) for a, b in zip(before, m.G.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(d_before, m.D.parameters()))     # D waits for vq.disc_start
    m.end_epoch(0.5)
    out = m.train_step(x, y, mask)
    assert {"loss_D", "loss_G_GAN", "d_weight", "D_real", "D_fake"} <= set(out)
    assert np.isfinite(out["d_weight"]) and 0 < out["d_weight"] <= 1e4
    assert any(not torch.equal(a, b) for a, b in zip(d_before, m.D.parameters()))
    pred = m.predict(x, batch=3)
    assert pred.shape == (4, 2, 32, 32) and pred.min() >= 0 and pred.max() <= 1
    assert "VQGAN f = 2" in m.generator_text() and "PatchGAN" in m.describe()

    state = m.state_dict()                                  # resume: everything back, the epoch count included
    m2 = model_mod.build(cfg, torch.device("cpu"))
    m2.load_state_dict(state)
    assert m2.epoch == 1 and m2.gan_active()
    assert torch.allclose(m2.predict(x), pred, atol=1e-6)


def test_a_missing_target_changes_nothing():
    """The reconstruction and GAN terms see only the real targets: what a masked channel holds doesn't matter."""
    import model as model_mod
    cfg = tiny_cfg(vq_disc_start=0)
    x, y = torch.rand(2, 1, 32, 32), torch.rand(2, 2, 32, 32)
    mask = torch.tensor([[1, 0], [1, 0]], dtype=torch.bool)
    y2 = y.clone()
    y2[:, 1] = torch.rand(2, 32, 32)
    outs = []
    for target in (y, y2):
        torch.manual_seed(7)
        m = model_mod.build(cfg, torch.device("cpu"))
        torch.manual_seed(8)
        outs.append(m.train_step(x, target, mask))
    for k in ("loss_rec", "loss_vq", "loss_G_GAN", "loss_D"):
        assert outs[0][k] == pytest.approx(outs[1][k], abs=1e-6), k


def test_unconditional_discriminator_sees_the_target_alone():
    import model as model_mod
    m = model_mod.build(tiny_cfg(vq_disc_conditional=False, organelles=["Nucleus"], vq_disc_start=0),
                        torch.device("cpu"))
    assert m.d_in == 1 and m.D.model[0].in_channels == 1
    out = m.train_step(torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32))
    assert np.isfinite(out["loss_D"])


def test_config_refuses_what_the_vqgan_cannot_do():
    cfg = tiny_cfg()
    with pytest.raises(SystemExit, match="divisible by f = 4"):
        cfg.replace(vq_ch_mult=[1, 2, 4], patch_size=34)
    with pytest.raises(SystemExit, match="4 k \\+ 1"):             # equivariant: 2^m k + 1 (test_vqgan_equivariant.py)
        cfg.replace(equivariant=True, vq_ch_mult=[1, 2, 4], patch_size=32)
    for change, what in ((dict(eval_whole=True), "eval_whole"),
                         (dict(meta_features=["modality"]), "meta_features"), (dict(boost_stages=2), "boosting")):
        with pytest.raises(SystemExit, match=what):
            cfg.replace(**change)
    with pytest.raises(SystemExit, match="refocus.enabled needs model.arch: pix2pix"):
        cfg.replace(refocus_enabled=True)
    assert cfg.replace(vq_quantizer="fsq", vq_fsq_levels=[8, 5, 5, 5]).vq_fsq_levels == [8, 5, 5, 5]


# ---------------------------------------------------------------- LPIPS
def test_lpips_is_zero_for_equal_images_and_masked_like_the_rest():
    pytest.importorskip("torchvision")
    from model.perceptual import PerceptualLoss
    torch.manual_seed(9)
    loss = PerceptualLoss(torch.device("cpu"), pretrained=False)
    a = (torch.rand(2, 2, 32, 32) * 2 - 1).requires_grad_(True)
    b = torch.rand(2, 2, 32, 32) * 2 - 1
    assert float(loss(b, b)) == pytest.approx(0.0, abs=1e-6)
    mask = torch.tensor([[1, 0], [0, 1]], dtype=torch.bool)
    d = loss(a, b, mask)
    d.backward()
    assert d > 0 and a.grad[0, 0].abs().sum() > 0 and a.grad[0, 1].abs().sum() == 0
    b2 = b.clone()
    b2[0, 1] = 0.3                                          # a missing target: no change
    assert float(loss(a, b2, mask)) == pytest.approx(float(d), abs=1e-6)
    assert all(not p.requires_grad for p in loss.net.parameters())


def test_training_with_lpips(monkeypatch):
    pytest.importorskip("torchvision")
    import model as model_mod
    from model import perceptual
    real = perceptual.vgg_features
    monkeypatch.setattr(perceptual, "vgg_features", lambda pretrained=True: real(False))    # no download
    monkeypatch.setattr(perceptual, "lin_weights", lambda: {f"lin{i}.model.1.weight": torch.full((1, c, 1, 1), 0.1)
                                                             for i, c in enumerate(perceptual.CHANNELS)})
    m = model_mod.build(tiny_cfg(vq_lpips=1.0, vq_disc_start=0), torch.device("cpu"))
    out = m.train_step(torch.rand(2, 1, 32, 32), torch.rand(2, 2, 32, 32))
    assert out["loss_lpips"] > 0 and np.isfinite(out["d_weight"])


# ---------------------------------------------------------------- one file per CV
def test_a_cv_of_vqgans_packs_into_one_traced_file(tmp_path):
    """inference.bundle traces the VQGAN like the U-Nets: any batch, any size divisible by f, the same predictions
    as the Ensemble of its folds. A codebook larger than one chunk checks that the traced search loops over it."""
    from inference import bundle
    from model.base import Ensemble
    from tests.test_bundle import fake_cv
    over = {**TINY, "vq_codebook_size": 1100}
    over.pop("organelles"), over.pop("device")
    cv_dir, models = fake_cv(tmp_path, **over)
    bundle.main([str(cv_dir)])
    path = cv_dir / "ensemble_vqgan.pt"
    info = bundle.read_info(path)
    assert info["arch"] == "vqgan" and info["check"]["max_abs_diff"] < 1e-5 and info["any_size"]
    model, cfg, _ = bundle.load(path, "cpu")
    for shape in ((5, 1, 32, 32), (3, 1, 64, 48)):
        x = torch.rand(*shape)
        with torch.no_grad():
            want = Ensemble(models).predict(x, batch=2)
        got = model.predict(x, batch=3)
        assert got.shape == want.shape and float((got - want).abs().max()) < 1e-5
