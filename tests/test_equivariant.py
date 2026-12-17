"""D4-equivariant pix2pix: equivariance of G, invariance of D, export, sizing, the baseline unchanged, overfitting."""
import argparse
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("escnn")

from model import equivariant as E  # noqa: E402
from model.networks import PatchDiscriminator, UNetGenerator  # noqa: E402
from model.pix2pix import Pix2Pix  # noqa: E402
from training import config as C  # noqa: E402
from validation.stitching import predict_padded  # noqa: E402

D4 = [(k, flip) for flip in (False, True) for k in range(4)]          # the 8 elements of D4


def act(t, k, flip):
    """The D4 element (rotation by k * 90°, then a horizontal flip) acting on images (..., H, W)."""
    t = torch.rot90(t, k, (-2, -1))
    return torch.flip(t, (-1,)) if flip else t


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def g_errors(G, size, elements=D4, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(2, 1, size, size)
    with torch.no_grad():
        y = G(x)
        return [rel(G(act(x, k, f)), act(y, k, f)) for k, f in elements]


def cfg_with(**over):
    ns = argparse.Namespace(**{f.name: None for f in C.fields()}, config=None, organelle=None)
    cfg = C.from_args(ns)
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


@pytest.mark.parametrize("size,depth", [(257, 8), (129, 7), (65, 6), (33, 5)])
def test_generator_is_d4_equivariant_at_exact_sizes(size, depth):
    G = E.EquivariantUNet(4, depth, 2, "D4", 3, dropout=True).eval()
    errors = g_errors(G, size)
    print(f"\nG, D4, {size} px, depth {depth}: relative errors " + " ".join(f"{e:.1e}" for e in errors))
    assert max(errors) < 1e-5


def test_c4_and_the_approximate_groups():
    c4 = E.EquivariantUNet(1, 6, 2, "C4", 3).eval()
    assert max(g_errors(c4, 65, [(k, False) for k in range(4)])) < 1e-5
    for group in ("C8", "D8"):                                        # 45° rotations: only approximate on a grid
        G = E.EquivariantUNet(1, 6, 2, group, 3).eval()
        errors = g_errors(G, 65, [(k, False) for k in range(4)] + ([(k, True) for k in range(4)] if group == "D8" else []))
        print(f"\n{group}, 65 px: errors on its 90° elements " + " ".join(f"{e:.1e}" for e in errors))
        assert max(errors) < 1e-5                                     # its 90° rotations (and flips) are exact
    c8 = E.EquivariantUNet(1, 6, 2, "C8", 3).eval()
    x = torch.randn(1, 1, 65, 65)
    gx = c8.gs.fibergroup.element(1)                                  # 45°: escnn's own rotation of the input
    from escnn import nn as enn
    with torch.no_grad():
        y = c8(x)
        moved = enn.GeometricTensor(x, c8.in_type).transform(gx).tensor
        out_moved = enn.GeometricTensor(y, c8.out_type).transform(gx).tensor
        e45 = rel(c8(moved), out_moved)
    print(f"C8, 65 px: relative error for the 45° rotation {e45:.2e} (interpolated on the pixel grid)")
    assert np.isfinite(e45)


def test_even_sizes_are_approximate():
    G = E.EquivariantUNet(1, 8, 2, "D4", 3).eval()
    exact, even = max(g_errors(G, 257)), max(g_errors(G, 256))
    print(f"\nG, D4, depth 8: max relative error {exact:.1e} at 257 px, {even:.1e} at 256 px (off-centre grids)")
    assert exact < 1e-5 and even > 10 * exact


def test_discriminator_mean_logit_is_invariant():
    D = E.EquivariantPatchD(6, 2, 3, "D4", 3).eval()
    torch.manual_seed(1)
    x = torch.randn(2, 6, 257, 257)
    with torch.no_grad():
        m = D(x).mean((1, 2, 3))
        errors = [((D(act(x, k, f)).mean((1, 2, 3)) - m).abs() / m.abs()).max().item() for k, f in D4]
    print("\nD, D4, 257 px: mean-logit relative errors " + " ".join(f"{e:.1e}" for e in errors))
    assert D(x).shape == (2, 1, 33, 33) and max(errors) < 1e-5


def test_export_matches_and_is_plain_torch():
    G = E.EquivariantUNet(4, 6, 2, "D4", 3).eval()
    plain = G.export()
    assert not any("escnn" in type(m).__module__ for m in plain.modules())
    x = torch.randn(2, 1, 65, 65)
    with torch.no_grad():
        assert torch.allclose(plain(x), G(x), atol=1e-6)


def test_whole_image_padding_keeps_exactness():
    cfg = cfg_with(equivariant=True, patch_size=65, train_tile=128, train_stride=128, eq_fields=2, eq_d_fields=2,
                   organelles=["Nucleus", "Actin"])
    model = Pix2Pix(cfg, torch.device("cpu"))
    x = np.random.default_rng(0).random((61, 75)).astype(np.float32)           # odd sizes: padded to 65 x 129
    y = predict_padded(model, x, 6)
    assert y.shape == (2, 61, 75)
    for k in range(4):
        moved = predict_padded(model, np.ascontiguousarray(np.rot90(x, k)), 6)
        assert np.allclose(moved, np.rot90(y, k, axes=(1, 2)), atol=1e-5)


def test_sized_to_the_baseline():
    cfg = cfg_with(equivariant=True, patch_size=257, organelles=list(C.ORGANELLES))
    g_base, d_base = E.baseline_counts(cfg, 4, 6)
    g_fields, g_count = E.fit_fields("G", g_base, "D4", 3, 8, 4)
    d_fields, d_count = E.fit_fields("D", d_base, "D4", 3, 8, 6)
    print(f"\nG: {g_fields} fields, {g_count / 1e6:.2f}M params (baseline {g_base / 1e6:.2f}M); "
          f"D: {d_fields} fields, {d_count / 1e6:.3f}M (baseline {d_base / 1e6:.3f}M)")
    assert abs(g_count / g_base - 1) < 0.1 and abs(d_count / d_base - 1) < 0.1


def test_with_the_flag_off_the_baseline_is_unchanged():
    """Same weights, same input: the same outputs as the code before this branch (tests/data, made from it)."""
    ref = torch.load(Path(__file__).parent / "data" / "baseline_forward.pt", weights_only=False)
    c = ref["config"]
    G = UNetGenerator(1, c["out"], depth=c["depth"], ngf=c["ngf"], norm="batch", dropout=True)
    D = PatchDiscriminator(c["d_in"], ndf=c["ndf"], n_layers=3, norm="batch")
    G.load_state_dict(ref["G"]); D.load_state_dict(ref["D"])
    G.eval(); D.eval()
    x = ref["x"]
    with torch.no_grad():
        y = G(x * 2 - 1)
        d = D(torch.cat([x * 2 - 1, y[:, :1], torch.zeros(2, 4, 32, 32)], 1))
    assert torch.allclose(y, ref["y"], atol=1e-6, rtol=0) and torch.allclose(d, ref["d"], atol=1e-6, rtol=0)
    model = Pix2Pix(cfg_with(organelles=list(C.ORGANELLES)), torch.device("cpu"))
    assert type(model.G) is UNetGenerator and type(model.D) is PatchDiscriminator and model.inference_generator() is model.G


def test_masked_training_step_and_exported_predictions():
    cfg = cfg_with(equivariant=True, patch_size=33, train_tile=64, train_stride=64, eq_fields=2, eq_d_fields=2,
                   organelles=list(C.ORGANELLES))
    model = Pix2Pix(cfg, torch.device("cpu"))
    assert model.D.in_type.size == 2 + 4
    x, y = torch.rand(4, 1, 33, 33), torch.rand(4, 4, 33, 33)
    mask = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0], [1, 0, 0, 1]], dtype=torch.float32)
    losses = model.train_step(x, y, mask)
    assert all(np.isfinite(v) for v in losses.values())
    first = model.inference_generator()
    assert model.inference_generator() is first                      # kept while the weights don't change
    model.train_step(x, y, mask)
    assert model.inference_generator() is not first                  # a step changes them: exported again
    with torch.no_grad():
        assert torch.allclose(model.predict(x), (model.G.eval()(x * 2 - 1) + 1) / 2, atol=1e-5)


def test_one_batch_overfit():
    torch.manual_seed(0)
    cfg = cfg_with(equivariant=True, patch_size=33, train_tile=64, train_stride=64, eq_fields=4, eq_d_fields=2,
                   dropout=False, lr=1e-3, organelles=["Nucleus", "Mitochondria"])
    model = Pix2Pix(cfg, torch.device("cpu"))
    x = torch.rand(4, 1, 33, 33)
    y = torch.stack([torch.nn.functional.avg_pool2d(x, 5, 1, 2)[:, 0], 1 - x[:, 0]], 1)   # two learnable targets
    mask = torch.tensor([[1, 1], [1, 0], [1, 1], [0, 1]], dtype=torch.float32)
    l1 = [model.train_step(x, y, mask)["loss_G_L1"] for _ in range(300)]
    print(f"\none-batch overfit: L1 x lambda {l1[0]:.1f} -> {np.mean(l1[-10:]):.1f}")
    assert np.mean(l1[-10:]) < 0.3 * l1[0]


def test_unet_arch_on_the_equivariant_networks():
    """model.arch unet with model.equivariant: the equivariant generator alone (no discriminator is built or sized),
    trained on the reconstruction loss, predicting with the exported generator and still exactly equivariant."""
    import model as model_mod
    from model.unet import UNet
    cfg = cfg_with(equivariant=True, arch="unet", patch_size=33, train_tile=64, train_stride=64, eq_fields=2,
                   organelles=["Nucleus", "Actin"], loss_l1=0.5, loss_ssim=0.5)
    model = model_mod.build(cfg, torch.device("cpu"))
    assert isinstance(model, UNet) and not hasattr(model, "D") and model.report["d_fields"] is None
    x, y = torch.rand(4, 1, 33, 33), torch.rand(4, 2, 33, 33)
    losses = model.train_step(x, y, torch.tensor([[1, 0], [1, 1], [0, 1], [1, 1]], dtype=torch.float32))
    assert set(losses) == {"loss_rec", "rec_l1", "rec_ssim"} and all(np.isfinite(v) for v in losses.values())
    with torch.no_grad():
        assert torch.allclose(model.predict(x), (model.G.eval()(x * 2 - 1) + 1) / 2, atol=1e-5)
    assert max(g_errors(model.G.eval(), 33)) < 1e-4


@pytest.mark.parametrize("arch", ["pix2pix", "unet"])
def test_a_checkpoint_resumes_into_a_new_model(arch):
    """A run resumed from checkpoints/latest.pt: the discriminator is only ever in training mode, where escnn keeps
    no expanded filters, while a new one has them (the cause of the failed resumes of 30 Nov); the generator was
    saved in eval mode, after validation. Both load, and the resumed model predicts exactly as the saved one."""
    from model import build
    cfg = cfg_with(organelles=["Nucleus", "Mitochondria"], patch_size=33, equivariant=True, eq_fields=2,
                   eq_d_fields=2, device="cpu", arch=arch)
    torch.manual_seed(0)
    model = build(cfg, torch.device("cpu"))
    x, y = torch.rand(2, 1, 33, 33), torch.rand(2, 2, 33, 33)
    model.train_step(x, y, torch.ones(2, 2))
    before = model.predict(x)                             # G in eval mode, D still in training mode
    state = model.state_dict()
    again = build(cfg, torch.device("cpu"))
    again.load_state_dict(state)
    assert torch.equal(again.predict(x), before)
    again.train_step(x, y, torch.ones(2, 2))              # and it trains on
    from model.base import load_module
    with pytest.raises(RuntimeError, match="unexpected keys"):
        load_module(again.G, {**state["G"], "nonsense.weight": torch.zeros(1)})
