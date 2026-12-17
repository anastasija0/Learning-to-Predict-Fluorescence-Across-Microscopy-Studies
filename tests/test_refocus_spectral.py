"""Spectral refocus operator (refocus.operator: spectral): group law, unitarity, the physics it starts from,
D4 equivariance at odd and even sizes (Nyquist included), fixed physics, the whole model, overfitting, a run."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("escnn")
pytest.importorskip("torchmetrics")
pytest.importorskip("matplotlib")

from model import equivariant as E  # noqa: E402
from model.pix2pix import build_model  # noqa: E402
from model.refocus import PointwiseRefocus, SpectralRefocus  # noqa: E402
from training import config as C  # noqa: E402
from tests.test_refocus import TINY_EQ, act, cfg_with, fake_batch  # noqa: E402
from tests.test_training import run  # noqa: E402

SPECTRAL = {**TINY_EQ, "refocus_operator": "spectral"}
ALPHA0 = -math.pi * 0.55 / 1.33


def learned(R, scale=0.3, seed=0):
    """Give the operator's MLP correction non-zero weights (it starts at zero)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for fn in R.omega:
            for m in fn.mlp:
                if hasattr(m, "weight"):
                    m.weight.copy_(torch.randn(m.weight.shape, generator=g) * scale)
    return R


def regular(n_fields, size, batch=2, seed=0):
    from escnn import nn as enn
    gs = E.gspace("D4")
    ftype = enn.FieldType(gs, n_fields * [gs.regular_repr])
    g = torch.Generator().manual_seed(seed)
    return enn.GeometricTensor(torch.randn(batch, n_fields * 8, size, size, generator=g), ftype), gs, ftype


# ============================================================================ the operator
@pytest.mark.parametrize("size", [16, 17])
def test_group_law_unitarity_identity_without_padding(size):
    R = learned(SpectralRefocus([6], 8, 0.0, True, pad_frac=0.0, jitter=0.1))
    h, _, _ = regular(6, size)
    x, px = h.tensor, torch.tensor([0.1, 0.065])
    d1, d2 = torch.tensor([1.3, -2.1]), torch.tensor([0.4, 0.9])
    with torch.no_grad():
        two = R(R([x], d1, px), d2, px)[0]
        one = R([x], d1 + d2, px)[0]
        assert ((two - one).norm() / x.norm()) < 1e-6                               # R(δ2) R(δ1) = R(δ1 + δ2)
        assert ((R([x], torch.zeros(2), px)[0] - x).norm() / x.norm()) < 1e-6       # R(0) = 1
        y = R([x], d1, px)[0]
        assert torch.allclose(y.flatten(1).norm(dim=1), x.flatten(1).norm(dim=1), rtol=1e-5)   # Parseval


def test_it_starts_from_paraxial_fresnel_in_physical_units():
    """A complex plane wave a + ib = exp(2πi k x / N) at level l, pixel size p: its frequency is
    k / (N p 2^(l+1)) cycles/µm, and R(δ) must multiply it by exp(i δ α0 f²), α0 = −πλ/n."""
    R = SpectralRefocus([2, 2], 8, 0.0, True, pad_frac=0.0)
    N, k, px, delta = 16, 3, 0.1, 1.7
    xs = torch.arange(N, dtype=torch.float64)
    wave = torch.exp(2j * math.pi * k * xs / N)[None, :].expand(N, N)            # along x, constant in y
    feats = []
    for level in range(2):
        h = torch.zeros(1, 2 * 8, N, N)
        h[0, :8] = wave.real.float()                                              # field a (all 8 channels)
        h[0, 8:] = wave.imag.float()                                              # field b
        feats.append(h)
    with torch.no_grad():
        out = R(feats, torch.tensor([delta]), torch.tensor([px]))
    for level, h in enumerate(out):
        f = k / (N * px * 2 ** (level + 1))
        expected = wave * np.exp(1j * delta * ALPHA0 * f ** 2)
        got = torch.complex(h[0, 0].double(), h[0, 8].double())
        assert torch.allclose(got, expected, atol=1e-5)


def test_exact_form_and_evanescent_waves():
    R = SpectralRefocus([2], 8, 0.0, True, pad_frac=0.0, exact=True)
    f = torch.tensor([0.0, 0.2, 1.0, 2.0])
    with torch.no_grad():
        w, prop = R.omega[0](f, 1)
    k = 1.33 / 0.55
    assert torch.allclose(w[:, 0], 2 * math.pi * (torch.sqrt(k ** 2 - f ** 2) - k), atol=1e-5)
    assert abs(float(w[1, 0]) - ALPHA0 * 0.04) < 1e-3 * abs(ALPHA0)              # ≈ paraxial at low frequency
    assert bool(prop.all())
    # a plane wave above n/λ is removed: pixel 0.05 µm at level 0 -> f = k_idx / (N * 0.1)
    N, kk = 16, 5                                                                  # f = 5 / 1.6 = 3.1 > 2.42 cycles/µm
    xs = torch.arange(N, dtype=torch.float32)
    h = torch.zeros(1, 16, N, N)
    h[0, :8] = torch.cos(2 * math.pi * kk * xs / N)[None, :]
    with torch.no_grad():
        out = R([h], torch.tensor([1.0]), torch.tensor([0.05]))[0]
    assert out.abs().max() < 1e-5


@pytest.mark.parametrize("size", [16, 17, 32, 33])
@pytest.mark.parametrize("pad", [0.0, 0.125])
def test_operator_is_d4_equivariant_at_odd_and_even_sizes(size, pad):
    """A radial multiplier commutes with 90° rotations and flips on a square grid, Nyquist frequency included
    (even sizes), and so do the symmetric reflect padding and crop."""
    from escnn import nn as enn
    R = learned(SpectralRefocus([6], 8, 0.25, True, pad_frac=pad, jitter=0.1))
    h, gs, ftype = regular(6, size)
    delta, px = torch.tensor([1.3, -2.1]), torch.tensor([0.1, 0.065])
    with torch.no_grad():
        ref = R([h.tensor], delta, px)[0]
        err = max(float((R([h.transform(g).tensor], delta, px)[0] -
                         enn.GeometricTensor(ref, ftype).transform(g).tensor).norm() / ref.norm())
                  for g in gs.fibergroup.elements)
    print(f"\nspectral operator, {size} px, pad {pad}: max relative D4 error {err:.1e}")
    assert err < 1e-5


def test_fixed_physics_and_unknown_pixel_sizes():
    R = SpectralRefocus([4, 4], 8, 0.0, True, fixed=True)
    assert [n for n, _ in R.named_parameters()] == ["log_pixel"]                 # no α, no MLP to learn
    assert torch.allclose(R.omega[0].alpha, torch.full_like(R.omega[0].alpha, ALPHA0))
    h = [torch.randn(2, 32, 9, 9), torch.randn(2, 32, 5, 5)]
    d = torch.tensor([1.0, -1.0])
    with torch.no_grad():
        unknown = R(h, d, torch.tensor([float("nan"), 0.1]))
        given = R(h, d, torch.tensor([float(R.log_pixel.exp()), 0.1]))
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(unknown, given))  # NaN -> the learned pixel size


def test_per_level_functions_and_selection():
    shared = SpectralRefocus([4, 8, 16], 8, 0.25, True)
    per = SpectralRefocus([4, 8, 16], 8, 0.25, True, per_level=True)
    assert len(shared.omega) == 1 and shared.omega[0].alpha.numel() == max(p for _, p in shared.split)
    assert [fn.alpha.numel() for fn in per.omega] == [max(p, 1) for _, p in per.split]
    assert isinstance(build_model(cfg_with(**SPECTRAL, organelles=["Nucleus"]), torch.device("cpu")).G.R,
                      SpectralRefocus)
    assert isinstance(build_model(cfg_with(**TINY_EQ, organelles=["Nucleus"]), torch.device("cpu")).G.R,
                      PointwiseRefocus)                                            # pointwise still selectable
    with pytest.raises(SystemExit, match="need operator: spectral"):
        C.Config.from_flat({"refocus_enabled": True, "equivariant": True, "refocus_fixed_physics": True})


# ============================================================================ the whole model
@pytest.mark.parametrize("variant", [{}, {"refocus_spectral_exact": True}, {"refocus_fixed_physics": True}])
def test_whole_model_is_equivariant(variant):
    torch.manual_seed(0)
    G = build_model(cfg_with(**SPECTRAL, **variant, organelles=list(C.ORGANELLES)), torch.device("cpu")).G.eval()
    if G.R.omega[0].mlp is not None:
        learned(G.R)
    x, delta, px = torch.randn(2, 1, 33, 33), torch.tensor([0.8, -1.5]), torch.tensor([0.1, 0.065])

    def outputs(x):
        feats = G.encode(x)
        return (G.decode_fluo(G.R(feats, delta, px), x.shape[-2:]), G.decode_bf(G.R(feats, delta, px), x.shape[-2:]),
                G(x, pixel_size=px), G.focus(feats[-1]))

    with torch.no_grad():
        ref = outputs(x)
        errors = []
        for k, flip in [(k, f) for f in (False, True) for k in range(4)]:
            out = outputs(act(x, k, flip))
            errors.append([float((out[i] - act(ref[i], k, flip)).norm() / ref[i].norm()) for i in range(3)]
                          + [float((out[3] - ref[3]).abs().max() / ref[3].abs().max())])
        exported = float((G.export()(x, pixel_size=px) - ref[2]).abs().max())
    worst = np.max(errors, 0)
    print(f"\nspectral {variant or 'paraxial'}, 33 px: max relative errors D_fluo {worst[0]:.1e}, D_BF {worst[1]:.1e}, "
          f"prediction {worst[2]:.1e}, ẑ {worst[3]:.1e}; export {exported:.1e}")
    assert worst.max() < 1e-5 and exported < 1e-5


def test_one_batch_overfit():
    torch.manual_seed(0)
    cfg = cfg_with(**{**SPECTRAL, "eq_fields": 4}, organelles=["Nucleus", "Mitochondria"], dropout=False, lr=1e-3,
                   stage="pretrain_refocus")
    model = build_model(cfg, torch.device("cpu"))
    b = fake_batch(c=2)
    b["pixel_size"] = torch.tensor([0.1, float("nan")])
    x = b["x"]
    b["x2"] = torch.nn.functional.avg_pool2d(x.flatten(0, 1), 5, 1, 2).reshape(x.shape)
    first = model.train_batch(b)
    for _ in range(250):
        last = model.train_batch(b)
    print(f"\nspectral pretrain: refocus L1 {first['loss_refocus_L1']:.3f} -> {last['loss_refocus_L1']:.3f}")
    assert last["loss_refocus_L1"] < 0.5 * first["loss_refocus_L1"] and last["loss_focus"] < 0.2 * first["loss_focus"]


# ============================================================================ a whole run
def test_joint_run_and_prediction(tmp_path, catalog_db, capsys):
    from inference import predict
    run_dir = run(tmp_path, catalog_db, "rspec", **SPECTRAL, dataset="S-BIAD1047", organelles=["Nucleus"],
                  refocus_val_stacks=2, refocus_val_slices=3, eval_group_by=["study", "focus_band"], eval_pairs=4)
    assert (run_dir / "refocus" / "epoch_002_omega.png").exists() and (run_dir / "eval_best" / "metrics.json").exists()
    assert "refocus: L1" in (run_dir / "log.txt").read_text()
    img = next(Path(catalog_db).parent.rglob("image_0_BF_z2.ome.tiff"))
    argv, sys.argv = sys.argv, ["predict", "--run", str(run_dir), "--input", str(img), "--out", str(tmp_path / "p")]
    try:
        predict.main()
    finally:
        sys.argv = argv
    assert "refocusing (spectral)" in capsys.readouterr().out
    assert [p.name for p in (tmp_path / "p").iterdir()] == ["image_0_BF_z2_Nucleus.tiff"]
