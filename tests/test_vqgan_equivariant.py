"""model/vqgan_equivariant.py: the D4-equivariant VQGAN generator. For all 8 elements g of D4, in float32:
the encoder, both quantizers (Q(rho(g) z) = rho(g) Q(z)) and the whole generator commute with g; the plain
VQGAN's error is printed next to it. Needs escnn."""
import argparse
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("escnn")

from training import config as C  # noqa: E402
from model import vqgan_equivariant as veq  # noqa: E402
from model.boost import has_escnn  # noqa: E402
from model.equivariant import escnn, gspace  # noqa: E402

TOL = 1e-4


def cfg_with(**over):
    ns = argparse.Namespace(**{f.name: None for f in C.fields()}, config=None, organelle=None)
    cfg = C.from_args(ns)
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


TINY = dict(arch="vqgan", equivariant=True, patch_size=33, vq_ch=8, vq_ch_mult=[1, 2, 4], vq_res_blocks=1,
            vq_z_channels=8, vq_code_dim=16, vq_codebook_size=32, vq_fsq_levels=[5, 4], vq_eq_fields=2,
            vq_quantizer="fsq", vq_lpips=0.0, vq_disc_start=1, ndf=8, organelles=["Nucleus", "Actin"], device="cpu")


def tiny_cfg(**over):
    return cfg_with(**{**TINY, **over})


def generator(n_out=2, **over):
    torch.manual_seed(0)
    return veq.EquivariantVQGANGenerator.from_config(tiny_cfg(**over), 1, n_out).eval()


GS = gspace("D4")
ELEMENTS = list(GS.testing_elements)


def regular(n):
    _, enn = escnn()
    return enn.FieldType(GS, n * [GS.regular_repr])


def trivial(n):
    _, enn = escnn()
    return enn.FieldType(GS, n * [GS.trivial_repr])


@pytest.mark.parametrize("tin,tout,k", [(regular(3), regular(4), 3), (trivial(2), regular(3), 3),
                                        (regular(3), trivial(4), 1)])
def test_repeated_field_initialization_matches_generalized_he(tin, tout, k):
    fields = veq.Fields("D4")
    _, enn = escnn()
    expected = enn.R2Conv(tin, tout, k, initialize=False)
    torch.manual_seed(81)
    with torch.no_grad():
        enn.init.generalized_he_init(expected.weights, expected.basisexpansion)
    torch.manual_seed(81)
    actual = fields.conv(tin, tout, k).m
    torch.testing.assert_close(actual.weights, expected.weights, rtol=2e-6, atol=1e-7)


def act(t, ftype, g):
    """g acting on a plain tensor of field type ftype: the pixels moved, each field's channels transformed."""
    _, enn = escnn()
    return enn.GeometricTensor(t, ftype).transform(g).tensor


def err(a, b):
    return (a - b).abs().max().item()


def test_d4_has_eight_elements_and_the_permutations_are_its_regular_representation():
    assert len(ELEMENTS) == 8
    perm = veq.regular_permutations(GS, 2)
    v = torch.randn(1, 16, 1, 1)
    for row, g in zip(perm, GS.fibergroup.elements):
        assert torch.equal(v[:, row], act(v, regular(2), g))       # rho(g) v = v[perm[g]], as escnn transforms it


@pytest.mark.parametrize("norm", ["group", "batch"])
def test_encoder_is_d4_equivariant(norm):
    G = generator(vq_norm=norm)
    x = torch.randn(2, 1, 33, 33)
    z = G.encoder(x)
    z_type = G.encoder.conv_out.m.out_type
    errors = [err(G.encoder(act(x, trivial(1), g)), act(z, z_type, g)) for g in ELEMENTS]
    print(f"\nencoder ({norm}), 33 px: max error per element " + " ".join(f"{e:.1e}" for e in errors))
    assert max(errors) < TOL


def _quantizers():
    yield "fsq", veq.FieldFSQ([5, 4, 3], 8), 3
    for l2, ema, est in ((True, 0.0, "rotation"), (False, 0.0, "ste"), (True, 0.99, "ste")):
        torch.manual_seed(1)
        yield f"orbit l2={l2} ema={ema} {est}", veq.OrbitVQ(16, 2, GS, 0.25, l2, ema, est), 2


@pytest.mark.parametrize("training", [False, True])
def test_quantizers_commute_with_the_group(training):
    torch.manual_seed(2)
    for name, q, fields in _quantizers():
        q.train(training)
        z = torch.randn(3, fields * 8, 5, 5)
        ref = copy.deepcopy(q)(z)[0]                     # a copy per call: EMA updates move the codebook
        errors = [err(copy.deepcopy(q)(act(z, regular(fields), g))[0], act(ref, regular(fields), g))
                  for g in ELEMENTS]
        print(f"\n{name} ({'train' if training else 'eval'}): max error {max(errors):.1e}")
        assert max(errors) < 1e-6, name


def test_orbit_codebook_maps_an_orbit_to_one_base_code_and_learns_through_the_permutation():
    torch.manual_seed(3)
    q = veq.OrbitVQ(16, 2, GS, l2_norm=True, estimator="rotation").train()
    z = torch.randn(2, 16, 4, 4, requires_grad=True)
    out, loss, stats = q(z)
    for g in ELEMENTS:                                    # the same base code, in the copy g moves it to
        moved = q(act(z.detach(), regular(2), g))[2]["indices"]
        assert torch.equal(moved // 8, act(stats["indices"][:, None].float(), trivial(1), g)[:, 0].long() // 8)
    (out.sum() + loss).backward()
    assert q.embedding.weight.grad.abs().sum() > 0 and z.grad.abs().sum() > 0
    assert 0 < stats["usage"] <= 1 and stats["perplexity"] >= 1


@pytest.mark.parametrize("quantizer", ["fsq", "vq"])
def test_generator_is_d4_equivariant(quantizer):
    G = generator(vq_quantizer=quantizer)
    x = torch.randn(2, 1, 33, 33)
    with torch.no_grad():
        y = G(x)
        errors = [err(G(act(x, trivial(1), g)), act(y, trivial(2), g)) for g in ELEMENTS]
        codes = G.encode(x)[0]
        c_type = G.quant_conv.m.out_type                  # codes switched by float rounding (see the module docstring)
        flips = [(G.encode(act(x, trivial(1), g))[0] - act(codes, c_type, g)).abs().gt(1e-4).float().mean().item()
                 for g in ELEMENTS]
    print(f"\nequivariant VQGAN ({quantizer}), 33 px: max error {max(errors):.1e}, codes switched {max(flips):.2%}")
    assert y.shape == (2, 2, 33, 33) and max(errors) < TOL


def test_the_plain_vqgan_is_not_equivariant():
    """For comparison: the same measure on the plain VQGAN (even size, its own; printed, and far above TOL)."""
    from model.vqgan import VQGANGenerator
    torch.manual_seed(0)
    cfg = tiny_cfg(equivariant=False, patch_size=32, vq_ch=16, vq_quantizer="fsq")
    G = VQGANGenerator.from_config(cfg, 1, 2).eval()
    x = torch.randn(2, 1, 32, 32)
    turn = lambda t, k, f: torch.rot90(torch.flip(t, (-1,)) if f else t, k, (-2, -1))
    with torch.no_grad():
        y = G(x)
        errors = [err(G(turn(x, k, f)), turn(y, k, f)) for f in (False, True) for k in range(4)]
    print(f"\nplain VQGAN, 32 px: errors " + " ".join(f"{e:.1e}" for e in errors))
    assert max(errors) > 100 * TOL


def test_export_is_plain_pytorch_and_predicts_the_same():
    for quantizer in ("fsq", "vq"):
        G = generator(vq_quantizer=quantizer, vq_norm="batch")
        x = torch.randn(2, 1, 33, 33)
        plain = G.export()
        assert has_escnn(G) and not has_escnn(plain)
        with torch.no_grad():
            assert torch.allclose(plain(x), G(x), atol=1e-5)
            traced = torch.jit.trace(plain, x)
            assert torch.allclose(traced(x), G(x), atol=1e-5)


def test_sized_to_the_plain_vqgan():
    """vq.eq_fields 0 matches the plain generator's parameter count within ±20%; 8 fields is its width."""
    cfg = cfg_with(arch="vqgan", equivariant=True, patch_size=257, vq_quantizer="fsq", vq_eq_fields=0,
                   organelles=["Nucleus", "Mitochondria", "Tubulin", "Actin"], device="cpu")
    plain = veq.plain_params(cfg, 1, 4)
    matched = veq.EquivariantVQGANGenerator.from_config(cfg, 1, 4)
    narrow = veq.EquivariantVQGANGenerator.from_config(cfg_with(**{**cfg.flat(), "vq_eq_fields": 8}), 1, 4)
    n_matched, n_narrow = (sum(p.numel() for p in g.parameters()) for g in (matched, narrow))
    print(f"\nplain VQGAN {plain / 1e6:.2f}M | equivariant, {matched.fields} fields (matched) {n_matched / 1e6:.2f}M "
          f"({n_matched / plain:.2f}x) | 8 fields {n_narrow / 1e6:.2f}M ({n_narrow / plain:.2f}x)")
    assert abs(n_matched / plain - 1) <= 0.2 and n_narrow < n_matched
    assert matched.report["g_baseline"] == plain and matched.report["exact_size"]


def test_training_steps_and_predictions():
    import model as model_mod
    torch.manual_seed(6)
    cfg = tiny_cfg()
    m = model_mod.build(cfg, torch.device("cpu"))
    assert type(m.G).__name__ == "EquivariantVQGANGenerator" and "D4-equivariant VQGAN" in m.generator_text()
    x, y = torch.rand(4, 1, 33, 33), torch.rand(4, 2, 33, 33)
    mask = torch.tensor([[1, 0], [1, 1], [0, 1], [1, 0]], dtype=torch.bool)
    out = m.train_step(x, y, mask)
    assert "loss_D" not in out and {"loss_rec", "vq_usage", "vq_perplexity"} <= set(out)
    m.end_epoch(0.5)
    out = m.train_step(x, y, mask)
    assert {"loss_D", "d_weight"} <= set(out) and all(np.isfinite(v) for v in out.values())
    assert 0 < out["d_weight"] <= 1e4
    pred = m.predict(x)
    assert pred.shape == (4, 2, 33, 33) and 0 <= pred.min() and pred.max() <= 1
    assert not has_escnn(m.inference_generator())        # predicted with the export
    with torch.no_grad():
        assert torch.allclose(pred, (m.G.eval()(x * 2 - 1) + 1) / 2, atol=1e-5)
    m2 = model_mod.build(cfg, torch.device("cpu"))
    m2.load_state_dict(m.state_dict())
    assert torch.allclose(m2.predict(x), pred, atol=1e-6)


def test_config_takes_odd_patches():
    cfg = tiny_cfg()
    assert cfg.replace(patch_size=257).patch_size == 257
    with pytest.raises(SystemExit, match="4 k \\+ 1"):
        cfg.replace(patch_size=256)
