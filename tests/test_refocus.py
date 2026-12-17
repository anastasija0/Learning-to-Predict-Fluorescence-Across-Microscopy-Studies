"""Refocusing model (refocus.enabled): the operator's group law, equivariance of the whole model, the triplet
sampler, overfitting in both stages, the Phase 1 model unchanged with refocus off, and a whole run."""
import argparse
import json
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
from model.pix2pix import Pix2Pix, build_model  # noqa: E402
from model.refocus import PointwiseRefocus, RefocusPix2Pix, split_fields  # noqa: E402
from preprocessing import pairs as P, tiles  # noqa: E402
from preprocessing.triplets import TripletPatches, pick_stacks, val_stacks  # noqa: E402
from training import config as C  # noqa: E402
from validation.evaluate import describe  # noqa: E402
from tests.test_pairs import make_cfg, quiet  # noqa: E402
from tests.test_training import run  # noqa: E402

D4 = [(k, flip) for flip in (False, True) for k in range(4)]
TINY_EQ = dict(equivariant=True, refocus_enabled=True, patch_size=33, train_tile=64, train_stride=64, eq_fields=2,
               eq_d_fields=2)


def act(t, k, flip):
    t = torch.rot90(t, k, (-2, -1))
    return torch.flip(t, (-1,)) if flip else t


def cfg_with(**over):
    ns = argparse.Namespace(**{f.name: None for f in C.fields()}, config=None, organelle=None)
    cfg = C.from_args(ns)
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def fake_batch(n=2, k=2, size=33, c=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, k, 1, size, size, generator=g)
    return {"x": x, "y": torch.rand(n, k, c, size, size, generator=g),
            "mask": torch.tensor([[1, 1, 0, 0], [1, 0, 0, 1]][:n])[:, :c].float(),
            "x2": torch.rand(n, k, 1, size, size, generator=g), "dz": torch.tensor([2.0, float("nan")][:n]),
            "dd": torch.tensor([-3.0, 1.0][:n]), "z_step": torch.tensor([0.3, float("nan")][:n]),
            "z_known": torch.tensor([True, False][:n]), "study": torch.tensor([1, 5][:n]),
            "modality": torch.tensor([0, 1][:n])}


# ============================================================================ the operator
def test_split_fields():
    assert split_fields(37, 0.25) == (11, 13) and split_fields(8, 0.25) == (2, 3) and split_fields(2, 0.25) == (2, 0)
    assert split_fields(10, 0.0) == (0, 5) and split_fields(9, 0.0) == (1, 4) and split_fields(6, 1.0) == (6, 0)


def test_group_law_identity_and_norms():
    torch.manual_seed(0)
    R = PointwiseRefocus([4, 8, 16, 16], 8, 0.25, 0.1, 3.0)
    feats = [torch.randn(3, f * 8, 6, 6) for f in R.fields]
    d1, d2 = torch.tensor([0.7, -1.2, 2.0]), torch.tensor([-0.3, 0.5, 1.1])
    for a, b in zip(R(R(feats, d1), d2), R(feats, d1 + d2)):
        assert torch.allclose(a, b, atol=1e-5)                          # R(δ2) R(δ1) = R(δ1 + δ2)
    for a, b in zip(R(feats, torch.zeros(3)), feats):
        assert torch.equal(a, b)                                         # R(0) = 1
    for a, b in zip(R(feats, d1), feats):
        assert torch.allclose(a.flatten(1).norm(dim=1), b.flatten(1).norm(dim=1), rtol=1e-5)   # norms kept
    # coarser levels start slower: ω init times 4^-level
    means = [float(w.detach().abs().mean()) * 4 ** level for level, w in enumerate(R.omega)]
    assert all(0.1 <= m <= 3.0 for m in means)


def test_only_the_bottleneck_turns_without_skip_rotation():
    R = PointwiseRefocus([4, 8, 8], 8, 0.25, 0.1, 3.0, rotate_skips=False)
    feats = [torch.randn(2, f * 8, 4, 4) for f in R.fields]
    out = R(feats, torch.tensor([1.0, -2.0]))
    assert torch.equal(out[0], feats[0]) and torch.equal(out[1], feats[1]) and not torch.equal(out[2], feats[2])


def test_pairing_whole_fields_commutes_with_the_group():
    """R(δ) rotates whole regular fields together: it commutes with D4 acting on the fields (escnn's action)."""
    from escnn import nn as enn
    gs = E.gspace("D4")
    R = PointwiseRefocus([6], 8, 0.0, 0.5, 2.0)
    ftype = enn.FieldType(gs, 6 * [gs.regular_repr])
    h = enn.GeometricTensor(torch.randn(2, 48, 7, 7), ftype)
    delta = torch.tensor([0.9, -1.4])
    for g in gs.fibergroup.elements:
        left = R([h.transform(g).tensor], delta)[0]
        right = enn.GeometricTensor(R([h.tensor], delta)[0], ftype).transform(g).tensor
        assert torch.allclose(left, right, atol=1e-5)


# ============================================================================ the whole model
def test_whole_model_is_equivariant_and_zhat_invariant():
    torch.manual_seed(0)
    cfg = cfg_with(**TINY_EQ, organelles=list(C.ORGANELLES))
    G = build_model(cfg, torch.device("cpu")).G.eval()
    x, delta = torch.randn(2, 1, 33, 33), torch.tensor([0.8, -1.5])

    def outputs(x):
        feats = G.encode(x)
        return (G.decode_fluo(G.R(feats, delta), x.shape[-2:]), G.decode_bf(G.R(feats, delta), x.shape[-2:]),
                G.focus(feats[-1]), G(x))

    with torch.no_grad():
        ref = outputs(x)
        errors = []
        for k, flip in D4:
            out = outputs(act(x, k, flip))
            errors.append([float((out[i] - act(ref[i], k, flip)).norm() / ref[i].norm()) for i in (0, 1, 3)]
                          + [float((out[2] - ref[2]).abs().max() / ref[2].abs().max())])
    worst = np.max(errors, 0)
    print(f"\nrefocus model, D4, 33 px: max relative errors D_fluo {worst[0]:.1e}, D_BF {worst[1]:.1e}, "
          f"prediction E->ẑ->R(−ẑ)->D_fluo {worst[2]:.1e}, ẑ {worst[3]:.1e}")
    assert worst.max() < 1e-5


def test_export_and_predict_use_the_refocus_path():
    torch.manual_seed(0)
    model = build_model(cfg_with(**TINY_EQ, organelles=["Nucleus", "Actin"]), torch.device("cpu"))
    assert isinstance(model, RefocusPix2Pix)
    x = torch.rand(3, 1, 33, 33)
    with torch.no_grad():
        G = model.G.eval()
        feats = G.encode(x * 2 - 1)
        by_hand = (G.decode_fluo(G.R(feats, -G.focus(feats[-1])), x.shape[-2:]) + 1) / 2
        assert torch.allclose(model.predict(x), by_hand.clamp(0, 1), atol=1e-5)          # exported
        assert not any("escnn" in type(m).__module__ for m in model.inference_generator().modules())


def test_modality_film_starts_as_the_identity_and_stays_equivariant():
    torch.manual_seed(0)
    plain = build_model(cfg_with(**TINY_EQ, organelles=["Nucleus"]), torch.device("cpu")).G.eval()
    torch.manual_seed(0)
    model = build_model(cfg_with(**TINY_EQ, organelles=["Nucleus"], refocus_modality_film=True), torch.device("cpu"))
    G = model.G.eval()
    x = torch.randn(2, 1, 33, 33)
    with torch.no_grad():
        assert torch.allclose(G(x, "PC"), plain(x), atol=1e-6)                         # γ = β = 0 at start
        G.film.embed.weight.normal_(0, 0.5)
        y = G(x, torch.tensor([1, 2]))
        for k, flip in D4:
            assert torch.allclose(G(act(x, k, flip), torch.tensor([1, 2])), act(y, k, flip), atol=1e-4)
        with model.using_input("DIC"):
            assert torch.allclose(model.predict((x + 1) / 2), model.predict((x + 1) / 2, modality="DIC"))
        with pytest.raises(ValueError, match="modality"):
            G(x)


@pytest.mark.parametrize("stage", ["pretrain_refocus", "joint"])
def test_one_batch_overfit(stage):
    torch.manual_seed(0)
    cfg = cfg_with(**{**TINY_EQ, "eq_fields": 4}, organelles=["Nucleus", "Mitochondria"], dropout=False, lr=1e-3,
                   stage=stage, refocus_teacher_forcing_steps=100)
    model = build_model(cfg, torch.device("cpu"))
    b = fake_batch(c=2)
    x = b["x"]
    b["x2"] = torch.nn.functional.avg_pool2d(x.flatten(0, 1), 5, 1, 2).reshape(x.shape)   # "another focus": blur
    b["y"] = torch.cat([1 - x, x ** 2], 2)
    fluo = [p.clone() for p in model.G.unet.up.parameters()]
    first = model.train_batch(b)
    for _ in range(250):
        last = model.train_batch(b)
    print(f"\n{stage}: refocus L1 {first['loss_refocus_L1']:.3f} -> {last['loss_refocus_L1']:.3f}, focus "
          f"{first['loss_focus']:.3f} -> {last['loss_focus']:.4f}"
          + (f", L1 x lambda {first['loss_G_L1']:.1f} -> {last['loss_G_L1']:.1f}" if stage == "joint" else ""))
    assert last["loss_refocus_L1"] < 0.5 * first["loss_refocus_L1"] and last["loss_focus"] < 0.2 * first["loss_focus"]
    unchanged = all(torch.equal(a, b) for a, b in zip(fluo, model.G.unet.up.parameters()))
    if stage == "joint":
        assert last["loss_G_L1"] < 0.5 * first["loss_G_L1"] and not unchanged
    else:
        assert unchanged and "loss_G_L1" not in last                      # pretraining leaves D_fluo alone


def test_with_refocus_off_the_phase1_model_is_unchanged():
    """The same weights and input give the outputs of the Phase 1 code (tests/data, made with it)."""
    ref = torch.load(Path(__file__).parent / "data" / "equivariant_forward.pt", weights_only=False)
    c = ref["config"]
    G = E.EquivariantUNet(c["n_out"], c["depth"], c["fields"], c["group"], c["kernel"], dropout=True)
    D = E.EquivariantPatchD(c["d_in"], c["d_fields"], c["d_layers"], c["group"], c["kernel"])
    # Phase-1 source caf39f8, evaluated with the original learned weights and frozen sampled bases.
    oracle = torch.load(Path(__file__).parent / "data" / "equivariant_phase1_basis.pt", weights_only=True)
    from model.base import load_module
    load_module(G, {**ref["G"], **oracle["G"]})
    load_module(D, {**ref["D"], **oracle["D"]})
    G.eval(); D.eval()
    x = ref["x"]
    with torch.no_grad():
        y = G(x)
        assert torch.allclose(y, oracle["y"], atol=1e-6, rtol=0)
        assert torch.allclose(G.export()(x), oracle["y_exported"], atol=1e-6, rtol=0)
        d = D(torch.cat([x, y[:, :1], torch.zeros(2, 4, 33, 33)], 1))
        assert torch.allclose(d, oracle["d"], atol=1e-6, rtol=0)
    model = build_model(cfg_with(equivariant=True, patch_size=33, train_tile=64, train_stride=64, eq_fields=2,
                                 eq_d_fields=2, organelles=list(C.ORGANELLES)), torch.device("cpu"))
    assert type(model) is Pix2Pix and type(model.G) is E.EquivariantUNet


def test_config_checks():
    with pytest.raises(SystemExit, match="needs model.equivariant"):
        C.Config.from_flat({"refocus_enabled": True})
    with pytest.raises(SystemExit, match="needs refocus.enabled"):
        C.Config.from_flat({"stage": "pretrain_refocus"})
    with pytest.raises(SystemExit, match="z_mode: all"):
        C.Config.from_flat({"refocus_enabled": True, "equivariant": True, "z_mode": "best"})


# ============================================================================ the data
def tiny_samples(tmp_path, catalog_db, **over):
    cfg = make_cfg(tmp_path, catalog_db, **TINY_EQ, organelles=["Nucleus", "Mitochondria"], num_workers=0,
                   cache_dir=str(tmp_path / "cache"), patches_per_image=2, **over)
    samples = P.group_samples(P.find_pairs(cfg, quiet), cfg.organelles)
    index = tiles.build_tile_index(samples, cfg, quiet)
    return cfg, tiles.keep_with_tiles(samples, index, cfg, quiet), index


def test_triplets_pair_slices_of_one_stack(tmp_path, catalog_db):
    cfg, samples, index = tiny_samples(tmp_path, catalog_db)
    ds = TripletPatches(samples, index, cfg)
    for i in range(len(samples)):
        torch.manual_seed(i)
        item = ds[i]
        s = samples[i]
        assert item["x"].shape == item["x2"].shape == (2, 1, 33, 33) and item["y"].shape == (2, 2, 33, 33)
        dd = int(item["dd"])
        partner = [t for t in samples if (t.study, t.set_no, t.modality) == (s.study, s.set_no, s.modality)
                   and t.z == s.z + dd]
        assert len(partner) == 1                                          # a slice of the same stack
        if dd == 0:
            assert torch.equal(item["x"], item["x2"])
        if s.study == 1:                                                  # z step 0.5 µm, BF best focus known
            assert math.isclose(float(item["z_step"]), 0.5) and bool(item["z_known"])
            assert float(item["dz"]) == s.z - s.input_best_z
        if s.study == 3:                                                  # z step 1.0: a placeholder
            assert math.isnan(float(item["z_step"]))
        if s.study in (2, 4):                                             # no (or only placeholder) best focus
            assert not bool(item["z_known"]) and math.isnan(float(item["dz"]))


def test_the_second_slice_gets_the_same_crops_and_transforms(tmp_path, catalog_db):
    """A partner slice that is the same file under another z must come out identical: same crops, same flips and
    rotations (the second call to TrainPatches replays the first one's random draws)."""
    import dataclasses
    cfg, samples, index = tiny_samples(tmp_path, catalog_db, refocus_p0=0.0)
    for s in [t for t in samples if t.study in (1, 2)][::5]:
        twin = P.Sample(tuple(dataclasses.replace(p, z=p.z + 10) for p in s.pairs))
        ds = TripletPatches([s, twin], index, cfg)
        for seed in range(3):
            torch.manual_seed(seed)
            item = ds[0]
            assert int(item["dd"]) == 10 and torch.equal(item["x"], item["x2"])


def test_p0_one_reuses_the_slice(tmp_path, catalog_db):
    cfg, samples, index = tiny_samples(tmp_path, catalog_db, refocus_p0=1.0)
    ds = TripletPatches(samples, index, cfg)
    for i in range(0, len(samples), 7):
        item = ds[i]
        assert int(item["dd"]) == 0 and torch.equal(item["x"], item["x2"])


def test_validation_stacks(tmp_path, catalog_db):
    cfg, samples, index = tiny_samples(tmp_path, catalog_db, refocus_val_stacks=2, refocus_val_slices=3)
    picked = pick_stacks(samples, 2, 3)
    stacks = {(s.study, s.set_no) for s in picked}
    assert len(stacks) == 2 and len(picked) == 6
    for s in picked:                                                      # the best focus is among the slices
        if s.input_best_z is not None:
            assert s.input_best_z in {t.z for t in picked if (t.study, t.set_no) == (s.study, s.set_no)}
    VS = val_stacks(samples, cfg, quiet)
    assert len(VS["X"]) == len(VS["group"]) == len(VS["dz"]) and VS["group"].max() >= 1


def test_focus_band(tmp_path, catalog_db):
    cfg, samples, _ = tiny_samples(tmp_path, catalog_db)
    s = next(s for s in samples if s.study == 1 and s.z == s.input_best_z + 2)
    info = describe(s.pairs[0], (1.0,))
    assert info["focus_offset"] == "1.000um" and info["focus_band"] == "<=1um"
    assert describe(s.pairs[0], (0.5,))["focus_band"] == "<=2 slices"   # a placeholder step: counted in slices
    s3 = next(s for s in samples if s.study == 3)                        # no best focus in the table
    assert describe(s3.pairs[0], (1.0,))["focus_band"] == "unknown"
    assert "focus_band" not in describe(s.pairs[0])                      # off by default: the baseline's columns


# ============================================================================ a whole run
def test_pretrain_then_joint_then_predict(tmp_path, catalog_db, capsys):
    common = dict(**TINY_EQ, dataset="S-BIAD1047", organelles=["Nucleus", "Mitochondria"], refocus_val_stacks=2,
                  refocus_val_slices=3,
                  eval_group_by=["study", "modality", "focus_band"], eval_z_mode="all", eval_pairs=6)
    pre = run(tmp_path, catalog_db, "rpre", stage="pretrain_refocus", **common)
    assert (pre / "checkpoints" / "latest.pt").exists() and not (pre / "eval_best").exists()
    assert sorted(p.name for p in (pre / "refocus").iterdir())[:3] == ["epoch_001_focus.png", "epoch_001_omega.png",
                                                                      "epoch_001_panel.png"]
    header = (pre / "metrics.csv").read_text().splitlines()[0].split(",")
    assert {"val_refocus_l1", "val_focus_mae", "omega_l0", "loss_refocus_L1"} <= set(header)
    joint = run(tmp_path, catalog_db, "rjoint", init_from=str(pre), refocus_teacher_forcing_steps=2, **common)
    log = (joint / "log.txt").read_text()
    assert "generator initialised from" in log
    result = json.loads((joint / "eval_best" / "metrics.json").read_text())
    assert result["by"]["focus_band"] and result["by_modality"]
    from inference import predict
    img = next(Path(catalog_db).parent.rglob("image_0_BF_z2.ome.tiff"))
    argv, sys.argv = sys.argv, ["predict", "--run", str(joint), "--input", str(img), "--out", str(tmp_path / "pred")]
    try:
        predict.main()
    finally:
        sys.argv = argv
    assert "refocusing (pointwise)" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "pred").iterdir()) == ["image_0_BF_z2_Mitochondria.tiff",
                                                                     "image_0_BF_z2_Nucleus.tiff"]


def test_refocus_uses_the_optimiser_schedule_and_reconstruction_loss_settings():
    """The refocusing model takes training.optimizer / weight_decay / lr_policy and model.loss_* like the baseline;
    in pretraining a plateau schedule and early stopping follow the refocus L1 (lower is better)."""
    from training.early_stop import EarlyStopping
    cfg = cfg_with(**TINY_EQ, organelles=["Nucleus", "Mitochondria"], optimizer="adamw", weight_decay=0.01,
                   lr_policy="plateau", loss_l1=0.5, loss_pcc=0.5, stage="pretrain_refocus")
    model = build_model(cfg, torch.device("cpu"))
    assert isinstance(model.opt_G, torch.optim.AdamW) and model.opt_G.param_groups[0]["weight_decay"] == 0.01
    assert not model.metric_higher() and model.sched[0].mode == "min"
    stop = EarlyStopping(cfg, higher=model.metric_higher())
    assert not stop.higher
    model.end_epoch(0.1)                                  # only G's schedule steps in pretraining
    cfg.stage = "joint"
    joint = build_model(cfg, torch.device("cpu"))
    assert joint.metric_higher() and joint.sched[0].mode == "max"
    losses = joint.train_batch(fake_batch(c=2))
    assert {"loss_rec", "rec_l1", "rec_pcc", "loss_D", "loss_refocus_L1"} <= set(losses)
    assert all(np.isfinite(v) for v in losses.values())
