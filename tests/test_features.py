"""Feature-space metrics (validation/features.py) and the ViT encoder that loads pretrained checkpoints
(validation/vit.py)."""
import csv
import hashlib
import io
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from validation import features as FM  # noqa: E402
from validation import vit as V  # noqa: E402


def small_vit(seed=0, **kw):
    """A small ViT with every weight random (LayerNorms too), so a wrong mapping of any of them shows."""
    torch.manual_seed(seed)
    arch = dict(patch=8, in_chans=1, dim=64, depth=2, heads=1, hidden=128, grid=4)
    arch.update(kw)
    m = V.ViT(**arch).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * 0.2 + (1.0 if p.ndim == 1 and p.shape[0] == arch["dim"] else 0.0))
    return m


def forward(m, x):
    with torch.no_grad():
        return m(x)


# ============================================================================ the encoder and its checkpoints
def test_timm_layout_under_prefixes_with_an_mae_decoder(tmp_path):
    m = small_vit()
    state = {f"model.backbone.vit.{k}": v for k, v in m.state_dict().items()}
    state.update({"model.decoder_embed.weight": torch.zeros(4, 64), "model.mask_token": torch.zeros(1, 1, 64),
                  "model.backbone.vit.head.weight": torch.zeros(10, 64)})
    path = tmp_path / "lightning.ckpt"
    torch.save({"state_dict": state, "epoch": 3}, path)
    loaded, info = V.load_vit(str(path), heads=1)
    x = torch.rand(2, 1, 32, 32)
    (c1, t1), (c2, t2) = forward(m, x), forward(loaded, x)
    assert torch.allclose(c1, c2) and torch.allclose(t1, t2)
    assert info["arch"]["grid"] == 4 and info["arch"]["dim"] == 64 and info["arch"]["depth"] == 2
    assert {"model.decoder_embed.weight", "model.mask_token", "head.weight"} <= set(info["ignored"])
    assert not any(p.requires_grad for p in loaded.parameters()) and not loaded.training


def test_a_downloaded_zip_is_read_without_unpacking(tmp_path):
    import zipfile
    m = small_vit()
    torch.save({"state_dict": {f"backbone.vit.{k}": v for k, v in m.state_dict().items()}}, tmp_path / "pl.pth")
    with zipfile.ZipFile(tmp_path / "mae-small-sted.zip", "w") as z:          # as STED-FM's weights come
        z.write(tmp_path / "pl.pth", "mae-small-sted/pl_checkpoint-999.pth")
    loaded, _ = V.load_vit(str(tmp_path / "mae-small-sted.zip"), heads=1)
    x = torch.rand(1, 1, 32, 32)
    assert torch.allclose(forward(m, x)[1], forward(loaded, x)[1])
    assert V.checkpoint_in_zip(tmp_path / "pl.pth") is None                    # torch's own zip format


def test_heads_default_to_64_dimensions_each(tmp_path):
    m = small_vit(dim=128, hidden=256)
    torch.save(m.state_dict(), tmp_path / "w.pth")
    assert V.load_vit(str(tmp_path / "w.pth"))[1]["arch"]["heads"] == 2


def test_torchvision_layout_gives_torchvision_outputs(tmp_path):
    tv = pytest.importorskip("torchvision")
    torch.manual_seed(0)
    ref = tv.models.VisionTransformer(image_size=32, patch_size=8, num_layers=2, num_heads=2, hidden_dim=128,
                                      mlp_dim=256).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    torch.save({"model": ref.state_dict()}, tmp_path / "tv.pth")
    m, info = V.load_vit(str(tmp_path / "tv.pth"))
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        t = ref._process_input(x)
        t = ref.encoder(torch.cat([ref.class_token.expand(2, -1, -1), t], 1))
    cls, tok = forward(m, x)
    assert torch.allclose(cls, t[:, 0], atol=1e-5) and torch.allclose(tok.flatten(1, 2), t[:, 1:], atol=1e-5)
    assert info["arch"]["in_chans"] == 3 and any(k.startswith("heads") for k in info["ignored"])


def test_timm_gives_the_same_outputs(tmp_path):
    timm = pytest.importorskip("timm")
    ref = timm.create_model("vit_small_patch16_224", pretrained=False, in_chans=1, num_classes=0).eval()
    torch.save(ref.state_dict(), tmp_path / "timm.pth")
    m, _ = V.load_vit(str(tmp_path / "timm.pth"))
    x = torch.rand(2, 1, 224, 224)
    with torch.no_grad():
        want = ref.forward_features(x)
    cls, tok = forward(m, x)
    assert torch.allclose(cls, want[:, 0], atol=1e-4) and torch.allclose(tok.flatten(1, 2), want[:, 1:], atol=1e-4)


def test_other_sizes_interpolate_the_position_embedding():
    m = small_vit()
    cls, tok = forward(m, torch.rand(1, 1, 48, 24))                    # 6 x 3 patches from a 4 x 4 grid
    assert tok.shape == (1, 6, 3, 64) and torch.isfinite(tok).all()
    assert m.pool(cls, tok).shape == (1, 64) and m.pool(cls, tok, "cls").shape == (1, 64)


def test_unsupported_and_pickled_checkpoints_are_refused(tmp_path):
    state = small_vit().state_dict()
    torch.save({**state, "reg_token": torch.zeros(1, 4, 64)}, tmp_path / "reg.pth")
    with pytest.raises(SystemExit, match="not supported"):
        V.load_vit(str(tmp_path / "reg.pth"))
    torch.save({"state_dict": state, "hparams": SimpleNamespace(lr=1)}, tmp_path / "pickled.ckpt")
    with pytest.raises(SystemExit, match="--trust"):
        V.load_vit(str(tmp_path / "pickled.ckpt"))
    with pytest.raises(SystemExit, match="no ViT"):
        torch.save({"conv.weight": torch.zeros(3, 3)}, tmp_path / "cnn.pth")
        V.load_vit(str(tmp_path / "cnn.pth"))


def test_a_preset_is_downloaded_resumed_and_checked(tmp_path, monkeypatch):
    data = bytes(range(256)) * 40
    monkeypatch.setitem(V.PRESETS, "tiny", ("tiny.zip", len(data), hashlib.md5(data).hexdigest()))
    starts = []

    class Response(io.BytesIO):
        def __init__(self, start, stop, status):
            super().__init__(data[start:stop])
            self.status, self.drops = status, stop < len(data)

        def read(self, n=-1):
            chunk = super().read(n)
            if not chunk and self.drops:
                raise ConnectionResetError("the server dropped the connection")
            return chunk

    def urlopen(request, timeout):
        first = request.get_header("Range")
        start = int(first[len("bytes="):-1]) if first else 0
        starts.append(start)
        return Response(start, 3000 if len(starts) == 1 else len(data), 206 if first else 200)   # 1st one drops

    monkeypatch.setattr(V.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(V.time, "sleep", lambda _: None)
    path = V.fetch("tiny", tmp_path, log=FM.quiet)
    assert path == tmp_path / "tiny.zip" and path.read_bytes() == data and starts == [0, 3000]
    assert V.fetch("tiny", tmp_path, log=FM.quiet) == path and len(starts) == 2         # there: not again
    monkeypatch.setitem(V.PRESETS, "bad", ("bad.zip", len(data), "0" * 32))
    with pytest.raises(SystemExit, match="MD5"):
        V.fetch("bad", tmp_path, log=FM.quiet)
    assert not (tmp_path / "bad.zip").exists() and not list(tmp_path.glob("*.part"))


def test_a_preset_is_read_from_the_models_folder(tmp_path, monkeypatch):
    m = small_vit()
    buffer = io.BytesIO()
    torch.save({"state_dict": {f"backbone.vit.{k}": v for k, v in m.state_dict().items()}}, buffer)
    with zipfile.ZipFile(tmp_path / "mae-small-tiny.zip", "w") as z:
        z.writestr("baselines/mae-small_tiny/pl_checkpoint-999.pth", buffer.getvalue())
    size = (tmp_path / "mae-small-tiny.zip").stat().st_size
    monkeypatch.setitem(V.PRESETS, "tiny", ("mae-small-tiny.zip", size, V.md5_of(tmp_path / "mae-small-tiny.zip")))
    monkeypatch.setenv("LMC_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(V.urllib.request, "urlopen", lambda *a, **k: pytest.fail("downloaded again"))
    loaded, info = V.load_vit("tiny", heads=1)
    x = torch.rand(1, 1, 32, 32)
    assert torch.allclose(forward(m, x)[1], forward(loaded, x)[1])
    assert info["weights"] == "tiny" and info["file"] == str(tmp_path / "mae-small-tiny.zip")
    assert FM.encoder_tag("tiny") == "tiny" and FM.encoder_tag("data/models/stedfm_vits.pth") == "stedfm_vits"
    assert FM.encoder_tag("random:1") == "random1"


def test_random_control_is_a_seeded_vit_s():
    a, info = V.load_vit("random")
    b, _ = V.load_vit("random")
    assert info["arch"]["dim"] == 384 and info["arch"]["depth"] == 12 and info["arch"]["heads"] == 6
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


# ============================================================================ crops and statistics
def test_crops_cover_the_image():
    assert FM.starts(100, 32) == [0, 32, 64, 68] and FM.starts(96, 32) == [0, 32, 64] and FM.starts(32, 32) == [0]
    assert FM.crop_size((100, 300), 224, 16) == 96 and FM.crop_size((500, 600), 224, 16) == 224
    assert list(FM.spread(40, 16)) == sorted(set(FM.spread(40, 16))) and len(FM.spread(5, 16)) == 5


def test_frechet_distance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 6))
    assert FM.frechet(a, a) == pytest.approx(0, abs=1e-8)
    shift = np.arange(6.0)
    assert FM.frechet(a, a + shift) == pytest.approx((shift ** 2).sum(), rel=1e-6)   # equal covariances
    assert FM.frechet(a, 3 * a) > FM.frechet(a, 1.5 * a) > 0
    assert FM.frechet(a[:1], a) is None


def test_probe_holds_out_whole_studies():
    rng = np.random.default_rng(1)
    centres = {"Nucleus": rng.normal(size=8) * 3, "Mitochondria": rng.normal(size=8) * 3}
    kept = []
    for study in (1, 2, 3, 4):
        for o, c in centres.items():
            target = c + rng.normal(size=(10, 8))
            kept.append({"organelle": o, "study": study, "key": f"{study}/{o}", "target": target,
                         "pred": target + 0.1 * rng.normal(size=target.shape),     # looks like its organelle
                         "input": rng.normal(size=(10, 8))})                       # carries no organelle
    out = FM.probe(kept)
    assert out["classes"] == ["Nucleus", "Mitochondria"] and out["folds"] == 4 and out["folds_fitted"] == 4
    acc = out["balanced_accuracy"]
    assert acc["target"] > 0.95 and acc["prediction"] > 0.95 and acc["input"] < 0.8
    assert np.array(out["confusion"]["target"]).sum() == 4 * 2 * 10
    assert all(0 <= e["probe"] <= 1 and "probe_base" in e for e in kept)
    fold_of, k = FM.probe_folds([1, 1, 1, 2, 3, 3], k=2)        # the largest study alone, the two others together
    assert k == 2 and fold_of == {1: 0, 3: 1, 2: 1}
    assert "skipped" in FM.probe([e for e in kept if e["organelle"] == "Nucleus"])
    assert "skipped" in FM.probe([e for e in kept if e["study"] == 1])


# ============================================================================ the scorer
def cfg_for(**over):
    base = dict(fm_weights="", fm_pool="mean", fm_crop=32, fm_pixel_um=0.0, fm_mean=0.0, fm_std=1.0, fm_batch=8,
                fg_thresh=0.15, min_fg=0.02)
    return SimpleNamespace(**{**base, **over})


def blobs(rng, shape=(80, 72), n=8):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    out = np.zeros(shape)
    for _ in range(n):
        cy, cx = rng.integers(0, shape[0]), rng.integers(0, shape[1])
        out += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 30.0)
    return out


def test_scorer_identical_is_zero_and_the_scale_doesnt_matter(tmp_path):
    rng = np.random.default_rng(2)
    enc = (small_vit(), {"arch": small_vit().arch, "ignored": []})
    scorer = FM.FeatureScorer(cfg_for(), "cpu", FM.quiet, enc=enc)
    pair = SimpleNamespace(overrides=(), pixel_size=0.1)
    raw = (blobs(rng) * 3000 + rng.normal(100, 5, (80, 72))).clip(0)
    x = rng.random((80, 72))
    info = lambda k, o, s: {"key": k, "study": s, "modality": "BF", "z": 0, "organelle": o}
    scorer.add(info("a", "Nucleus", 1), pair, raw / 3000.0, raw, x)                      # the target itself
    scorer.add(info("b", "Nucleus", 2), pair, 7 + 0.5 * raw, raw, x)                     # an affine copy
    other = (blobs(rng, n=30) * 1000).clip(0)
    scorer.add(info("c", "Nucleus", 3), pair, other, raw, x)                             # something else
    a, b, c = scorer.rows
    assert a["fm_cd"] == pytest.approx(0, abs=1e-5) and a["fm_tcd"] == pytest.approx(0, abs=1e-5)
    assert b["fm_cd"] == pytest.approx(a["fm_cd"], abs=1e-5)
    assert c["fm_cd"] > 1e-3 and c["fm_tcd"] > 1e-3 and scorer.base_rows[0]["fm_cd"] > 1e-3
    assert a["crops"] >= 1 and len(scorer.kept[0]["target"]) == a["crops"] <= FM.KEEP
    summary = scorer.finish(tmp_path)
    assert summary["probe_balanced_accuracy"].startswith("needs two organelles")
    full = json.loads((tmp_path / "features_encoder.json").read_text())             # no fm_weights: 'encoder'
    assert full["by_organelle"]["Nucleus"]["n"] == 3 and full["by_organelle"]["Nucleus"]["fd"] is not None
    rows = list(csv.DictReader(open(tmp_path / "features_encoder_per_image.csv")))
    assert [r["key"] for r in rows] == ["a", "b", "c"] and {"fm_cd", "baseline_fm_tcd", "crops"} <= set(rows[0])
    npz = np.load(tmp_path / "features_encoder.npz")
    assert npz["pred"].shape == npz["target"].shape and npz["pred"].shape[1] == 64 and len(npz["key"]) == 3


def test_each_encoder_has_its_own_files_and_compare_lists_them(tmp_path):
    rng = np.random.default_rng(4)
    pair = SimpleNamespace(overrides=(), pixel_size=0.1)
    raw = (blobs(rng) * 3000).clip(0)
    for weights, seed in (("jump", 0), ("random", 1)):
        enc = (small_vit(seed), {"arch": small_vit().arch, "ignored": []})
        scorer = FM.FeatureScorer(cfg_for(fm_weights=weights), "cpu", FM.quiet, enc=enc)
        scorer.add({"key": "a", "study": 1, "modality": "BF", "organelle": "Nucleus"}, pair, raw * 0.5, raw,
                    rng.random(raw.shape))
        scorer.finish(tmp_path, report=False)
    assert set(FM.feature_files(tmp_path)) == {"jump", "random"}
    assert (tmp_path / "features_jump_per_image.csv").exists() and (tmp_path / "features_random.npz").exists()
    lines = []
    FM.compare([tmp_path], log=lines.append)
    assert sum(" jump " in f" {ln} " for ln in lines) == 1 and sum(" random " in f" {ln} " for ln in lines) == 1
    lines = []
    FM.compare([tmp_path], encoders=["jump"], log=lines.append)
    assert any(" jump " in f" {ln} " for ln in lines) and not any(" random " in f" {ln} " for ln in lines)


def test_resampling_and_small_images():
    rng = np.random.default_rng(3)
    enc = (small_vit(), {"arch": small_vit().arch, "ignored": []})
    pair = SimpleNamespace(overrides=(), pixel_size=0.1)
    raw = rng.random((40, 50)) * 1000 + 1000                    # foreground everywhere: every crop is kept
    crops = []
    for px in (0.0, 0.2):
        scorer = FM.FeatureScorer(cfg_for(fm_pixel_um=px, fm_crop=224), "cpu", FM.quiet, enc=enc)
        scorer.add({"key": "s", "study": 1, "organelle": "Nucleus"}, pair, raw, raw, raw)
        crops.append(scorer.rows[0]["crops"])
        assert scorer.rows[0]["fm_cd"] == pytest.approx(0, abs=1e-5)
    assert crops == [2, 4]          # native 40 x 50: crops of 40 at x 0, 10; at 0.2 µm 20 x 25: of 16 at 0/4 x 0/9
    scorer = FM.FeatureScorer(cfg_for(), "cpu", FM.quiet, enc=enc)
    tiny = rng.random((6, 6))
    scorer.add({"key": "t", "study": 1, "organelle": "Nucleus"}, pair, tiny, tiny, tiny)   # padded to one 8 px crop
    assert scorer.rows[0]["crops"] == 1


# ============================================================================ in a whole run
def test_a_run_scores_its_evaluation_in_the_features(tmp_path, catalog_db):
    pytest.importorskip("skimage")
    pytest.importorskip("matplotlib")
    from tests.test_training import run
    out = run(tmp_path, catalog_db, "features", "--dataset", "lmc1", arch="unet", fm_weights="random", fm_crop=32,
              val_studies=[2])
    ev = out / "eval_best"
    m = json.loads((ev / "metrics.json").read_text())
    assert m["features"]["encoder"] == "random" and m["features"]["model"]["fm_cd"] is not None
    rows = list(csv.DictReader(open(ev / "features_random_per_image.csv")))
    per_image = list(csv.DictReader(open(ev / "per_image.csv")))
    assert len(rows) == len(per_image) and [r["key"] for r in rows] == [r["key"] for r in per_image]
    assert all(0 <= float(r["fm_cd"]) <= 2 for r in rows)
    assert "organelle probe: skipped" in (out / "log.txt").read_text()
    # a trained run scored afterwards (validation.features --run), by two encoders from one prediction each: the
    # same images, the same values
    (ev / "features_random.json").unlink()
    summaries = FM.score_run(out, ["random", "random:1"], settings={"fm_crop": 32}, log=FM.quiet)
    assert [s["encoder"] for s in summaries] == ["random", "random:1"]
    again = list(csv.DictReader(open(ev / "features_random_per_image.csv")))
    assert [r["key"] for r in again] == [r["key"] for r in rows]
    assert all(abs(float(a["fm_cd"]) - float(b["fm_cd"])) < 1e-4 for a, b in zip(again, rows))
    assert set(FM.feature_files(ev)) == {"random", "random1"}
