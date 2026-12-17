"""Metadata conditioning (model.meta_features): the encoding, FiLM in both U-Nets, and whole runs that use it."""
import json
import sys

import numpy as np
import pytest
import yaml

from preprocessing import metadata as M
from preprocessing import pairs as P
from tests.test_pairs import make_cfg, quiet


class Item:
    def __init__(self, **kw):
        self.modality, self.pixel_size, self.immersion, self.meta = kw.get("modality"), kw.get("pixel_size"), \
            kw.get("immersion"), tuple(kw.get("meta", {}).items())


def test_encoding_of_numbers_names_and_unknowns():
    train = [Item(modality="BF", pixel_size=0.1, immersion="Oil", meta={"detector": "cam a"}),
             Item(modality="PC", pixel_size=0.2, immersion="oil ", meta={"detector": None}),
             Item(modality="BF", pixel_size=None, immersion="Air", meta={})]
    enc = M.MetaEncoder.fit(train, ["modality", "pixel_size", "immersion", "detector"])
    assert enc.names == ["modality", "pixel_size", "immersion", "detector"]
    assert enc.dim == (2 + 1) + 2 + (2 + 1) + (1 + 1)          # one-hot + unknown | z + unknown flag
    v = enc.encode(M.raw_of(train[0], enc.names))
    assert v[0] == 1 and v[2] == 0                                # BF, not unknown
    assert v[4] == 0 and abs(v[3]) > 0                            # pixel size known, standardised (log10)
    assert v[6] == 1                                              # "oil" (cleaned: case, spaces)
    unseen = enc.encode({"modality": "DIC", "pixel_size": None, "immersion": "water", "detector": "cam b"})
    assert unseen[2] == 1 and unseen[4] == 1 and unseen[7] == 1 and unseen[9] == 1   # all unknown
    np.testing.assert_array_equal(unseen, enc.missing)
    assert M.MetaEncoder(enc.to_dict()).encode({"modality": "PC"}).tolist() == enc.encode({"modality": "PC"}).tolist()
    assert enc.owner.tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 3, 3]
    with pytest.raises(ValueError, match="unknown metadata"):
        M.check_names(["pixel_size", "colour"])


def test_pairs_carry_the_catalogs_metadata(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, meta_features=["pixel_size", "objective_na", "microscope", "detector"])
    ps = P.find_pairs(cfg, quiet)
    raw = M.raw_of(ps[0], cfg.meta_features)
    assert raw["pixel_size"] > 0 and raw["objective_na"] == 1.4 and raw["microscope"].startswith("Scope")
    assert dict(ps[0].meta) == {"detector": None}                 # read from file_meta: the catalog has none
    n, cov = M.coverage(cfg.db_path, "S-BIAD1047")
    assert n > 0 and cov["pixel_size"][0] == 1.0 and cov["detector"][0] == 0.0


torch = pytest.importorskip("torch")


def test_film_starts_as_the_identity_and_then_conditions():
    from model.networks import UNetGenerator
    torch.manual_seed(0)
    film = UNetGenerator(1, 2, 5, 8, cond_dim=6).eval()
    plain = UNetGenerator(1, 2, 5, 8).eval()
    plain.load_state_dict({k: v for k, v in film.state_dict().items() if not k.startswith("film.")})
    x, cond = torch.rand(3, 1, 32, 32), torch.randn(3, 6)
    torch.testing.assert_close(film(x, cond), plain(x))         # a new network ignores the metadata
    torch.nn.init.normal_(film.film.mlp[-1].weight, std=0.5)
    a, b = film(x, cond), film(x, -cond)
    assert (a - b).abs().max() > 1e-3                             # trained, it doesn't
    with pytest.raises(ValueError, match="metadata are needed"):
        film(x)


def test_equivariant_film_keeps_the_network_equivariant_and_exports():
    pytest.importorskip("escnn")
    from model.equivariant import EquivariantUNet
    torch.manual_seed(0)
    G = EquivariantUNet(1, 5, 2, "D4", 3, dropout=False, cond_dim=4).eval()
    torch.nn.init.normal_(G.film.mlp[-1].weight, std=0.3)
    x, cond = torch.rand(2, 1, 33, 33), torch.randn(2, 4)
    with torch.no_grad():
        y = G(x, cond)
        for k in range(1, 4):
            torch.testing.assert_close(G(torch.rot90(x, k, (2, 3)), cond), torch.rot90(y, k, (2, 3)),
                                       atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(G.export().eval()(x, cond), y, atol=1e-4, rtol=1e-4)


def test_a_run_conditioned_on_metadata(tmp_path, catalog_db):
    pytest.importorskip("skimage")
    from tests.test_training import run
    out = run(tmp_path, catalog_db, "meta", dataset="S-BIAD1047", val_studies=[2], meta_drop=0.5,
              meta_features=["modality", "pixel_size", "objective_na", "immersion", "detector"])
    saved = yaml.safe_load((out / "config.yaml").read_text())["model"]
    assert [f["name"] for f in saved["meta_encoder"]["features"]] == saved["meta_features"]
    assert "metadata: the generator is conditioned on" in (out / "log.txt").read_text()
    assert json.loads((out / "eval_best" / "metrics.json").read_text())["model"]["n"] > 0
    assert json.loads((out / "summary.json").read_text())["meta_features"] == saved["meta_features"]

    from training import train
    argv, sys.argv = sys.argv, ["train", "--eval-only", str(out), "--checkpoint", "latest"]   # the saved encoder
    try:
        train.main()
    finally:
        sys.argv = argv
    assert (out / "eval_latest" / "metrics.json").exists()

    from inference import predict                                  # the metadata from the file's own OME-XML
    model, cfg, _ = predict.load_run(out)
    src = next(p for p in P.find_pairs(cfg, quiet) if p.input)
    (tmp_path / "pred").mkdir()
    raw = M.raw_from_file(src.input, cfg.meta_features, "BF")
    assert raw["modality"] == "BF" and raw["detector"] is None     # what the file has (the test files: no OME)
    written = predict.predict_file(model, cfg, src.input, tmp_path / "pred")
    assert written and written[0].exists()


def test_a_metadata_run_on_the_store(tmp_path, catalog_db):
    pytest.importorskip("skimage")
    from preprocessing import build_store
    from tests.test_training import run
    out_store = tmp_path / "s.lmdb"
    cfg = make_cfg(tmp_path, catalog_db, train_tile=64, train_stride=64, patch_size=32, num_workers=0)
    build_store.build(cfg, out_store, tile=32, log=quiet)
    out = run(tmp_path, catalog_db, "lmeta", dataset="S-BIAD1047", val_studies=[2], data_backend="lmdb",
              lmdb_path=str(out_store), meta_features=["pixel_size", "objective_mag"])
    assert (out / "eval_best" / "metrics.json").exists()
