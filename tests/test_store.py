"""The tiled LMDB store (data_backend: lmdb): keys, tiles, building and resuming, patches identical to the TIFFs',
the sampler (the same patches with 0, 2 and 8 workers), the tools, a training run, and pairs of slices for the
refocusing model (the same items as the TIFFs give, what triplets.where says about them, a refocusing run)."""
import json
import os
import pickle
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lmdb")
pytest.importorskip("zstandard")

import tifffile  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from preprocessing import bench_loader, build_store, check_store, patches  # noqa: E402
from preprocessing import pairs as P  # noqa: E402
from preprocessing import store as S  # noqa: E402
from preprocessing.images import normalize, percentiles, read_2d  # noqa: E402
from preprocessing.tiles import train_tiles  # noqa: E402
from scraping.extract.stats import histogram_stats  # noqa: E402
from tests.test_pairs import make_cfg, quiet  # noqa: E402
from training import config as C  # noqa: E402

PATCHES = dict(train_tile=64, train_stride=64, patch_size=48, patches_per_image=3)


def lmc1_cfg(tmp_path, catalog_db, **over):
    return make_cfg(tmp_path, catalog_db, **{"organelles": list(C.ORGANELLES), "num_workers": 0, **PATCHES, **over})


@pytest.fixture(scope="module")
def built(tmp_path_factory, catalog_db):
    """(cfg, store path) of an LMC1 store with 32 px tiles (images of 96-160 px: patches span 2-3 tiles a side)."""
    tmp = tmp_path_factory.mktemp("store")
    out = tmp / "lmc1.lmdb"
    cfg = lmc1_cfg(tmp, catalog_db, lmdb_path=str(out))
    build_store.build(cfg, out, tile=32, log=quiet)
    return cfg, out


def store_samples(cfg, store):
    return patches.in_store(P.group_samples(P.find_pairs(cfg, quiet), cfg.organelles), store)


def index_of(cfg, out, log=quiet):
    store = S.TileStore(out)
    samples = store_samples(cfg, store)
    index = patches.patch_index(samples, patches.grid_index(samples, store, cfg), cfg, store, log)
    store.close()
    return index


# ============================================================================ keys and tiles
def test_keys_sort_in_numeric_order():
    """Byte order of the keys = numeric order of (fov_id, channel, morton): each image's tiles are contiguous."""
    fovs, channels, sides = [0, 1, 255, 256, 65535, 65536, 2 ** 24, 2 ** 32 - 1], [0, 1, 3, 16, 17, 255], [0, 1, 2,
                                                                                                         127, 128, 255]
    tuples = [(f, c, i, j) for f in fovs for c in channels for i in sides for j in sides]
    rng = np.random.default_rng(0)
    rng.shuffle(tuples)
    keys = [S.tile_key(*t) for t in tuples]
    assert all(len(k) == 7 for k in keys)
    assert sorted(keys) == [S.tile_key(*t) for t in sorted(tuples, key=lambda t: (t[0], t[1], S.morton(t[2], t[3])))]
    assert [S.unpack_key(k) for k in keys] == tuples
    images = [S.unpack_key(k)[:2] for k in sorted(keys)]
    runs = [images[0]] + [b for a, b in zip(images, images[1:]) if a != b]
    assert len(runs) == len(set(runs))                                                # each image one run of keys
    for bad in [(2 ** 32, 0, 0, 0), (0, 256, 0, 0), (0, 0, 256, 0), (0, 0, 0, -1)]:
        with pytest.raises(ValueError):
            S.tile_key(*bad)


def test_morton_round_trips():
    codes = {S.morton(i, j): (i, j) for i in range(256) for j in range(256)}
    assert sorted(codes) == list(range(2 ** 16))                                      # a bijection onto uint16
    assert all(S.unmorton(m) == ij for m, ij in codes.items())
    for i, j in [(0, 0), (6, 10), (254, 254)]:                                        # 2 x 2 blocks: 4 codes in a row
        block = sorted(S.morton(i + di, j + dj) for di in (0, 1) for dj in (0, 1))
        assert block == list(range(block[0], block[0] + 4)) and block[0] % 4 == 0


def test_tiles_are_lossless():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 2 ** 16, (77, 130), dtype=np.uint16)
    img[0, 0], img[-1, -1] = 0, 65535
    T = 32
    ni, nj = S.tile_grid(*img.shape, T)
    back = np.zeros((ni * T, nj * T), np.uint16)
    for i, j, tile in S.split_tiles(img, T):
        back[i * T:(i + 1) * T, j * T:(j + 1) * T] = S.decode_tile(S.encode_tile(tile), T)
    assert np.array_equal(back[:77, :130], img) and not back[77:].any() and not back[:, 130:].any()   # padded: zeros
    with pytest.raises(TypeError):
        S.encode_tile(img.astype(np.float32))


# ============================================================================ building
def test_build_resumes_and_keeps_ids(tmp_path, catalog_db):
    cfg = lmc1_cfg(tmp_path, catalog_db, num_workers=2)                               # the worker pool
    out = tmp_path / "s.lmdb"
    assert build_store.build(cfg, out, tile=32, limit=4, log=quiet) == 4
    store = S.TileStore(out)
    first = store.fov_ids()
    assert {store.meta(i).study for i in store.complete()} == {1, 2, 3, 4}           # --limit: spread over studies
    store.close()
    assert build_store.build(cfg, out, log=quiet) == 8                                 # the rest, its own settings
    assert build_store.build(cfg, out, log=quiet) == 0
    import lmdb
    env = lmdb.open(str(out), max_dbs=4)                                               # a field of view cut short
    with env.begin(write=True) as txn:
        assert txn.delete(S.id_bytes(first["S-BIAD1047/Study_2/image_3_PC"]), db=env.open_db(b"meta", txn=txn))
    env.close()
    assert build_store.build(cfg, out, log=quiet) == 1
    store = S.TileStore(out)
    ids = store.fov_ids()
    assert len(ids) == 12 and len(store.complete()) == 12 and {k: ids[k] for k in first} == first
    assert sorted(ids.values()) == list(range(12)) and store.info.tile == 32 and store.info.percentiles == [1.0, 99.8]
    store.close()
    with pytest.raises(SystemExit, match="other settings"):
        build_store.build(cfg, out, tile=64, log=quiet)


def test_meta_and_images(built):
    cfg, out = built
    store = S.TileStore(out)
    ids = store.fov_ids()
    meta = store.meta(ids["S-BIAD1047/Study_1/image_0_BF"])
    assert (meta.height, meta.width, meta.tile, meta.dtype, meta.modality) == (128, 128, 32, "uint16", "BF")
    assert meta.z_planes == [0, 1, 2, 3, 4] and meta.organelles == ["Nucleus", "Mitochondria"]
    assert sorted(meta.channels) == [0, 1, 16, 17, 18, 19, 20] and meta.magnification == 60.0
    for fid in store.complete():
        m = store.meta(fid)
        for ch, c in m.channels.items():
            img = read_2d(c.path)
            assert np.array_equal(store.read(fid, [ch], 0, 0, m.height, m.width)[0], img)   # whole image, exact
            stats = histogram_stats(img.ravel())                                       # as the catalog's
            assert (c.percentiles["1"], c.percentiles["99.8"]) == (stats["p1"], stats["p99_8"])
            assert np.allclose([c.percentiles["1"], c.percentiles["99.8"]], percentiles(img, 1.0, 99.8))
    with pytest.raises(ValueError, match="outside"):
        store.read(ids["S-BIAD1047/Study_1/image_0_BF"], [16], 100, 0, 48, 48)
    store.close()


def test_lmc2_targets_are_the_best_focus_slices(tmp_path, catalog_db):
    cfg = lmc1_cfg(tmp_path, catalog_db, dataset="LMC_2026")
    out = tmp_path / "lmc2.lmdb"
    assert build_store.build(cfg, out, tile=32, log=quiet) == 6
    store = S.TileStore(out)
    ids = store.fov_ids()
    for p in P.find_pairs(cfg, quiet):
        meta = store.meta(ids[S.fov_name(p)])
        assert meta.channels[S.TARGET_CHANNELS[p.organelle]].file == p.target_id   # the slice training uses
    store.close()


def test_stops_at_an_image_that_is_not_uint16(tmp_path, catalog_db):
    data = tmp_path / "data" / "Study_1"
    data.mkdir(parents=True)
    tifffile.imwrite(data / "image_0_BF_z0.ome.tiff", np.ones((64, 64), np.uint16))
    tifffile.imwrite(data / "image_0_Nucleus.ome.tiff", np.ones((64, 64), np.float32))
    cfg = lmc1_cfg(tmp_path, catalog_db, index="folder", data_root=[str(tmp_path / "data")])
    with pytest.raises(SystemExit, match="is float32, not uint16"):
        build_store.build(cfg, tmp_path / "f.lmdb", log=quiet)


def test_histogram_percentiles_are_numpys():
    """Exactly np.percentile (linear, float64) and the catalog's numbers, for any image."""
    rng = np.random.default_rng(3)
    images = [rng.integers(0, 2 ** 16, (61, 47), dtype=np.uint16), rng.normal(5000, 300, (128, 96)).astype(np.uint16),
              np.zeros((8, 8), np.uint16), np.full((5, 7), 65535, np.uint16), np.array([[3, 9]], np.uint16),
              np.array([[7]], np.uint16), rng.choice([10, 20000], (33, 33)).astype(np.uint16)]
    qs = [0.0, 1.0, 2.0, 25.0, 50.0, 99.0, 99.8, 100.0]
    for a in images:
        got = build_store.image_percentiles(a, qs)
        assert [got[S.q_key(q)] for q in qs] == [float(v) for v in np.percentile(a.astype(np.float64), qs)]
        stats = histogram_stats(a.ravel())
        assert [got["1"], got["2"], got["50"], got["99"], got["99.8"]] == [stats[k] for k in
                                                                            ("p1", "p2", "p50", "p99", "p99_8")]


def store_contents(out):
    import lmdb
    env = lmdb.open(str(out), max_dbs=4, readonly=True, lock=False)
    try:
        with env.begin() as txn:
            return {name: dict(txn.cursor(db=env.open_db(name.encode(), txn=txn))) for name in ("tiles", "meta")}
    finally:
        env.close()


def test_the_same_store_from_workers_and_one_process_and_the_catalogs_percentiles(tmp_path, catalog_db):
    """Results come in any order from the workers: the store is the same, byte for byte. Percentiles taken from the
    catalog are the ones computed from the images."""
    cfg = lmc1_cfg(tmp_path, catalog_db)
    known = build_store.catalog_percentiles(cfg, [1.0, 99.8])
    assert len(known) == 75 and all(shape in {(128, 128), (128, 160), (96, 96)} for _, shape in known.values())
    build_store.build(cfg, tmp_path / "one.lmdb", tile=32, workers=0, recompute=True, log=quiet)
    build_store.build(cfg, tmp_path / "pool.lmdb", tile=32, workers=2, log=quiet)
    one, pool = store_contents(tmp_path / "one.lmdb"), store_contents(tmp_path / "pool.lmdb")
    assert len(one["tiles"]) > 1000 and one["tiles"] == pool["tiles"]
    assert {k: S.FovMeta.model_validate_json(v) for k, v in one["meta"].items()} == \
        {k: S.FovMeta.model_validate_json(v) for k, v in pool["meta"].items()}
    path = next(iter(S.FovMeta.model_validate_json(next(iter(one["meta"].values()))).channels.values())).path
    job = ("f", 0, 16, path, "id", [1.0, 99.8], 32, 3)
    fake = {"1": -1.0, "99.8": -2.0}
    assert build_store.encode_image((*job, (fake, (128, 128))))[1]["percentiles"] == fake      # the catalog's
    assert build_store.encode_image((*job, (fake, (64, 64))))[1]["percentiles"] != fake        # another shape


def test_an_image_of_another_shape_is_taken_out(tmp_path, catalog_db):
    data = tmp_path / "data" / "Study_1"
    data.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name, shape in [("BF_z0", (64, 64)), ("BF_z1", (64, 64)), ("Nucleus", (64, 64)), ("Mitochondria", (32, 64))]:
        tifffile.imwrite(data / f"image_0_{name}.ome.tiff", rng.integers(0, 4000, shape, dtype=np.uint16))
    cfg = lmc1_cfg(tmp_path, catalog_db, index="folder", data_root=[str(tmp_path / "data")])
    out = tmp_path / "s.lmdb"
    assert build_store.build(cfg, out, tile=32, workers=2, log=quiet) == 1
    meta = S.FovMeta.model_validate_json(next(iter(store_contents(out)["meta"].values())))
    assert meta.organelles == ["Nucleus"] and (meta.height, meta.width) == (64, 64)
    assert "shape (32, 64)" in meta.skipped[S.TARGET_CHANNELS["Mitochondria"]]
    assert {S.unpack_key(k)[1] for k in store_contents(out)["tiles"]} == {0, 16, 17}      # its tiles are gone


def test_a_full_store_says_so(tmp_path, catalog_db):
    cfg = lmc1_cfg(tmp_path, catalog_db)
    with pytest.raises(SystemExit, match="writing the store failed: MapFullError.*disk or quota full"):
        build_store.build(cfg, tmp_path / "small.lmdb", tile=32, map_size=256 * 1024, workers=0, log=quiet)
    assert 1 <= build_store.cpus() <= (os.cpu_count() or 1) and build_store.default_workers() >= 1


# ============================================================================ reading patches
def test_1000_patches_identical_to_the_tiffs(built):
    cfg, out = built
    store = S.TileStore(out)
    samples = store_samples(cfg, store)
    assert check_store.compare(cfg, store, samples, n=1000, log=quiet) == 0           # raw uint16, bit for bit
    assert check_store.percentiles_vs_catalog(cfg, store, samples, log=quiet) == 0    # the catalog's percentiles
    store.close()


def test_normalised_as_the_tiff_loader(built):
    """Without augmentation, an item is the TIFF loader's crop normalised with the catalog's percentiles."""
    cfg, out = built
    cfg = C.Config.from_flat({**cfg.flat(), "augment": False})
    index = index_of(cfg, out)
    lmdb, tiff = patches.LmdbPatches(index, out, 48), patches.TiffPatches(index, 48)
    sampler = patches.PatchSampler(index, 20, 3, 48, 64, 3)
    by_key = {s.key: s for s in P.group_samples(P.find_pairs(cfg, quiet), cfg.organelles)}
    for rec in sampler:
        x, y, m = lmdb[rec]
        x2, y2, m2 = tiff[rec]
        assert torch.equal(x, x2) and torch.equal(y, y2) and torch.equal(m, m2)
        s = by_key[index.keys[rec[0, 0]]]
        for n, (yy, xx) in enumerate(rec[:, [3, 4]]):
            want = normalize(read_2d(s.input)[yy:yy + 48, xx:xx + 48], *s.pairs[0].input_range)
            assert np.array_equal(x[n, 0].numpy(), want)
            for j, o in enumerate(cfg.organelles):
                p = next((p for p in s.pairs if p.organelle == o), None)
                assert bool(m[j]) == (p is not None)
                if p is not None:
                    assert np.array_equal(y[n, j].numpy(), normalize(read_2d(p.target)[yy:yy + 48, xx:xx + 48],
                                                                     *p.target_range))


def test_input_background_patches_are_crops_of_the_whole_divided_input(built, tmp_path):
    """input_background: an item's input is the crop of what evaluation and inference compute from the whole image
    (images.load_input), from the store and from the TIFFs alike; the targets are unchanged. The backgrounds are
    computed once: a second index reads them from the cache."""
    from preprocessing.images import load_input
    cfg, out = built
    cfg = C.Config.from_flat({**cfg.flat(), "augment": False, "input_background": "poly", "input_background_grid": 4,
                              "cache_dir": str(tmp_path / "cache")})
    logged = []
    index = index_of(cfg, out, logged.append)
    assert index.bg is not None and index.bg.shape == (len(index), 7)
    assert any("input background: reading" in m for m in logged)
    plain = index_of(C.Config.from_flat({**cfg.flat(), "input_background": "none"}), out)
    assert plain.bg is None and np.array_equal(plain.ranges[:, 1:], index.ranges[:, 1:])   # targets: unchanged
    assert not np.array_equal(plain.ranges[:, 0], index.ranges[:, 0])                     # the divided inputs'
    logged.clear()
    again = index_of(cfg, out, logged.append)
    assert not any("reading" in m for m in logged)
    assert np.array_equal(again.bg, index.bg) and np.array_equal(again.ranges, index.ranges)
    pooled = index_of(cfg.replace(num_workers=1, cache_dir=str(tmp_path / "cache2")), out)    # 4 spawned processes
    assert np.array_equal(pooled.bg, index.bg) and np.array_equal(pooled.ranges, index.ranges)
    lmdb, tiff = patches.LmdbPatches(index, out, 48), patches.TiffPatches(index, 48)
    by_key = {s.key: s for s in P.group_samples(P.find_pairs(cfg, quiet), cfg.organelles)}
    for rec in patches.PatchSampler(index, 20, 3, 48, 64, 3):
        x, y, m = lmdb[rec]
        x2, y2, _ = tiff[rec]
        assert torch.equal(x, x2) and torch.equal(y, y2)
        whole = load_input(by_key[index.keys[rec[0, 0]]], cfg)
        for n, (yy, xx) in enumerate(rec[:, [3, 4]]):
            assert np.array_equal(x[n, 0].numpy(), whole[yy:yy + 48, xx:xx + 48])


def test_input_background_with_the_tiff_loader(built):
    """dataset.TrainPatches (data_backend tiff) divides the whole input as load_input does."""
    from preprocessing.dataset import TrainPatches
    from preprocessing.images import background_of, load_input
    cfg, out = built
    cfg = C.Config.from_flat({**cfg.flat(), "input_background": "poly"})
    s = store_samples(cfg, S.TileStore(out))[0]
    first = s.pairs[0]
    data = TrainPatches([s], {}, cfg)
    x, prange = data._raw(s.input, first.input_range, 1.0, [(0, 8)], None, cfg.norm_lo, cfg.norm_hi,
                          background_of(cfg))
    whole = load_input(s, cfg)
    assert np.array_equal(normalize(x[:whole.shape[0], :whole.shape[1]], *prange), whole)


def test_target_maps_and_the_mask_channel_are_crops_of_the_whole_image(built, tmp_path):
    """target_variance / lmsf_target / segmentation_mask (variance.py): an item's maps, targets and mask channel are
    crops of what the functions give for the whole normalised image; the maps are cached as .npy files."""
    pytest.importorskip("skimage")
    from preprocessing import variance as V
    from preprocessing.images import load_input, load_sample
    cfg, out = built
    cfg = C.Config.from_flat({**cfg.flat(), "augment": False})
    index = index_of(cfg, out)
    by_key = {s.key: s for s in P.group_samples(P.find_pairs(cfg, quiet), cfg.organelles)}
    plain = patches.LmdbPatches(index, out, 48)
    ds = patches.LmdbPatches(index, out, 48)
    ds.variance_cache = V.VarianceCache(tmp_path / "v", 5)
    ds.mask_cache = V.VarianceCache(tmp_path / "v", 5, "mask")
    lmsf = patches.LmdbPatches(index, out, 48)
    lmsf.lmsf_cache = V.VarianceCache(tmp_path / "v", 5, "lmsf", 0.5)
    for rec in patches.PatchSampler(index, 6, 3, 48, 64, 3):
        item, (x0, y0, m0) = ds[rec], plain[rec]
        assert item["x"].shape == (3, 2, 48, 48) and torch.equal(item["x"][:, :1], x0)
        assert torch.equal(item["y"], y0) and item["variance"].shape == y0.shape
        sample = by_key[index.keys[rec[0, 0]]]
        fg = V.foreground_mask(load_input(sample, cfg), 5)
        _, targets = load_sample(sample, cfg)
        for n, (yy, xx) in enumerate(rec[:, [3, 4]]):
            assert np.array_equal(item["x"][n, 1].numpy(), fg[yy:yy + 48, xx:xx + 48])
            for c, o in enumerate(cfg.organelles):
                if o in targets:
                    v = V.variance_map(targets[o], 5)[yy:yy + 48, xx:xx + 48]
                    assert np.allclose(item["variance"][n, c].numpy(), v, atol=1e-6)
                    assert np.allclose(lmsf[rec][1][n, c].numpy(), V.lmsf(targets[o], 5)[yy:yy + 48, xx:xx + 48])
    assert len(list((tmp_path / "v").glob("*.npy"))) > 0


def test_runs_with_the_target_maps_and_the_mask_channel(tmp_path, catalog_db):
    """target_variance, segmentation_mask (two input channels through training, validation and the whole-image
    evaluation) and lmsf_target train the U-Net and pix2pix from the store."""
    pytest.importorskip("skimage")
    from tests.test_training import run
    store = tmp_path / "s.lmdb"
    build_store.build(make_cfg(tmp_path, catalog_db, train_tile=64, train_stride=64, patch_size=32, num_workers=0),
                      store, tile=32, log=quiet)
    common = dict(organelles=list(C.ORGANELLES), dataset="S-BIAD1047", val_studies=[2], data_backend="lmdb",
                  lmdb_path=str(store), variance_cache=str(tmp_path / "maps"), variance_radius=5, mask_radius=5,
                  lmsf_radius=5)
    for name, arch, over in (("var", "unet", dict(target_variance=True, l1_mode="foreground")),
                             ("mask", "unet", dict(segmentation_mask=True)),
                             ("lmsf", "pix2pix", dict(lmsf_target=True))):
        out = run(tmp_path, catalog_db, name, arch=arch, **common, **over)
        assert (out / "eval_best" / "metrics.json").exists(), name


def batches(index, out, workers, epochs=1, persistent=False, seed=7):
    loader = DataLoader(patches.LmdbPatches(index, out, 48), batch_size=4, num_workers=workers,
                        sampler=patches.PatchSampler(index, 24, seed, 48, 64, 2), persistent_workers=persistent)
    return [list(b) for _ in range(epochs) for b in loader]


def same(a, b):
    return len(a) == len(b) and all(torch.equal(u, v) for x, y in zip(a, b) for u, v in zip(x, y))


def test_the_same_patches_with_0_2_and_8_workers(built):
    cfg, out = built
    index = index_of(cfg, out)
    ref = batches(index, out, 0, epochs=2)
    assert len(ref) == 12 and not same(ref[:6], ref[6:])                              # each pass: the next epoch
    assert same(batches(index, out, 2, epochs=2, persistent=True), ref)
    assert same(batches(index, out, 8), ref[:6])
    sampler = patches.PatchSampler(index, 24, 7, 48, 64, 2)
    sampler.set_epoch(1)
    assert np.array_equal(np.stack(list(sampler)), np.stack([sampler.item(1, i) for i in range(24)]))


def toy_index(rows=(1, 2, 7), shapes=((50, 70), (128, 128), (96, 200)), T=64):
    """A PatchIndex of 3 fields of view with 1, 2 and 7 input slices (one smaller than a tile)."""
    fov, shape, count, origins = [], [], [], []
    for f, (n, (H, W)) in enumerate(zip(rows, shapes)):
        tiles = train_tiles(H, W, T, T)
        for _ in range(n):
            fov.append(f + 10)
            shape.append((H, W))
            count.append(len(tiles))
            origins += tiles
    n = len(fov)
    fov, count = np.array(fov), np.array(count)
    order = np.argsort(fov, kind="stable")
    _, start, cnt = np.unique(fov[order], return_index=True, return_counts=True)
    return patches.PatchIndex(fov=fov, z=np.arange(n), channels=np.tile([16, 0], (n, 1)),
                              ranges=np.tile([[0.0, 1.0]], (n, 2, 1)), shape=np.array(shape), augment=np.ones(n, bool),
                              tile_start=np.cumsum(count) - count, tile_count=count, origins=np.array(origins),
                              fov_rows=order, fov_start=start, fov_count=cnt, paths=np.full((n, 2), b""),
                              keys=np.array([f"row {r}" for r in range(n)]))


def test_sampler_weighting_and_bounds():
    """A field of view uniformly, then one of its slices uniformly; every patch inside the image."""
    index, P_ = toy_index(), 48
    sampler = patches.PatchSampler(index, 30000, 0, P_, 64, 1)
    recs = np.concatenate(list(sampler))
    share = {f: float(np.mean(recs[:, 1] == f)) for f in (10, 11, 12)}
    assert all(abs(v - 1 / 3) < 0.02 for v in share.values())                        # not 1 : 2 : 7
    rows_12 = recs[recs[:, 1] == 12, 0]
    assert all(abs(np.mean(rows_12 == r) - 1 / 7) < 0.02 for r in range(3, 10))
    H, W = index.shape[recs[:, 0]].T
    assert (recs[:, 3] >= 0).all() and (recs[:, 4] >= 0).all()
    assert (recs[:, 3] <= H - P_).all() and (recs[:, 4] <= W - P_).all()
    assert set(recs[:, 5]) == {0, 1, 2, 3} and set(recs[:, 6]) == {0, 1}
    again = patches.PatchSampler(index, 30000, 0, P_, 64, 1)
    assert np.array_equal(np.concatenate([again.item(0, i) for i in range(100)]), recs[:100])
    assert not np.array_equal(np.concatenate([again.item(1, i) for i in range(100)]), recs[:100])   # next epoch


def test_the_store_is_opened_lazily_in_each_process(built, tmp_path):
    cfg, out = built
    index = index_of(cfg, out)
    ds = patches.LmdbPatches(index, out, 48)
    assert ds.store._env is None                                                      # not in __init__
    rec = patches.PatchSampler(index, 1, 0, 48, 64, 2).item(0, 0)
    ds[rec]
    assert ds.store._env is not None
    assert pickle.loads(pickle.dumps(ds)).store._env is None                          # a worker opens its own
    first = ds[rec]
    ds.store.close()
    shutil.copytree(out, tmp_path / "copy.lmdb")       # one environment per store and process: a copy of its own
    ahead = patches.LmdbPatches(index, tmp_path / "copy.lmdb", 48, readahead=True)    # lmdb_readahead
    assert pickle.loads(pickle.dumps(ahead)).store.readahead and ahead.store._env is None
    assert all(torch.equal(a, b) for a, b in zip(ahead[rec], first))
    assert ahead.store._env.flags()["readahead"] is True
    ahead.store.close()


# ============================================================================ the tools and a run
def test_tools(built, tmp_path, catalog_db, capsys):
    cfg, out = built
    flags = ["--db-path", cfg.db_path, "--dataset", "lmc1", "--train-tile", "64", "--train-stride", "64",
             "--patch-size", "48", "--num-workers", "0"]
    new = tmp_path / "cli.lmdb"
    build_store.main(flags + ["--out", str(new), "--limit", "2", "--tile", "32"])
    check_store.main(flags + ["--lmdb-path", str(new), "--n", "50"])
    bench_loader.main(flags + ["--lmdb-path", str(out), "--batches", "3", "--warmup", "1"])
    text = capsys.readouterr().out
    assert "added 2/2 fields of view" in text and "50 random 48 px patches" in text and "bitwise identical" in text
    assert "patches/s" in text and "lmdb / tiff:" in text


def test_a_training_run_on_the_store(built, tmp_path, catalog_db):
    from tests.test_training import run
    cfg, out = built
    run_dir = run(tmp_path, catalog_db, "lmdb", "--dataset", "lmc1", data_backend="lmdb", lmdb_path=str(out),
                  patches_per_image=1, batch_images=4, z_mode="all")
    log = (run_dir / "log.txt").read_text()
    assert "lmdb: training from" in log and (run_dir / "eval_best" / "metrics.json").exists()
    C.Config.from_flat({"data_backend": "lmdb", "pixel_size_um": 0.1})          # physical scale: below
    C.Config.from_flat({"data_backend": "lmdb", "refocus_enabled": True, "equivariant": True})   # pairs: below


# ============================================================================ physical scale (pixel_size_um)
def scaled_index(cfg, out, target_px):
    cfg = C.Config.from_flat({**cfg.flat(), "pixel_size_um": target_px})
    store = S.TileStore(out)
    samples = store_samples(cfg, store)
    index = patches.patch_index(samples, patches.grid_index(samples, store, cfg), cfg, store, quiet)
    store.close()
    return cfg, samples, index


def test_physical_scale_windows_cover_the_same_area(built):
    """pixel_size_um: each patch is read from a window of round(P / scale) native pixels (scale = pixel size /
    pixel_size_um), so a patch covers the same µm in every study; the window may be larger than a tile (it covers
    it then) and stays inside the image; the items are the windows resized to P, identical from the store and the
    TIFFs."""
    cfg, out = built
    assert index_of(cfg, out).window is None                                           # no resampling: as before
    scfg, samples, index = scaled_index(cfg, out, 0.1)
    P_, T = scfg.patch_size, scfg.train_tile
    px = {s.key: s.pixel_size for s in samples}
    expect = np.array([min(round(P_ * 0.1 / px[k]), *index.shape[r]) for r, k in enumerate(index.keys)])
    assert np.array_equal(index.window, expect)
    assert set(np.round(index.window * np.array([px[k] for k in index.keys]) / P_, 2)) <= {0.1, 0.09, 0.11}
    assert index.window.max() > T and index.window.min() < P_                         # 0.065 µm: 74 px; 0.16: 30
    sampler = patches.PatchSampler(index, 400, 3, P_, T, 2)
    recs = np.concatenate(list(sampler))
    H, W = index.shape[recs[:, 0]].T
    Q = recs[:, patches.SIZE]
    assert np.array_equal(Q, index.window[recs[:, 0]])
    assert (recs[:, patches.Y] >= 0).all() and (recs[:, patches.X] >= 0).all()
    assert (recs[:, patches.Y] + Q <= H).all() and (recs[:, patches.X] + Q <= W).all()
    lm, tf = patches.LmdbPatches(index, out, P_), patches.TiffPatches(index, P_)
    for rec in [sampler.item(0, i) for i in range(40)]:
        a, b = lm[rec], tf[rec]
        assert a[0].shape == (2, 1, P_, P_) and a[1].shape[-2:] == (P_, P_)
        assert all(torch.equal(u, v) for u, v in zip(a, b))
    for r in range(len(index)):                                                       # a window in a tile's middle
        if index.window[r] > T:
            break
    rec = np.array([[r, index.fov[r], index.z[r], 0, 0, 0, 0, index.window[r], 0]])
    a = lm[rec][0][0, 0].numpy()
    raw = lm.raw(rec)[0][0]
    want = patches.augment_mod.resize(normalize(raw, *index.ranges[r, 0]), P_)
    assert np.allclose(a, want)


def test_implausible_pixel_sizes_are_not_used():
    """A placeholder pixel size (LMC2's 1.0 µm for study 28) is unknown: the objective's magnification estimates it
    (6.5 µm camera pixels), else the image isn't resampled."""
    from types import SimpleNamespace as NS
    from preprocessing import images as I
    cfg = NS(pixel_size_um=0.13)
    pair = lambda **kw: NS(**{"pixel_size": None, "objective_mag": None, "input": "", "study": 99, "overrides": (),
                              **kw})
    assert I.scale_of(pair(pixel_size=0.065), cfg) == pytest.approx(0.5)
    assert I.scale_of(pair(pixel_size=1.0, objective_mag=63.0, study=98), cfg) == pytest.approx(6.5 / 63 / 0.13)
    with pytest.warns(UserWarning, match="implausible"):
        assert I.scale_of(pair(pixel_size=1.0, study=97), cfg) == 1.0
    assert I.native_pixel_size(pair(pixel_size=0.33)) == (0.33, "metadata")
    assert I.scale_for_file(1.0, 0.13) == 1.0 and I.scale_for_file(0.26, 0.13) == pytest.approx(2.0)
    assert I.scale_for_file(0.26, 0.0) == 1.0


def test_a_physical_scale_run_on_the_store(built, tmp_path, catalog_db):
    """The whole chain at one pixel size: training from the store (windows resampled), validation patches and whole
    images (resampled, predicted, resized back), the final evaluation at the native size."""
    from tests.test_training import run
    cfg, out = built
    run_dir = run(tmp_path, catalog_db, "lmdb_px", "--dataset", "lmc1", data_backend="lmdb", lmdb_path=str(out),
                  patches_per_image=1, batch_images=4, z_mode="all", pixel_size_um=0.1)
    log = (run_dir / "log.txt").read_text()
    assert "each patch is a window of round(" in log and "studies resampled" in log
    m = json.loads((run_dir / "eval_best" / "metrics.json").read_text())
    assert m["model"]["n"] > 0 and np.isfinite(m["model"]["ssim"])


# ============================================================================ refocusing: pairs of slices
def refocus_index(cfg, out, **over):
    cfg = C.Config.from_flat({**cfg.flat(), "equivariant": True, "refocus_enabled": True, **over})
    store = S.TileStore(out)
    samples = store_samples(cfg, store)
    index = patches.patch_index(samples, patches.grid_index(samples, store, cfg), cfg, store, quiet)
    store.close()
    return cfg, samples, index


def same_value(a, b):
    if a.dtype.is_floating_point:
        return torch.allclose(a, b, equal_nan=True) and a.dtype == b.dtype
    return torch.equal(a, b)


def test_refocus_pairs_from_the_store(built):
    """Each item pairs its slice with another slice of the same stack: the same items from the store and from the
    TIFFs, the second slice under the same patches with the same rotation and flip, and what the TIFF loader of the
    refocusing model (triplets.where) says about the two slices."""
    from preprocessing.triplets import where
    plain, out = built
    cfg, samples, index = refocus_index(plain, out)
    assert index.refocus and not index_of(plain, out).refocus
    by_key = {s.key: s for s in samples}
    lmdb, tiff = patches.LmdbPatches(index, out, 48), patches.TiffPatches(index, 48)
    others = 0
    for rec in patches.PatchSampler(index, 40, 5, 48, 64, 2, p0=0.0):
        assert rec.shape == (2, 11)
        r, r2 = int(rec[0, patches.ROW]), int(rec[0, patches.ROW2])
        assert (rec[:, patches.ROW2] == r2).all() and (rec[:, patches.Z2] == index.z[r2]).all()
        assert index.fov[r2] == index.fov[r] and np.array_equal(index.channels[r2, 1:], index.channels[r, 1:])
        a, b = lmdb[rec], tiff[rec]
        assert set(a) == {"x", "y", "mask", "x2", "dz", "dd", "z_step", "z_known", "pixel_size", "study", "modality"}
        assert all(same_value(a[k], b[k]) for k in a)
        s, s2 = by_key[index.keys[r]], by_key[index.keys[r2]]
        assert all(same_value(a[k], v) for k, v in where(s, s2, cfg).items()), (s.key, s2.key)
        for n, (yy, xx, rot, flip) in enumerate(rec[:, [3, 4, 5, 6]]):
            want = np.rot90(normalize(read_2d(s2.input)[yy:yy + 48, xx:xx + 48], *s2.pairs[0].input_range), rot)
            assert np.array_equal(a["x2"][n, 0].numpy(), want[:, ::-1] if flip else want)
        others += r2 != r
    assert others == 40                                   # p0 = 0 and every stack here has several slices


def test_refocus_partners_are_uniform_and_p0_reuses_the_slice(built):
    cfg, out = built
    _, _, index = refocus_index(cfg, out)
    r = int(np.argmax(index.stack_count[index.stack_of]))             # a slice of the largest stack
    g = index.stack_of[r]
    stack = set(index.stack_rows[index.stack_start[g]:][:index.stack_count[g]].tolist())
    sampler = patches.PatchSampler(index, 1, 0, 48, 64, 1, p0=0.0)
    rng = np.random.default_rng(0)
    draws = np.array([sampler.partner(r, rng) for _ in range(6000)])
    assert set(draws.tolist()) == stack - {r}
    share = np.bincount(draws, minlength=len(index))[sorted(stack - {r})] / len(draws)
    assert np.abs(share - 1 / (len(stack) - 1)).max() < 0.03
    same = patches.PatchSampler(index, 30, 1, 48, 64, 2, p0=1.0)
    ds = patches.LmdbPatches(index, out, 48)
    for rec in same:
        item = ds[rec]
        assert (rec[:, patches.ROW2] == rec[:, patches.ROW]).all() and float(item["dd"]) == 0
        assert torch.equal(item["x"], item["x2"])
    with pytest.raises(ValueError, match="refocus=True"):
        patches.PatchSampler(index_of(cfg, out), 1, 0, 48, 64, 1, p0=0.1)


def test_a_refocus_run_on_the_store(built, tmp_path, catalog_db):
    pytest.importorskip("escnn")
    from tests.test_training import run
    cfg, out = built
    common = dict(data_backend="lmdb", lmdb_path=str(out), dataset="S-BIAD1047", equivariant=True,
                  refocus_enabled=True, patch_size=33, train_tile=64, train_stride=64, eq_fields=2, eq_d_fields=2,
                  organelles=["Nucleus", "Mitochondria"], patches_per_image=1, batch_images=2, z_mode="all",
                  refocus_val_stacks=1, refocus_val_slices=2, eval_pairs=2)
    pre = run(tmp_path, catalog_db, "lpre", stage="pretrain_refocus", **common)
    assert "lmdb: refocusing: each slice paired" in (pre / "log.txt").read_text()
    joint = run(tmp_path, catalog_db, "ljoint", init_from=str(pre), refocus_teacher_forcing_steps=1, **common)
    log = (joint / "log.txt").read_text()
    assert "lmdb: refocusing" in log and "generator initialised from" in log
    assert (joint / "eval_best" / "metrics.json").exists()
