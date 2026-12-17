"""Check the tiled store against the TIFFs: random patches read both ways must be bitwise identical (raw uint16,
before normalisation). Exits 1 if any differ.

    python -m preprocessing.check_store --dataset lmc1 --lmdb-path /scratch/<me>/lmc1.lmdb --n 1000

The patches are drawn as training draws them (PatchSampler; every tile of the training grid, no foreground filter)
from the dataset's input slices that are in the store, with the four organelles' targets, read by LmdbPatches and
by TiffPatches (as dataset.TrainPatches reads the TIFFs). It also compares the store's percentiles with the
catalog's, which data_backend tiff normalises with.
"""
from __future__ import annotations

import numpy as np

from preprocessing.images import ranges, setting
from preprocessing.patches import (ROW, X, Y, LmdbPatches, PatchSampler, TiffPatches, grid_index, in_store,
                                   patch_index)
from preprocessing.store import TARGET_CHANNELS, TileStore, fov_name, input_channel, q_key


def samples_in_store(cfg, store, log=print):
    """The dataset's input slices (with cfg.organelles' targets) that are on this machine and in the store."""
    from preprocessing.pairs import available, find_pairs, group_samples
    samples = available(group_samples(find_pairs(cfg, log), cfg.organelles), log, "dataset")
    kept = in_store(samples, store)
    log(f"{len(kept)} of {len(samples)} input slices here are in the store {store.path}")
    if not kept:
        raise SystemExit("nothing to compare: none of the dataset's input slices is in the store")
    return kept


def compare(cfg, store, samples, n=1000, seed=0, log=print):
    """Number of the n patches that differ between the store and the TIFFs."""
    index = patch_index(samples, grid_index(samples, store, cfg), cfg, store, log)
    k = cfg.patches_per_image
    sampler = PatchSampler(index, -(-n // k), seed, cfg.patch_size, cfg.train_tile, k)
    lmdb = LmdbPatches(index, store.path, cfg.patch_size, cfg.lmdb_readahead)
    tiff = TiffPatches(index, cfg.patch_size)
    done = bad = 0
    rows = set()
    for rec in sampler:
        rec = rec[:n - done]
        a, b = lmdb.raw(rec), tiff.raw(rec)
        for m in range(len(rec)):
            if not np.array_equal(a[m], b[m]):
                bad += 1
                if bad <= 10:
                    r = int(rec[m, ROW])
                    log(f"  DIFFERENT: {index.keys[r]} at y {rec[m, Y]}, x {rec[m, X]}: max |difference| "
                        f"{int(np.abs(a[m].astype(np.int64) - b[m]).max())}")
        done += len(rec)
        rows.add(int(rec[0, ROW]))
    lmdb.store.close()
    fovs = len({int(index.fov[r]) for r in rows})
    log(f"{done} random {cfg.patch_size} px patches (input and {len(cfg.organelles)} target channels) from "
        f"{len(rows)} input slices of {fovs} fields of view: "
        + ("bitwise identical in the store and the TIFFs" if not bad else f"{bad} DIFFER"))
    return bad


def percentiles_vs_catalog(cfg, store, samples, log=print):
    """The largest difference between the store's percentiles and the catalog's, as a share of p_hi - p_lo."""
    names, worst, n = store.fov_ids(), (0.0, ""), 0
    for s in samples:
        meta = store.meta(names[fov_name(s)])
        for pair, channel, stored in [(s.pairs[0], input_channel(s.z), ranges(s.pairs[0], cfg)[0])] + \
                [(p, TARGET_CHANNELS[p.organelle], ranges(p, cfg)[1]) for p in s.pairs]:
            if stored is None or channel not in meta.channels:
                continue
            mine = meta.channels[channel].percentiles
            lo, hi = q_key(setting(pair, cfg, "norm_lo")), q_key(setting(pair, cfg, "norm_hi"))
            if lo not in mine or hi not in mine:
                continue
            n += 1
            d = max(abs(mine[lo] - stored[0]), abs(mine[hi] - stored[1])) / max(stored[1] - stored[0], 1e-6)
            worst = max(worst, (d, meta.channels[channel].file))
    if n:
        log(f"percentiles: {n} images with the catalog's too; largest difference {worst[0]:.2e} of the range"
            + (f" ({worst[1]})" if worst[0] else ""))
    return worst[0]


def main(argv=None):
    from preprocessing.split import choose_dataset
    from training import config as C
    parser = C.build_parser("Compare random patches of the tiled store with the same patches read from the TIFFs.")
    parser.add_argument("--n", type=int, default=1000, help="patches to compare")
    parser.add_argument("--check-seed", type=int, default=0, help="which random patches")
    args = parser.parse_args(argv)
    cfg = C.from_args(args)
    choose_dataset(cfg)
    if not args.organelles and not args.organelle:
        cfg.organelles = list(C.ORGANELLES)
    store = TileStore(cfg.resolve(cfg.lmdb_path))
    samples = samples_in_store(cfg, store)
    percentiles_vs_catalog(cfg, store, samples)
    if compare(cfg, store, samples, args.n, args.check_seed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
