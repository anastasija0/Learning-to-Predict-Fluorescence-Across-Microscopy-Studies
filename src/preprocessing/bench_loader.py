"""Training patches per second of the TIFF and LMDB loaders, side by side, with the same DataLoader settings.

    python -m preprocessing.bench_loader --dataset lmc1 --lmdb-path /scratch/<me>/lmc1.lmdb --num-workers 8

  tiff        dataset.TrainPatches: what data_backend tiff trains with (strips under the patches)
  tiff_same   patches.TiffPatches: the same reading, on the LMDB sampler's patches
  lmdb        patches.LmdbPatches: what data_backend lmdb trains with

All read the input slices that are in the store, with every tile of the training grid (no foreground filter, so
nothing has to be read first). The first --warmup batches (worker start-up) aren't timed. The OS page cache
favours whatever ran last on the same files: compare runs on a cold cache, or run twice.
"""
from __future__ import annotations

import time

import torch
from torch.utils.data import DataLoader, RandomSampler

from preprocessing.check_store import samples_in_store
from preprocessing.dataset import TrainPatches
from preprocessing.patches import LmdbPatches, PatchSampler, TiffPatches, grid_index, patch_index
from preprocessing.store import TileStore

BACKENDS = ("tiff", "tiff_same", "lmdb")


def loaders(cfg, store, samples, items, log=print):
    """{backend: DataLoader of `items` items}."""
    grid = grid_index(samples, store, cfg)
    index = patch_index(samples, grid, cfg, store, log)
    store.close()
    common = dict(batch_size=cfg.batch_images, num_workers=cfg.num_workers, drop_last=True)

    def sampler():
        return PatchSampler(index, items, cfg.seed, cfg.patch_size, cfg.train_tile, cfg.patches_per_image)

    return {
        "tiff": lambda: DataLoader(TrainPatches(samples, grid, cfg), **common, sampler=RandomSampler(
            samples, replacement=True, num_samples=items, generator=torch.Generator().manual_seed(cfg.seed))),
        "tiff_same": lambda: DataLoader(TiffPatches(index, cfg.patch_size), **common, sampler=sampler()),
        "lmdb": lambda: DataLoader(LmdbPatches(index, store.path, cfg.patch_size, cfg.lmdb_readahead), **common,
                                   sampler=sampler()),
    }


def bench(cfg, store, samples, backends=BACKENDS, batches=50, warmup=3, log=print):
    """{backend: patches per second}."""
    make = loaders(cfg, store, samples, (batches + warmup) * cfg.batch_images, log)
    per_batch = cfg.batch_images * cfg.patches_per_image
    out = {}
    for name in backends:
        t0, n = None, 0
        for i, (x, y, m) in enumerate(make[name]()):
            if i == warmup:
                t0 = time.perf_counter()
            if i >= warmup:
                n += 1
        out[name] = n * per_batch / (time.perf_counter() - t0) if t0 and n else float("nan")
        log(f"  {name:<10} {out[name]:8.1f} patches/s")
    return out


def main(argv=None):
    from preprocessing.split import choose_dataset
    from training import config as C
    parser = C.build_parser("Training patches per second of the TIFF and LMDB loaders.")
    parser.add_argument("--batches", type=int, default=50, help="timed batches per loader")
    parser.add_argument("--warmup", type=int, default=3, help="batches before the timing starts")
    parser.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    args = parser.parse_args(argv)
    cfg = C.from_args(args)
    choose_dataset(cfg)
    store = TileStore(cfg.resolve(cfg.lmdb_path))
    samples = samples_in_store(cfg, store)
    print(f"{args.batches} batches of {cfg.batch_images} x {cfg.patches_per_image} patches of {cfg.patch_size} px, "
          f"{len(cfg.organelles)} target channel(s), {cfg.num_workers} workers:")
    rates = bench(cfg, store, samples, args.backends, args.batches, args.warmup)
    print("\n" + " | ".join(f"{k} {v:.1f}" for k, v in rates.items()) + "  (patches/s)")
    if "tiff" in rates and "lmdb" in rates:
        print(f"lmdb / tiff: {rates['lmdb'] / rates['tiff']:.2f}x")


if __name__ == "__main__":
    main()
