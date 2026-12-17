"""From the catalog to tensors: pairs, the split, normalised images, tiles and patches.

    pairs.py    find the (input z-slice, target) pairs, from data/lmc.db or by scanning a folder; z selection
    split.py    split the pairs by study (about 80/20); python -m preprocessing.split shows the counts
    images.py   read an OME-TIFF as 2D, percentile normalisation of whole images
    tiles.py    grid of training tiles without empty-target tiles, cached tile index
    dataset.py  random training patches with flips / rotations, study / organelle sampling weights, validation patches
    augment.py  augmentation for unseen microscopes: random zoom, the input's blur / contrast / gamma / noise

The tiled LMDB store (data_backend: lmdb), a faster source of training patches than the TIFFs:
    store.py         its format: keys, Morton order, tile codec, FovMeta; TileStore reads it
    build_store.py   python -m preprocessing.build_store: the TIFFs -> the store (resumable)
    patches.py       PatchSampler (workers can't change the patches), LmdbPatches, TiffPatches
    check_store.py   python -m preprocessing.check_store: random patches bitwise identical to the TIFFs'?
    bench_loader.py  python -m preprocessing.bench_loader: patches per second, TIFF vs LMDB
"""
