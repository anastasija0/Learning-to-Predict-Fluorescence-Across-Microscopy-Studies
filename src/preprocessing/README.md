# `preprocessing/`: from the catalog to training patches

Finds the (input slice, target) pairs in the catalog, applies the config's preprocessing rules, splits them into
train / val / test, normalises the images and cuts them into patches. Training calls all of it; the splitter
command shows what a config gives without training.

## The splitter

```bash
python3 -m preprocessing.split --config configs/pix2pix_baseline/nucleus.yaml --dataset lmc1
```

It prints the rules' effect, the split (groups, strata, studies per set, targets per organelle) and the metadata of
the pairs. Options, besides every setting of the config as a flag (`--split-ratios 0.8 0.1 0.1`, ...):

| Option | What |
|---|---|
| `--config FILE` | an experiment's organelle file (`configs/pix2pix_baseline/tubulin.yaml`), or the folder with `--organelle` |
| `--dataset lmc1` / `lmc2` | S-BIAD1047 or LMC_2026 (asked in a terminal when missing) |
| `--values cell_type` | instead, list the values of a field or family with their studies and images, to write matches |
| `--images split_images.json` | write every image of train / val / test, and what was left out and why |
| `--save split.json` | write the split report |

```bash
python3 -m preprocessing.split --config configs/pix2pix_baseline/all.yaml --dataset lmc1 --values vendor
python3 -m preprocessing.split --config configs/pix2pix_baseline/nucleus.yaml --dataset lmc1 --images split_images.json
```

## What the config controls here

In `configs/<experiment>/preprocessing.yaml`:

- **which pairs**: `studies`, `modalities`, `z_mode` (`all`, `middle`, or `best`: the input stack's best focus from
  the organisers' tables, else the sharpest slice), `max_defocus_um` (train only on slices this close to the
  *target's* focal plane, which differs from the transmitted light's by up to ±20 slices; validation keeps every
  slice. A few studies' z step of 1.0 µm may be a placeholder: check it before relying on this);
- **normalisation and scale**: `norm_lo` / `norm_hi` percentiles, `norm_from_catalog` (stored percentiles, reads
  only the TIFF strips a patch needs), `pixel_size_um` (one pixel size for all studies), `input_background` (poly:
  each input divided by its own illumination background, exp of a quadratic fitted to the log block medians of the
  whole image, `input_background_grid` / `_degree`; then normalised with the divided image's percentiles; inputs
  only. Training from the tile store reads each slice once to fit it and caches the result in `cache_dir`; evaluation
  and `inference.predict` fit it from the whole image the same way: `images.load_input`);
- **tiles and patches**: `train_tile`, `patch_size`, `fg_thresh` / `min_fg` (tiles without signal are skipped),
  `patches_per_image`, `augment` (flips and 90° rotations);
- **augmentation for unseen microscopes** (`augment.py`, all off by default, only where `augment` is on): `aug_scale`
  (a random zoom of the patch, input and targets: other pixel sizes), and on the input alone `aug_blur`,
  `aug_contrast`, `aug_brightness`, `aug_gamma`, `aug_noise`; each applied to a patch with probability `aug_p`;
  and `aug_otf`, applied to the batch in the training step: the radial Fourier amplitude profile of a patch moved
  toward another patch's of the batch, its phase kept (another microscope's transfer function;
  [`model/spectral.py`](../model/spectral.py)); and `elastic_prob` / `elastic_alpha` / `elastic_sigma`: input and
  targets warped alike by a smooth random displacement field (`augment.elastic`);
- **six preprocessing experiments** (all off by default; `configs/lmc2/{flatfield,denoise,fourier,variance,
  segmentation_mask,lmsf_target}.yaml`, their scores in [`configs/`](../../configs/README.md#lmc2-the-screening-steps)):
  - `flatfield` (`flatfield.py`): the input divided by its own background (a Gaussian `flatfield` x the shorter side
    wide), then normalised by the corrected image's percentiles; in training, validation, evaluation and inference
    (not together with `input_background`). `data_backend: lmdb` needs the store's background maps first:
    `python -m preprocessing.flatfield --config configs/lmc2/flatfield.yaml --dataset lmc2 --lmdb-path <store>`;
  - `target_denoise` (`model/denoise.py`): the training targets denoised on the GPU before the losses, `n2v` (a
    Noise2Void network trained at the start of the run on its training targets, `n2v_steps` batches, saved as
    `<run>/target_denoiser.pt`) or `gaussian:<sigma>`; validation and evaluation score the raw targets;
  - `aug_fourier`, `aug_fourier_beta` (`augment.fourier_mix`): the input's low-frequency Fourier amplitude mixed with
    another patch's of the batch, the phase kept, with probability `aug_p`, on the GPU in the training step;
  - `target_variance` (`variance.py`, `data_backend: lmdb`): the L1 term weighted per pixel by 1 + `variance_alpha` x
    the target's local variance (`variance_radius`);
  - `segmentation_mask` (`variance.py`, `data_backend: lmdb`): a foreground mask of the input (Otsu on its local
    standard deviation, `mask_radius`) as a second input channel; in training, evaluation and inference
    (`validation/stitching.input_channels`);
  - `lmsf_target` (`variance.py`, `data_backend: lmdb`): training targets with what is darker than `lmsf_threshold`
    x their local mean at any of 5 scales around `lmsf_radius` set to 0; validation and evaluation score the raw ones.
    These three exclude each other; their whole-image maps are cached in `variance_cache` as they are first needed;
- **families** and **rules**: below.

### Rules, names and matching

Wherever a config names a field (split `group_by` / `stratify_by` / `pin`, rule `match`, `balance_by`,
`eval_group_by`), it can use study, fov, modality, organelle, label, cell_line, microscope, magnification,
immersion, pixel_size_band, and **families**, which group messy text into a few values: `cell_type` (HeLa, U2OS,
MDCK, ...), `vendor` (Nikon, Zeiss, Leica, ...), `label_kind` (dye, fluorescent protein, antibody). Make your own in
`preprocessing: families:`, e.g. `cell_group: {from: cell_line, epithelial: "hela|mdck|t24", liver: hep3b}`. The
splitter's `--values <name>` lists a name's values with their studies and images.

A match `{name: pattern}` holds when the pattern (a word or a regular expression) is found in the value, ignoring
case; a list matches any of its values, numbers match exactly (`{study: [25, 26]}`), several names must all match.
A rule is a `match:` or an SQL `where:` over the columns of the `train_pairs` view (listed in `rules.py`), and what
to do with the pairs it matches. Rules apply in order, on a read-only connection; an unknown (NULL) value never
matches:

```yaml
rules:
  - match: {label_kind: fluorescent protein}
    fg_thresh: 0.08                      # another setting for these pairs (norm_lo, norm_hi, fg_thresh, min_fg, ...)
  - name: blank images and dark frames
    where: input_std = 0 OR input_p99_8 - input_p1 < 25
    drop_from: [train, val, test]        # removed after the split, so the split doesn't move
  - where: abs(defocus_um) > 3
    weight: 0.5                          # sampled half as often in training (weights multiply)
  - where: NOT has_mito
    exclude: true                        # not part of the dataset (before the split)
```

### The split

`split.yaml` keeps whole groups together and stratifies them (LMC2's, `configs/lmc2/split.yaml`):

```yaml
ratios: {train: 0.7, val: 0.15, test: 0.15}
group_by: study                      # the unit kept whole: study | fov | microscope | cell_line | an SQL expression
stratify_by: [modality]              # each stratum is split by the ratios
balance: groups                      # what the ratios count: images | sqrt_images | fovs | groups
pin: {train: [25, 26, 27, 74, 75]}   # placed first, outside the ratios; or a match: {test: {vendor: zeiss}}
seed: 42
folds: 0                             # K-fold CV of the groups that aren't test or pinned (cv_lmc2.sh: 5)
```

A group must keep each field of view together (its z-slices are near copies); grouping by study also keeps a
microscope and its cells out of the sets the model is scored on. Strata with fewer groups than sets are pooled.
`split.json` records the groups, the strata and the shares; `--split-file` reuses it.

Two kinds of split:

| Split | Settings | Test scores answer |
|---|---|---|
| by study (default, `split.yaml` + the organelle file's pins) | `group_by: study`, `stratify_by: [modality]` | how the model does on a new lab / microscope |
| by field of view (`nucleus_fov.yaml`) | `group_by: fov`, `stratify_by: [study]`, `pin: {}`: every study, and so every modality, 70 / 15 / 15 | how it does on new fields of view of known studies |

```
python3 -m preprocessing.split --config configs/pix2pix_baseline/nucleus_fov.yaml --dataset lmc1
python3 -m preprocessing.split --config configs/pix2pix_baseline/mitochondria.yaml --dataset lmc1 \
    --split-group-by fov --split-stratify-by study          # the file's pins name studies: ignored by fov
```

The details, with examples, are in the docstrings of `rules.py` and `split.py`.

### Which images went where: `split_images.json`

Every run writes `split_images.json` next to `split.json` (the splitter with `--images`): each input slice of train,
val and test with its study, field of view, modality, z and each organelle's target file; `validation: true` marks
the images scored every epoch, `evaluated: true` those of the final evaluation. `left_out` lists, per set, every
image or target the split assigned but the run doesn't use, with the reason: a rule's `drop_from`, `z_mode`,
`max_defocus_um`, not on this machine, no foreground tile.

## The tiled LMDB store (`data_backend: lmdb`)

Training patches read from the TIFFs decode the full-width strips under each patch (256 rows of a 2048 px wide
image: 8× the patch). The store holds the same pixels cut into compressed 128 px tiles, so a patch is about nine
small reads per channel. Build it once per dataset, on the machine that trains (it is about as big as the TIFFs):

```bash
python3 -m preprocessing.build_store --dataset lmc1 --out /scratch/<me>/lmc1.lmdb --limit 20   # a few first
python3 -m preprocessing.check_store --dataset lmc1 --lmdb-path /scratch/<me>/lmc1.lmdb --n 1000
python3 -m preprocessing.build_store --dataset lmc1 --out /scratch/<me>/lmc1.lmdb              # then the rest
python3 -m preprocessing.bench_loader --dataset lmc1 --lmdb-path /scratch/<me>/lmc1.lmdb --num-workers 8
```

Then train with `--data-backend lmdb --lmdb-path /scratch/<me>/lmc1.lmdb` (or `data_backend` / `lmdb_path` in the
config's `data:` section, or `LMC_LMDB_PATH` in `.env`). On network storage add `--lmdb-readahead`
(`lmdb_readahead: true`): with the OS's read-ahead off, each tile is fetched in many small round trips. On the RCP
scratch volume, reading a patch for the first time took 25 ms with it off, 8 ms with it on, 11 ms from the TIFFs. Reading costs nothing per image, so take one patch per
image and more images per batch: `--patches-per-image 1 --batch-images 16`.

- **What it holds**: every field of view of the dataset on this machine, with all its input z-planes and its
  targets of the four organelles (LMC2: the best-focus slice training uses). Rules and the split don't apply; a run
  picks from it. Lossless: each tile is its high-byte plane and low-byte plane, zstd-compressed. Only uint16 images:
  the build stops at any other.
- **Building**: one writer and `--workers` processes (default: every CPU the process may use, within the
  container's quota, but one) that read the TIFFs (one decoding thread each) and compress the tiles. Each image's
  percentiles are the catalog's where it has them (the scraper computed them on the whole image, the same way), else
  computed from the image's histogram (`--recompute-percentiles`: always). Commits every `--commit-every` tiles and
  flushes to disk every `--sync-every` seconds (60), not at every commit: an fsync is slow on network storage. Only a
  crash of the machine itself can then lose or damage the last minute of writes (check or rebuild after one;
  `--sync` flushes at every commit). Stop and rerun at will: complete fields of view are skipped, those cut short
  are redone, ids never change; a store started by an older version continues. `--limit N` adds N more fields of
  view, spread over the studies. Settings of a new store: `--tile 128`, `--percentiles` (default the config's
  `norm_lo norm_hi`), `--zstd-level 3`; an existing store keeps its own. Don't train from a store while it's being
  built.
- **Speed**: every 30 s the log says how many images per second, the time per image in a worker (read,
  percentiles, compress) and how busy the writer is, and at the end what limits the build: the workers' CPU (more
  `--workers`), reading the TIFFs (their storage), or the writer (the store's disk: put `--out` on faster storage).
  Install `imagecodecs` (in the `train` extras and the Docker image): tifffile then decodes about 1.5× faster.
- **Checking**: `check_store` reads random patches from the store and from the TIFFs (as the TIFF loader reads them)
  and compares them bit for bit, before normalisation; it also compares the store's percentiles with the catalog's.
- **Training on it**: the same patches as the TIFF loader would cut (the cached foreground tiles, flips and
  rotations, normalised with each image's percentiles, computed on the whole image when the store was built), but
  drawn by `patches.PatchSampler`: item `idx` of epoch `e` comes from `np.random.default_rng([seed, e, idx])`, so
  the number of workers doesn't change them. Its unit is a field of view: with `study_balance: none`,
  `organelle_balance: none` and no rule weights it draws a field of view uniformly, then one of its input slices
  uniformly (the CVs before 2026-12-03); otherwise each slice by `patches.row_weights`: `study_balance` over the
  groups of `balance_by` (a field of view counts once), the rules' weights, then `organelle_balance` over the
  targets it has. The log prints the resulting mix (each organelle's and the largest studies' share of the
  draws). A record is (row, fov, z, y, x, rot, flip, size, seed): `size` is the window the patch is cut from
  (`patch_size`, or another with `aug_scale`, resized to `patch_size`), `seed` that of the input augmentation (0:
  none). Validation and the final evaluation still read the TIFFs (once per run), so they must be on the machine
  too.
- **Refocusing** (`refocus.enabled`): each item also holds a second slice of the same stack, drawn by the sampler
  (two more record columns, `row2`, `z2`): uniformly among the stack's other slices with the same targets and
  tiles, or the slice itself with probability `refocus.p0`. Its input plane is read in the same transaction, under
  the same patches, with the same rotation and flip. The item is the dict `triplets.TripletPatches` gives (`x`, `y`,
  `mask`, `x2`, `dz`, `dd`, `z_step`, `z_known`, `pixel_size`, `study`, `modality`), the slices' positions from the
  catalog (pixel size: the catalog's, else the store's).
- **Physical scale** (`pixel_size_um`): the store stays at native resolution. Each patch is cut from a window of
  round(P × `pixel_size_um` / native pixel size) native pixels and resized to P (antialiased bilinear). The native
  pixel size is the image's own where it lies in 0.02–0.6 µm (study 28's 1.0 µm placeholder doesn't), else 6.5 µm /
  the objective's magnification; with neither, the native grid is kept.
- **Layout**: see the docstring of `store.py` (keys `fov_id | channel | morton(i, j)`, one meta per field of view).

## Files

| File | What |
|---|---|
| `pairs.py` | pairs from the catalog (`train_pairs` view) or a folder; a `Sample` is an input slice and its targets |
| `rules.py` | conditions on the metadata: rules, names and families, `{name: pattern}` matching |
| `split.py` | the train / val / test split, `split_images.json`, the splitter command |
| `images.py` | reading OME-TIFFs (whole, or only some strips), percentile normalisation, resampling |
| `tiles.py` | the training tiles with signal, cached per target in `data/cache` |
| `dataset.py` | random training patches (all target channels and a mask), sampling weights (study and organelle balance, the training mix), validation patches |
| `augment.py` | augmentation for unseen microscopes: the zoom (`aug_scale`) and the input's blur, contrast, brightness, gamma, noise |
| `triplets.py` | refocusing (`refocus.enabled`): the training patches plus the same crops of another slice of the stack, the slices' offsets (z from the best focus, δ between them, z step or a learned scale); fixed validation stacks |
| `store.py` | the tiled LMDB store's format (keys, Morton order, tile codec, `FovMeta`) and `TileStore`, which reads it |
| `build_store.py` | `python3 -m preprocessing.build_store`: the TIFFs → the store, resumable |
| `patches.py` | training patches from the store: `PatchSampler`, `LmdbPatches`, `TiffPatches` (and pairs of slices for refocusing) |
| `check_store.py`, `bench_loader.py` | the store against the TIFFs, bit for bit; patches per second of both loaders |
