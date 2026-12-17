# `validation/`: scoring the model

Validation during training, the final evaluation on whole images, the metrics, and the windows that blend the
tiles of a whole-image prediction.

## Commands

The evaluation runs at the end of every training run. To run it again on a trained model:

```bash
python3 -m training.train --eval-only runs/<run>                                 # with checkpoints/best.pt
python3 -m training.train --eval-only runs/<run> --checkpoint latest             # or latest.pt, or a .pt file
python3 -m training.train --eval-only runs/<run> --eval-window tukey:alpha=0.5   # another blending window
python3 -m training.train --eval-only runs/<run> --eval-pairs 0                  # every test image, not 100
```

The blending windows:

```bash
python3 -m validation.windows                                  # every window, its edge weight
python3 -m validation.windows --plot windows.png               # draw them
python3 -m validation.windows --window tukey:alpha=0.3,flat=0.2 --window planck:epsilon=0.2
```

## What is scored

- **Every epoch**: fixed patches of `val_pairs` (64) validation images; SSIM, PCC, MAE, PSNR per organelle and
  their mean, which picks `checkpoints/best.pt` (`best_metric`; `ssim_pcc` is the mean of SSIM and PCC).
- **With `val_whole: N`**: also N whole validation images (of `eval_z_mode`, spread over the studies), predicted
  as the final evaluation predicts them and scored as the organisers score (`fast_metrics.py`: the same formulas in
  torch, on the GPU). Their `best_metric` then picks `best.pt` and stops early (`val_whole_*` columns of
  `metrics.csv`), so the checkpoint is chosen on the metric that is reported.
- **At the end**: `eval_pairs` (100) whole images of the test set (the validation set without a test set), at
  `eval_z_mode` (the middle slice), predicted as overlapping tiles (`eval_stride`, half a patch) blended with
  `eval_window`, and scored at native resolution against each target the image has. The same metrics are computed
  for the input used as the prediction (the baseline). With `eval_whole: true` (`--eval-whole`), each image is
  predicted in one pass instead: reflect-padded to the next exact size (2^depth·m + 1 px, where the equivariant
  model is exactly equivariant) and cropped back. `--eval-only runs/<run> --eval-whole` writes `eval_best_whole/`.
  The network's predictions are scored as they are.

Metrics: SSIM, PCC, MAE, MSE, PSNR, the Euclidean distance (`ed`: the true L2 norm, not the RMSE) and the cosine
distance (`cd`). The final evaluation scores exactly as the organisers' code does (their
`01_organisation/evaluation/metrics.py`, `metrics.compute_official`; `tests/test_leaderboard.py` checks the numbers
against it): the raw target and the prediction are each normalised with their own percentiles 2 / 99.8, unclipped;
SSIM uses their data range, the larger of the two normalised images' ranges (not 1: before 2026-12-03 our SSIM used
1, so older runs' SSIM is not the leaderboard's); C_dist is |1 - cosine similarity| of the flattened images.
Unclipped, an almost empty target blows up, so MAE and E_dist means can be huge (as on the leaderboard):
`metrics.json` has the medians too. Validation during training is on the [0, 1] training normalisation of the
patches (SSIM there with data range 1).

## The leaderboard

The challenge ranks teams on 14 columns, one metric of one organelle each, by their Mean Position: SSIM, PCC, MAE,
E_dist and C_dist for nucleus and for mitochondria, SSIM and PCC for actin and for tubulin (`leaderboard.py`). So
nucleus and mitochondria are 10 of the 14 positions. Every evaluation's `metrics.json` has the 14 values
(`leaderboard`), and its log prints them. To rank our own runs the same way:

```bash
python3 -m validation.leaderboard runs/lmc2_screen_ref runs/lmc2_screen_loss    # CV folders: fold means, ensembles
python3 -m validation.leaderboard runs/<run>/eval_best runs/<other>/eval_best
```

It prints each column's position among them and the Mean Position, and warns when they weren't scored on the same
number of images.

`eval_best/` holds:

| File | What |
|---|---|
| `metrics.json` | overall, the baseline, per organelle, and per group of `eval_group_by` (study, modality, microscope, label, cell line, cell type, vendor, pixel size, defocus band); the window and stride used |
| `per_image.csv` | one row per image and organelle: metrics, baseline, metadata |
| `predictions/*.tif` | the first `save_predictions` predictions (one channel per organelle) |
| `panels/*.png` | input, prediction, target and their difference |

## Feature-space metrics (pretrained encoders)

The pixel metrics don't say whether a prediction *looks like* the organelle: a blurred prediction keeps a high PCC,
a sharp one with a filament a few pixels off loses on every metric. `features.py` also compares each prediction with
its target in the features of an encoder pretrained on fluorescence images: the ViT-S/16 of
[STED-FM](https://github.com/FLClab/STED-FM) (Bilodeau et al., Nature Methods 2026), trained as a masked autoencoder.
The idea is that of perceptual metrics (LPIPS, FID) with an encoder of our domain instead of ImageNet's.

| Metric | What | Better |
|---|---|---|
| `fm_cd` | cosine distance of the prediction's and the target's embeddings (224 px crops at the same place), mean over the crops | lower |
| `fm_tcd` | the same per 16 px patch token: local, LPIPS-like | lower |
| `fm_probe` | share of the prediction's crops a linear probe takes for the right organelle | higher |
| `fd` (per organelle) | Fréchet distance between predicted and target crop embeddings (FID's formula); compare runs on the same images | lower |
| probe (per evaluation) | logistic regression on the *targets'* embeddings, whole studies held out: balanced accuracy on held-out targets (ceiling), predictions, inputs (floor), confusion matrices | higher |

Each is also computed for the input used as the prediction (`baseline_*`). Crops with too little target foreground
(the training tiles' `fg_thresh` / `min_fg`) are left out. Details and references: the docstring of `features.py`.

**Encoders** (`fm_weights`, `--weights`). STED-FM's authors pretrained the same ViT-S on four datasets; each is a
preset, downloaded the first time it is named (276 MB, into `LMC_MODELS_DIR`, default `data/models/`; resumed where
the connection drops, checked against its MD5):

| `fm_weights` | Pretrained on | For us |
|---|---|---|
| `jump` | JUMP Cell Painting (cpg0016): cultured cells, each stain its own image: DNA, ER, RNA, actin + Golgi + membrane, mitochondria | **start here**: nucleus, mitochondria and actin are among its stains |
| `hpa` | Human Protein Atlas: confocal immunofluorescence, a protein next to nucleus and microtubule stains | the one with tubulin |
| `sted` | ~1M STED super-resolution images (STED-FM itself) | further from our images (super-resolution) |
| `sim` | structured-illumination (SIM) images | |
| `random` | nothing: the same ViT-S with random weights | the control: what the pretraining adds |

A checkpoint file works too (timm / MAE / torchvision / Lightning layouts, or a zip with one inside). Checkpoints are
read with `torch.load(weights_only=True)` (no code runs); the encoder is the checkpoint's `backbone.vit.*` (timm's
`vit_small_patch16_224`, one channel), the MAE decoder is left out. On STED-FM's weights our ViT gives exactly the
embeddings of timm's (checked: largest difference 0.0).

```bash
python3 -m validation.vit --check jump          # download once (on the server: before starting jobs in parallel)
#   ViT: patch 16, width 384, depth 12, 6 heads, MLP 1536, 1 input channel, pretrained at 224 px, ... 21.5M parameters
python3 -m validation.vit --convert jump data/models/jump_vits.pth    # optional: the encoder alone (87 MB)
```

Without internet on the machine: download `https://s3.valeria.science/flclab-foundation-models/models/mae-small-jump.zip`
elsewhere and put it into `LMC_MODELS_DIR` under that name.

**Scoring.** In a new run's final evaluation: `evaluation.fm_weights: jump` (or `--fm-weights jump`). Runs already
trained, without retraining (their test images predicted again, as their evaluation did, once for all the encoders
given; the files go into their `eval_<checkpoint>/`):

```bash
python3 -m validation.features --cv runs/lmc2_screen_ref runs/lmc2_screen_loss --weights jump random
python3 -m validation.features --run runs/<run> --weights jump hpa sted random       # which encoder transfers best
python3 -m validation.features --compare runs/<run a>/eval_best runs/<run b>/eval_best   # per encoder
python3 -m validation.features --compare runs/*/eval_best --weights jump        # one encoder only
```

Which encoder to trust: the one whose probe tells the organelles apart best on the targets (`targets` balanced
accuracy, the ceiling) and is furthest above `random`. Numbers of different encoders aren't on one scale: compare runs
within an encoder.

Files, one set per encoder (`<tag>`: `jump`, `random`, ... or the weights file's stem): `features_<tag>.json`
(overall, per organelle with `fd`, per study and modality, the probe), `features_<tag>_per_image.csv`,
`features_<tag>.npz` (the pooled embeddings of up to 16 crops per target); `metrics.json` gets the main numbers under
`features`. Settings (`evaluation.yaml`): `fm_weights`, `fm_pool` (`mean`, as STED-FM's own embedding, or `cls`),
`fm_crop` (224), `fm_pixel_um` (0 = native), `fm_mean` / `fm_std` (0 / 1: STED-FM was pretrained on [0, 1]),
`fm_batch`.

## Settings

In `configs/<experiment>/validation.yaml` and `evaluation.yaml`: `val_every`, `val_pairs`, `val_tiles_per_image`,
`best_metric`, `val_whole`, `n_samples`, `keep_every`; `eval_pairs`, `eval_z_mode`, `eval_stride`, `eval_window`,
`eval_whole`, `eval_batch`, `save_predictions`, `eval_group_by`. `eval_group_by` may also name `focus_band`: the
input slice's offset from the transmitted-light best focus (µm, or slices where the z step is unknown); refocusing
runs also write `focus_offset` and `focus_band` in `per_image.csv`.

`eval_window` is a window and its parameters: `hann` (the default), `{name: tukey, alpha: 0.5}`, `{name: hann,
flat: 0.4, power: 2}`, ... There are 22 windows plus any of `scipy.signal.windows` (`scipy:<name>`), and the
modifiers `flat`, `power`, `floor`, `shape` work on any of them; see the docstring of `windows.py`.

## Files

| File | What |
|---|---|
| `evaluate.py` | validation during training (`validate`, `score`, `validate_whole`) and the final evaluation (`evaluate`) |
| `metrics.py` | the metrics and their summaries per group |
| `fast_metrics.py` | the official metrics in torch (GPU), equal to `metrics.py` to ~1e-9: whole-image validation |
| `features.py` | feature-space metrics in a pretrained encoder (STED-FM's ViT-S: `jump`, `hpa`, `sted`, `sim`): per image, Fréchet distance, organelle probe; the `validation.features` command for trained runs |
| `vit.py` | a plain ViT that reads timm / MAE / torchvision / Lightning checkpoints; the encoder presets and their download; `validation.vit --check / --convert` |
| `refocus_diag.py` | the refocusing model's diagnostics every validation (refocus, focus, ω, panel) |
| `stitching.py` | whole-image prediction from overlapping tiles (`predict_image`), or in one padded pass (`predict_padded`) |
| `windows.py` | the blending windows, their parameters and modifiers, the `validation.windows` command |
| `figures.py` | sample grids and per-image panels |
