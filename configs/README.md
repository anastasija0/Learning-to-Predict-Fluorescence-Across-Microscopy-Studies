# `configs/`: experiment settings

Every experiment is a folder of YAML files. A run reads them in two layers:

1. **Section files** of the folder, which every experiment in it shares: `preprocessing.yaml`, `split.yaml`,
   `model.yaml`, `training.yaml`, `validation.yaml`, `evaluation.yaml`, and, where the experiment has them,
   `refocus.yaml`, `boost.yaml` and `vq.yaml`.
2. **The experiment file** you pass, e.g. `loss.yaml`. Its settings win over the section files, and its
   preprocessing rules are added after theirs.

Every setting, its default and its checks are in [`src/training/config.py`](../src/training/config.py). Each run
writes its final, merged settings to `<run folder>/config.yaml`, and evaluation, resuming and inference read that
copy.

```bash
python3 -m training.train --config configs/lmc2/loss.yaml               # one run
python3 -m training.cv --config configs/lmc2/loss.yaml --folds 5 --run-folds 0 1 2 --archs unet   # a CV
bash scripts/cv_lmc2.sh loss                                            # the same, as the screening runs it
```

| Folder | Data | What it is for |
|---|---|---|
| [`lmc2/`](lmc2/) | Light My Cells 2, 87 studies | **The main experiments of the report.** Split by study, 11 fixed test studies, one model for all four organelles. Each file changes one thing against `ref.yaml` or `loss.yaml` (table below). |
| [`pix2pix_baseline/`](pix2pix_baseline/) | LMC1 (S-BIAD1047, 30 studies) | The first baseline: pix2pix with a plain U-Net and the L1 loss, per organelle (`nucleus.yaml`, ...) or for all four (`all.yaml`). Each organelle file pins to training the studies that dominate it (nucleus: 25 and 26, 78% of its LMC1 images). `*_fov.yaml`: split by field of view instead of by study. |
| [`pix2pix_equivariant/`](pix2pix_equivariant/) | LMC1 | The same with D4-equivariant networks (`model.equivariant`), 16 or 32 fields (`*_eq32.yaml`), `*_robust*.yaml` with augmentation for unseen microscopes, and an Optuna search (`hpo_nucleus.yaml`). |
| [`refocus_pointwise/`](refocus_pointwise/), [`refocus_spectral/`](refocus_spectral/) | LMC1 | Latent refocusing: the network also learns to move between focal planes (pretraining, joint training, ablations). Exploratory; not in the report's main tables. |

## `lmc2/`: the screening steps

`bash scripts/cv_lmc2.sh <step>` trains a step's cross-validation. The default `MODE=screen` uses folds 0, 1 and 2
and 25 + 25 epochs; `MODE=full` uses the config's schedule (50 + 50 epochs). `ARCHS=pix2pix` or `ARCHS=unet`
chooses the architecture; the VQGAN steps (X–Xf) always train the VQGAN.

Each step has two scores, the mean of SSIM and PCC over the four organelles, averaged over folds 0–2: on each fold's
own validation studies and on the 11 test studies. They come from the PDF reports of `bash scripts/cv_lmc2.sh report`
and match the report's Table IV (which leaves out the boosting step G). **Compare a step only with the reference
trained in the same batch:** the two pix2pix trainings of `loss.yaml` scored 0.648 and 0.638 on test, see the
report's Table II.

| Step | File | Changes, against | Architecture | Validation | Test |
|---|---|---|---|---|---|
| A | `ref.yaml` | the reference: D4-equivariant U-Net, 16 fields (10.2M parameters), L1 loss | U-Net | 0.614 | 0.635 |
| B | `loss.yaml` | `ref` + (1 − SSIM) + (1 − PCC), weights 1:1:1: **the reference of every later step** | U-Net / pix2pix | 0.631 / 0.626 (0.619) | 0.654 / 0.648 (0.638) |
| C | `robust.yaml` | `ref` + organelle balance + photometric and scale augmentation | U-Net | 0.618 | 0.641 |
| D | `modality.yaml` | `ref` + the modality (BF / PC / DIC) as a FiLM input | U-Net | 0.614 | 0.633 |
| E | `eq32.yaml` | `ref` with 32 fields (40.8M) | U-Net | 0.620 | 0.642 |
| F | `plain.yaml` | `ref` without equivariance: the plain U-Net (54.4M) | U-Net | 0.599 | 0.622 |
| G | `boost.yaml` | a second boosting stage on top of `ref`'s runs | U-Net | – | 0.641 |
| H | `otf.yaml` | `loss` + transfer-function swap between studies | U-Net | 0.623 | 0.643 |
| I | `spectrum.yaml` | `loss` + radial power-spectrum loss | U-Net | 0.619 | 0.641 |
| J | `background.yaml` | `loss` + input divided by its polynomial illumination background | U-Net | 0.629 | 0.652 |
| K | `loss_eq32.yaml` | `loss` with 32 fields | U-Net | 0.631 | 0.654 |
| L | `flatfield.yaml` | `loss` + flat-field corrected input | pix2pix | 0.628 | 0.643 |
| M | `denoise.yaml` | `loss` + targets denoised by Noise2Void for training | pix2pix | 0.625 | 0.644 |
| N | `fourier.yaml` | `loss` + Fourier amplitude mixing of the input | pix2pix | 0.630 | 0.645 |
| O | `variance.yaml` | `loss` + L1 weighted by the target's local variance | pix2pix | 0.627 (ref. 0.619) | 0.646 (ref. 0.638) |
| P | `segmentation_mask.yaml` | `loss` + the input's foreground mask as a second input channel | pix2pix | 0.626 (ref. 0.619) | 0.647 (ref. 0.638) |
| Q | `lmsf_target.yaml` | `loss` + targets with their local background suppressed | pix2pix | 0.612 (ref. 0.619) | 0.632 (ref. 0.638) |
| R | `scale.yaml` | `loss` + every image resampled to 0.13 µm/px | pix2pix / U-Net | 0.643 / 0.644 | 0.655 / 0.655 |
| S | `fgdice.yaml` | `loss` + foreground-weighted L1 (×5) + soft Dice (0.5) | pix2pix | 0.621 | 0.643 |
| T | `msssim.yaml` | `loss` with MS-SSIM in place of SSIM | pix2pix | 0.613 | 0.633 |
| U | `seghead.yaml` | `loss` + a segmentation head (Otsu masks, BCE + Dice) | pix2pix | 0.626 | 0.640 |
| V | `fourierloss.yaml` | `loss` + 0.1 × complex Fourier loss | pix2pix | 0.628 | 0.645 |
| W | `gauss.yaml` | `loss` + targets denoised by a Gaussian (σ 1 px) for training | pix2pix | 0.624 | 0.637 |
| N1 | `wavelet_n1.yaml` | `loss` + Haar wavelet energy at the finest scale (1 extra input channel) | pix2pix | 0.627 (ref. 0.619) | 0.644 (ref. 0.638) |
| N2 | `wavelet_n2.yaml` | `loss` + the finest scale split into local mean, axial and diagonal energy (3 channels) | pix2pix | 0.626 (ref. 0.619) | 0.648 (ref. 0.638) |
| N3 | `wavelet_n3.yaml` | `loss` + wavelet energy at 2 scales (dilations 1 and 2) | pix2pix | not run | not run |
| N4 | `wavelet_n4.yaml` | `loss` + wavelet energy at 4 scales (dilations 1, 2, 4 and 8 px) | pix2pix | 0.626 (ref. 0.619) | 0.651 (ref. 0.638) |
| N4 + R | `wavelet_n4_scale.yaml` | N4 + every image resampled to 0.13 µm/px | pix2pix | 0.649 (ref. 0.619) | 0.663 (ref. 0.638) |
| N4 | `wavelet_n4_unet.yaml` | N4 on the U-Net | U-Net | 0.628 | 0.650 |
| N4 + R | `wavelet_n4_unet_scale.yaml` | N4 + 0.13 µm/px on the U-Net; retrained with the full schedule (`MODE=full`) as the final model | U-Net | 0.648; 0.655 with `MODE=full` | 0.665; 0.669 with `MODE=full` |
| X | `vqgan.yaml` | a VQGAN instead of the U-Net: `loss`'s reconstruction loss + LPIPS + codebook + adaptive GAN term | VQGAN | 0.561 | 0.581 |
| Xb | `vqgan_bn03.yaml` | `vqgan` with BatchNorm and the GAN term × 0.3 | VQGAN | 0.605 | 0.622 |
| Xc | `vqgan_bn01.yaml` | `vqgan` with BatchNorm and the GAN term × 0.1 | VQGAN | 0.606 | 0.616 |
| Xd | `vqgan_eq.yaml` | `vqgan_bn03` D4-equivariant (escnn, FSQ, 257 px patches, 1.2M parameters) | D4 VQGAN | 0.619 | 0.635 |
| Xe | `vqgan_fsq.yaml` | `vqgan_bn03` on FSQ: the plain control of `vqgan_eq` | VQGAN | – | – |
| Xf | `vqgan_eq16.yaml` | `vqgan_eq` with 16 regular fields instead of 8 | D4 VQGAN | – | – |

Other experiment files, without a 3-fold score in the report (–):
- `vqgan_eq_fourier50.yaml`: a D4 VQGAN with about 50M parameters and 0.1 × complex Fourier loss, fold 0 only;
- `sharpness.yaml`: `loss` on pix2pix + the input's sharpness (variance / mean) as a FiLM input;
- `unet_mask.yaml`: `loss` on the U-Net + the input's foreground mask as a second input channel.

The U-Net and VQGAN rows compare with the U-Net's `loss` (0.631 on validation, 0.654 on test). Its R, N4 and
N4 + R rows were trained on another machine or code version than that reference; the report's Table II marks them.

The other files of `lmc2/` are its section files:
- `split.yaml`: by study, 11 test studies, 5 pinned training studies, 5 folds stratified by modality;
- `evaluation.yaml`: 600 test planes, the organisers' normalisation, optional feature-space metrics;
- `model.yaml`, `training.yaml`, `preprocessing.yaml`, `validation.yaml`.

`combo`, which appears in the reports, has no config file.
