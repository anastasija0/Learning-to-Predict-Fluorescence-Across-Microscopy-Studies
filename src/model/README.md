# `model/`: pix2pix, the U-Net and the VQGAN

The networks and their training step. There is no command here: `training.train` builds the model of `arch` from
the config and trains it (see [`training/`](../training/README.md)).

- **`arch: pix2pix`**: generator + discriminator, GAN loss + `lambda_l1` x reconstruction loss.
- **`arch: unet`**: the same generator, the reconstruction loss alone. Everything else equal, the two differ only in
  the adversarial term: the comparison answers whether it helps (sharper images, but it can invent structures;
  pixel metrics such as SSIM / PCC often favour the regression: the perception-distortion trade-off).
- **`arch: vqgan`**: a VQGAN used as a translator: encoder, learned codebook, decoder, without skip connections,
  and a PatchGAN ([below](#the-vqgan-arch-vqgan); settings in the `vq` section).

- **Generator**: a U-Net (`unet_256` for 256 px patches) from one transmitted-light channel to one output channel
  per organelle of `data: organelles`. Tanh output, dropout in the middle decoder blocks.
- **Discriminator**: a 70×70 PatchGAN judging (input, target) pairs. With several organelles it judges each
  real (input, organelle) pair on its own, told which organelle by extra one-hot input channels.
- **Loss**: (pix2pix: GAN loss +) `lambda_l1` × the reconstruction loss, a weighted sum of L1, L2, 1 − SSIM and
  1 − Pearson (`losses.py`; L1 alone by default). Adam, constant learning rate for `epochs`, then a linear decay to
  0 over `epochs_decay` (or `cosine` / `plateau`, `training.yaml`). A missing target (most fields of view have only
  some organelles) is masked in every term: it changes nothing.
- **Prediction**: eval mode (no dropout); several trained models (the folds of a CV) as one: `Ensemble`.

## The D4-equivariant variant (`model.equivariant: true`)

A transmitted-light image rotated by 90° or mirrored is just as likely as the original, and its fluorescence image
is the same rotation of the original's. The equivariant pix2pix builds that symmetry into the networks
(`equivariant.py`, [escnn](https://github.com/QUVA-Lab/escnn)), instead of only showing it in augmentations:

- **Generator**: the same U-Net (strided down convolutions, skips, transposed path, dropout in the middle decoder
  blocks, tanh), but every feature map is a set of *regular fields* of the group (8 channels each for D4, that the
  group permutes), and every layer commutes with the group: `R2Conv` (3×3, odd kernels), `InnerBatchNorm`,
  pointwise nonlinearities, `FieldDropout`, bilinear `R2Upsampling` to the skip's exact size, `tensor_directsum`
  for the skips. Its last convolution maps to one *trivial* field (one plain channel) per organelle. Rotating or
  mirroring the input then rotates or mirrors the output, exactly (to 1e-7, see `tests/test_equivariant.py`).
- **Discriminator**: the same conditional PatchGAN, equivariant up to its last layer, then `GroupPooling` (max
  over each field) and a 1×1 convolution to one logit per patch: its mean logit is *invariant*.
- **Size**: the number of fields is fitted so each network has the baseline's parameters (±10%): with 4 organelles
  at 257 px, G has 37 fields (54.55M params, the baseline U-Net 54.41M) and D 37 fields (2.763M vs 2.769M).
  `eq_fields` / `eq_d_fields` set them by hand: the LMC2 configs use `eq_fields: 16` (10.2M parameters), and 32
  fields give 40.8M.
- **Exact sizes**: a stride-2 convolution keeps the 90° rotations exact only on an odd input, so patches are
  2^depth·m + 1 px: 257 (depth 8, bottleneck 2×2), 129, 65, 33. At even sizes the sampling grid is off-centre and
  equivariance is only approximate (relative error 0.16 at 256 px against 1e-7 at 257). The log warns when
  `patch_size` isn't exact; whole images are padded to the next exact size (`eval_whole`, `inference.predict`).
- **Groups**: `group: D4` (rotations by 90° and mirrors, the default), `C4` (rotations only), `C8` / `D8` (also
  45°: only approximate on a pixel grid, 0.22 relative error for a 45° rotation; their 90° elements stay exact).
- **Inference**: `G.export()` turns the generator into plain PyTorch (`Conv2d`, `BatchNorm2d`, ...) with the
  same outputs, and faster; `predict` uses it (`eq_export`), re-exported whenever the weights changed.
- **Cost**: matching the baseline's *parameters* gives about 4.6× its channels (each parameter is shared by the 8
  group elements), so about 12× its FLOPs: a training step took 16.6× the baseline's on CPU (width 16, batch 2,
  257 vs 256 px), and escnn expands each filter to a plain one (8× the parameters) at every training forward.
  Matching its *FLOPs* instead (`eq_fields: 11` at full width, about 1/9 of the parameters) took 2.1×.

The losses, masking and schedules are the baseline's: only the two networks change. escnn is installed apart, as in
`docker/Dockerfile` (`pip install --no-deps escnn==1.0.11 && pip install lie-learn pymanopt autograd joblib`;
`--no-deps` skips py3nj, which needs a Fortran compiler and is only for 3D groups). Without escnn, everything but
`equivariant: true` works as before. Experiment: `configs/pix2pix_equivariant/` (patch 257).

## Refocusing in the latent space (`refocus.enabled: true`)

A transmitted-light image doesn't determine its refocused versions (the camera loses the phase), so refocusing
isn't a function on images. `refocus.py` instead trains the equivariant encoder E so that refocusing by δ µm acts
on its features as R(δ) = exp(δA), A skew-symmetric: rotations in planes of pairs of features.

- **R(δ), pointwise** (`refocus.operator: pointwise`): at every level (skips included, unless
  `rotate_skips: false`), about `inv_frac` of the regular fields stay as they are, the others pair up, and each
  pair of *whole fields* (a, b) turns by ω·δ at every pixel: a' = cos(ωδ) a − sin(ωδ) b, b' = sin(ωδ) a + cos(ωδ) b.
  Mixing whole copies of the same representation commutes with the group, so everything stays D4-equivariant. One
  learned, signed ω per pair and level, initialised log-uniform in [`omega_min`, `omega_max`] × 4^−level.
- **R(δ), spectral** (`refocus.operator: spectral`): Fresnel propagation is diagonal in Fourier space, so each
  pair of fields becomes a complex field a + ib (channel by channel), reflect-padded by `pad_frac` of each side on
  all sides, multiplied after an FFT by exp(i·δ·ω_j(|f|)), and cropped back. ω_j(|f|) = α_j |f|² + MLP(|f|)_j on a
  physical frequency grid: |f| in cycles/µm from each input's pixel size times the level's stride (2^(level+1)),
  so one ω function serves every level (`spectral_per_level` for one each). α_j starts at −πλ/n (paraxial
  Fresnel, `wavelength_um` 0.55, `refractive_index` 1.33; `alpha_jitter` spreads it), the MLP's last layer at
  zero, so training starts from the physics. `spectral_exact`: the non-paraxial 2π(sqrt((n/λ)² − f²) − n/λ),
  evanescent frequencies zeroed. `fixed_physics`: ω frozen at the physics' (the learned-vs-fixed ablation).
  A radial multiplier keeps 90° rotations and flips exact on any square grid, even sizes and the Nyquist
  frequency included (tested). Inputs without a pixel size (8% of LMC1's pairs, mostly study 27) use one learned
  pixel size (`unknown_pixel_um` at the start): pixel units with a free α for them. It costs about 40% more per
  step than the pointwise operator on CPU.
- **Focus head**: bottleneck → group pooling → global average → MLP → ẑ, the input's offset from the best focus
  (invariant).
- **Decoders**: D_fluo, the equivariant U-Net's decoder (one output per organelle), and D_BF, a lighter one
  (`bf_width` of its fields, the same skips) predicting a bright-field image.
- **Training** (`training.stage`): `pretrain_refocus` trains E, R, D_BF and the focus head on
  L_refocus = L1 + `w_ssim`·(1 − SSIM) of D_BF(R(δ)·E(I_z)) against I_{z+δ} and L_focus = SmoothL1(ẑ, z), with
  no fluorescence labels; `joint` trains everything and adds the baseline's fluorescence losses (GAN + masked L1,
  unchanged) on D_fluo(R(−z_used)·E(I_z)), z_used being the true z for `teacher_forcing_steps` steps (where it is
  known), then ẑ (detached, `detach_zhat`). `--init-from runs/<pretrain run>` starts joint from a pretraining.
  Optional: latent consistency (`lambda_cons`), modality FiLM in E and D_BF (`modality_film`).
- **Prediction**: E → ẑ → R(−ẑ) → D_fluo is the generator's forward, so validation, whole-image evaluation and
  `inference.predict` refocus; it exports to plain PyTorch like the equivariant U-Net.
- **Units**: z is measured from the transmitted-light best focus (organisers' tables); where that is unknown the
  focus loss and teacher forcing skip the slice. Stacks without a physical z step, or with a placeholder one
  (`placeholder_z_steps`, the 1.0 µm of studies 1, 5, 6, 7, 25, 26), count in slices times a learned per-study
  scale (`unit_scale_init`). On LMC1: 2574 stacks, 2059 of them with the learned scale, 1517 without a best focus.

Diagnostics every validation (`validation/refocus_diag.py`): refocus L1 / SSIM within validation stacks against the
input-as-prediction L1, ẑ-vs-z error and scatter, ω histograms per level with a warning when they collapse, and a
panel (`<run>/refocus/`; for the spectral operator ω_j(|f|) against the physics' instead of histograms).
Experiments: `configs/refocus_pointwise/` (`pretrain.yaml`, `joint.yaml`, `no_skip_rotation.yaml`) and
`configs/refocus_spectral/` (`pretrain.yaml`, `joint.yaml`, `fixed_physics.yaml`). The refocus settings are in its `refocus.yaml`; `python3 -m training.train --help` lists
them with their defaults.

## The VQGAN (`arch: vqgan`)

The approach of the Light My Cells 2024 winner (Le & Lundberg: one simplified VQGAN per organelle) and of VQ-I2I
(Chen et al. 2022): the transmitted-light image is encoded, every f×f patch of it replaced by the nearest of a set
of learned codes, and the codes decoded to the fluorescence. `vqgan.py`'s docstring maps each part to the
paper it follows.

- **Generator** (`vqgan.py`, Esser et al. 2021, Table 7): `conv → m × {residual blocks, downsample} → residual,
  self-attention, residual block → GroupNorm, swish, conv` to `z_channels`; a 1×1 projection to the codes'
  dimension; the quantizer; a 1×1 projection back; the mirror-image decoder (one more residual block per level,
  nearest-neighbour upsampling + conv); tanh. No skip connections: everything the decoder sees went through the
  codebook. f = 2^(len(`ch_mult`) − 1): 4 by default (Rombach et al.: 4–16 trade detail for compression; the
  leaderboard scores pixels), a 64×64 grid of codes per 256 px patch. With the defaults (width 64) and 4 organelles:
  14.4M parameters (VQGAN's width 128: 56.1M), the discriminator 2.8M. Measured on the server's CPU, one 256 px
  patch takes 0.72 s forward against 0.07 s for the plain U-Net (54.4M): its residual blocks run at full
  resolution, where the U-Net halves the image at once. Expect steps several times slower than the U-Net's.
- **Quantizer** (`quantize.py`): `quantizer: vq`, a codebook of `codebook_size` codes (VQ-VAE, van den Oord et al.
  2017) with the codebook loss ‖sg[z] − e‖² + `beta`·‖z − sg[e]‖² (or, `ema` > 0, the codes as moving averages of
  their features, VQ-VAE appendix); `code_dim` 32 and `l2_norm` (ViT-VQGAN, Yu et al. 2021: factorised,
  l2-normalised codes, more of the codebook in use); the gradient through the lookup by the rotation trick
  (`estimator: rotation`, Fifty et al. 2024) or straight-through (`ste`). Or `quantizer: fsq`, finite scalar
  quantization (Mentzer et al. 2023): `len(fsq_levels)` channels bounded by tanh and rounded, an implicit codebook
  of prod(levels) codes, no loss, nothing to collapse. The share of the codebook a batch uses and its perplexity are
  logged (`vq_usage`, `vq_perplexity` in `metrics.csv`): a usage falling towards 0 is codebook collapse.
- **Loss** (Esser et al. eq. 4–7): the run's reconstruction loss (`loss_l1`, `loss_ssim`, …, masked as everywhere)
  + `lpips` × LPIPS + `codebook_weight` × the VQ loss + `disc_weight` × λ × the GAN loss, with
  λ = ‖∇L_rec‖ / (‖∇L_GAN‖ + 10⁻⁶) at the decoder's last layer (`adaptive`), so neither term's gradient swamps the
  other's. For the first `disc_start` epochs there is no GAN term and the discriminator doesn't train ("at least one
  epoch; longer warm-ups reconstruct better").
- **LPIPS** (`perceptual.py`, Zhang et al. 2018): VGG16 features of five layers, unit-normalised over the channels,
  their squared differences weighted by LPIPS's learned 1×1 weights (v0.1), averaged; each organelle channel on its
  own, repeated to RGB; only the real targets. It matches the `lpips` package to the last digit (checked on the
  server). The weights (VGG16 528 MB, LPIPS's 7 KB) live in the folder of the machine setting `LMC_TORCH_HOME`
  (`.env`; else `$TORCH_HOME` or `~/.cache/torch`), downloaded on first use. On the RCP server it is
  `/mnt/lib/scratch/gduric/torch_home`, already filled; pods read it as `/scratch/gduric/torch_home` (their job
  script rewrites the `LMC_` paths), so they need no internet. Elsewhere: `python -m model.perceptual` once on a
  machine with internet. Not needed to predict.
- **Discriminator**: the pix2pix PatchGAN (`ndf`, `d_layers`, `norm`, `gan_mode`), shown each real target channel
  with which organelle it is and (`disc_conditional`, default) the input, as pix2pix's; `disc_conditional: false`
  judges the target alone, as VQGAN's.
- **Tiles**: GroupNorm normalises each tile with its own statistics, so overlapping tiles of an image can differ at
  their seams (Buglakova et al. 2025); the Hann blending hides most of it, `norm: batch` avoids it. Patches must be
  divisible by f (256, not 257; the equivariant variant: 2^m k + 1, below); `eval_whole` isn't supported (predict in
  tiles).
- **One file per CV**: the generator's forward is the image alone and traces: `python -m inference.bundle
  runs/<cv>` packs a VQGAN CV like the U-Nets' (tested, with a codebook larger than one search chunk).
- **Not combined with**: `meta_features`, boosting, refocusing (the config refuses them).

Experiment: `configs/lmc2/vqgan.yaml`, `bash scripts/cv_lmc2.sh vqgan` (step X, against `loss`);
`vqgan_bn03` / `vqgan_bn01`: BatchNorm and the GAN term x 0.3 / 0.1.

### The D4-equivariant VQGAN (`arch: vqgan` + `model.equivariant: true`)

[`vqgan_equivariant.py`](vqgan_equivariant.py): G(g·x) = g·G(x) for the 8 rotations and reflections (`model.group`),
the plain VQGAN's layout with escnn layers on regular fields, as the equivariant U-Net's (its docstring has the
op-by-op table):

- **Layers**: `R2Conv` 3×3 / 1×1; swish pointwise; `norm: group` = GroupNorm over groups of whole fields, one affine
  weight per field shared by its 8 copies; `norm: batch` = `InnerBatchNorm`; stride-2 `R2Conv` down, bilinear
  (`align_corners`) to 2n − 1 + `R2Conv` up; attention with 1×1 `R2Conv` q, k, v and projection, no positional
  encoding; a 1×1 `R2Conv` to one trivial field per organelle.
- **Quantizer** (`quantizer`): `fsq` (default in `vqgan_eq.yaml`) = FSQ with one level per field, shared by its 8
  copies: elementwise, so equivariant; `vq` = an orbit codebook: `codebook_size` base codes of `code_dim` / 8 fields,
  each in its 8 permuted copies, nearest of the 8K; the codebook loss (or EMA update) sees the feature un-permuted.
- **Exactness**: on odd sizes only, so patches are 2^m k + 1 (257 for f = 4: 257 → 129 → 65; the config checks it).
  Measured in float32 (`tests/test_vqgan_equivariant.py`, all 8 elements): encoder ≤ 4e-6, both quantizers exact
  (≤ 6e-8), the whole generator ≤ 8e-6 at 33 px; the plain VQGAN 1.4-1.6. At 257 px a latent value on an FSQ rounding
  boundary can switch (1 of 169 000 values for one element: a local 3e-2 error).
- **Width** (`eq_fields`): 8 regular fields = 64 channels, the plain width and its FLOPs, 1.20M parameters (0.09x
  the plain 14.13M); 16 fields = 128 channels, 4.81M (0.34x), ~4x the FLOPs; 0 = matched parameters, 27 fields
  (13.68M, 0.97x), ~11x the FLOPs. escnn rebuilds every filter at each training forward: on an A100, 8 fields
  trained at ~505 s per epoch of 500 x 16 patches against ~280 s for the plain VQGAN (1.8x, as the equivariant
  U-Net's 2.1x above).
- **Unchanged**: the PatchGAN (plain), LPIPS, the losses, the training step, the D4 augmentation of the patches.
  Predictions use `export()` (plain PyTorch, traces into the bundle).

Experiment: `configs/lmc2/vqgan_eq.yaml` (`bash scripts/cv_lmc2.sh vqgan_eq`) against `vqgan_fsq.yaml`, the same
plain VQGAN on FSQ: what the built-in equivariance adds. `vqgan_eq16.yaml` is `vqgan_eq` with 16 fields: does width close its PCC gap to the U-Net?

## Metadata conditioning (`model.meta_features`)

The generator can be told what the input's file says about its acquisition: pixel size, z step, objective
magnification and NA, immersion, refractive index, microscope, detector, exposure, the image's sharpness, the
modality (`python3 -m preprocessing.metadata --dataset lmc1` lists them and how much of the catalog has each).
Each is encoded (numbers standardised, with an "unknown" flag; names one-hot, with an "unknown" slot), fitted on the
run's training set and kept in its `config.yaml` (`meta_encoder`). FiLM layers ([`conditioning.py`](conditioning.py))
scale and shift every encoder level and decoder block with it: per channel in the plain U-Net, per regular field in
the equivariant one (which stays equivariant). Their last layer starts at zero: a new network ignores the
metadata until it learns to use them. `meta_drop` (default 0.1) hides each value at random during training, so the
model copes with unknown ones; with a split by study, names (microscope, objective) are mostly new on the
validation and test studies, numbers carry over. Only the input's metadata are used (what a test image's own file
says); `inference.predict` reads them from the file's OME-XML. Not with `refocus.enabled` (it has
`modality_film`).

## Boosting (`boost.prev`, [`boost.py`](boost.py))

A boosting stage is a new generator G_k trained on the usual losses of F_k = F_{k-1} + 2ν·G_k(x, F_{k-1}(x)), the
previous stages F_{k-1} frozen (in eval mode). G_k's last layer starts at zero, so F_k starts as F_{k-1}; with
`boost.prev_input` it has two input channels (the image and F_{k-1}). training.cv chains the stages
(`boost.stages`, see [`training/`](../training/README.md)).

## Settings

In `configs/<experiment>/model.yaml` (or as flags, e.g. `--ngf 32`):

| Setting | Default | What |
|---|---|---|
| `ngf`, `ndf` | 64, 64 | widths of the generator and the discriminator |
| `unet_depth` | 0 | U-Net depth; 0 = log2(patch_size), a 1×1 bottleneck |
| `d_layers` | 3 | discriminator layers (3 = 70×70 PatchGAN) |
| `norm` | `batch` | `batch` or `instance` normalisation |
| `dropout` | true | dropout 0.5 in the middle decoder blocks |
| `gan_mode` | `vanilla` | `vanilla` (BCE, as the paper) or `lsgan` |
| `arch` | `pix2pix` | `pix2pix`, `unet` (the generator alone on the reconstruction loss) or `vqgan` (below) |
| `lambda_l1` | 100 | pix2pix: weight of the reconstruction loss |
| `loss_l1`, `loss_l2`, `loss_ssim`, `loss_pcc` | 1, 0, 0, 0 | the reconstruction loss's terms (e.g. `loss_ssim 0.84 loss_l1 0.16`, Zhao et al. 2017) |
| `loss_msssim`, `loss_grad`, `loss_dice` | 0, 0, 0 | more terms (`losses.py`): multi-scale SSIM, gradient difference, soft Dice of the prediction against the target's Otsu mask (a shape term) |
| `loss_spectral`, `loss_complex_fourier` | 0, 0 | Fourier terms (`spectral.py`): L1 between the log radial power spectra of the standardised patches (sharpness, not position), and feat/vqgan's normalised complex error per ring (its runs: `loss_complex_fourier 0.1`) |
| `l1_mode` | standard | `foreground`: the L1 term over each target patch's foreground only (above its Otsu threshold, computed for the batch on the GPU: `losses.otsu_foreground`) |
| `loss_fg_weight` | 0 | k: L1 / L2 weigh the target's Otsu foreground 1 + k, the background 1 |
| `dice_tau` | 0.125 | `loss_dice`'s sigmoid softness, a share of each target's foreground-background contrast |
| `seg_head`, `loss_seg`, `seg_gate` | false, 1, 0 | a segmentation head (`seghead.py`): one mask output per organelle more, trained on the targets' Otsu masks (BCE + Dice, x `loss_seg`); `seg_gate` g > 0: predictions x mask^g at inference |
| `equivariant` | false | the D4-equivariant generator (and, for pix2pix, invariant discriminator) (above); false = the baseline, unchanged |
| `group` | `D4` | `D4`, `C4`, `C8` or `D8` |
| `eq_kernel` | 3 | kernel size of the equivariant convolutions (odd) |
| `eq_fields`, `eq_d_fields` | 0, 0 | regular fields in the first level of G and D; 0 = fitted to the baseline's parameters |
| `eq_export` | true | predict with the generator exported to plain PyTorch |
| `meta_features` | [] | the input's metadata the generator is conditioned on (FiLM), e.g. `[modality, pixel_size, objective_na]` |
| `meta_hidden`, `meta_drop` | 64, 0.1 | hidden units of the metadata MLP; chance each value is hidden in training |

The VQGAN's settings are a section of their own, `vq.yaml` in an experiment folder (`vq:` in a single file or a
run's file, `--vq-<setting>` as flags):

| Setting | Default | What |
|---|---|---|
| `ch`, `ch_mult` | 64, [1, 2, 4] | width of the first level and each level's multiple of it; f = 2^(len(ch_mult) − 1) |
| `res_blocks` | 2 | residual blocks per level (the decoder has one more) |
| `attention` | true | a self-attention block in the middle of the encoder and the decoder, at the lowest resolution |
| `norm` | group | `group` (VQGAN's) or `batch` (no seams between tiles) |
| `dropout` | 0.0 | dropout in the residual blocks |
| `z_channels` | 64 | channels of the encoder's output and the decoder's input |
| `quantizer` | vq | `vq` (a learned codebook) or `fsq` (finite scalar quantization) |
| `codebook_size`, `code_dim` | 8192, 32 | vq: codes and their dimension (low: factorised codes) |
| `l2_norm` | true | vq: l2-normalised features and codes (cosine similarity) |
| `beta` | 0.25 | vq: weight of the commitment loss |
| `ema` | 0.0 | vq: decay of the codes' moving averages (0.99 in VQ-VAE); 0 = the codebook loss |
| `estimator` | rotation | vq: `rotation` (the rotation trick) or `ste` (straight-through) |
| `fsq_levels` | [8, 8, 8, 6, 5] | fsq: values per channel (~2^14 codes) |
| `codebook_weight`, `lpips`, `disc_weight` | 1.0, 1.0, 1.0 | weights of the VQ loss, LPIPS and the GAN term |
| `disc_start` | 5 | epochs before the GAN term and the discriminator start |
| `adaptive` | true | the adaptive λ of the GAN term (false: 1) |
| `disc_conditional` | true | the discriminator also sees the input |
| `eq_fields` | 8 | with `model.equivariant`: regular fields of the first level (8 = 64 channels); 0 = matched parameters |

Learning rate, epochs and mixed precision are in `training.yaml`.

## Files

| File | What |
|---|---|
| `networks.py` | `UNetGenerator`, `PatchDiscriminator`, weight initialisation, `GANLoss` |
| `refocus.py` | `PointwiseRefocus` and `SpectralRefocus` (R, with `OmegaFunction`), `FocusHead`, `ModalityFiLM`, `EquivariantDecoder` (D_BF), `RefocusGenerator` and its export, `RefocusPix2Pix` (both stages' training step) |
| `equivariant.py` | `EquivariantUNet`, `EquivariantPatchD`, their export to plain PyTorch, exact sizes (`valid_size`, `next_valid_size`), sizing to the baseline (`fit_fields`), `build` |
| `losses.py` | the masked reconstruction loss: L1, L2, SSIM, Pearson, MS-SSIM, gradient, soft Dice, the Fourier terms; foreground weighting and `l1_mode`; Otsu's threshold on the GPU |
| `spectral.py` | radial Fourier operations: the transfer-function swap between the patches of a batch (`preprocessing.aug_otf`), the radial power-spectrum loss (`loss_spectral`) and feat/vqgan's complex Fourier loss (`loss_complex_fourier`) |
| `seghead.py` | `MaskedGenerator` (the mask outputs of `seg_head`), the mask targets and their loss, `predict_masks` |
| `loss_check.py` | `python -m model.loss_check --tiff ...`: every loss term and the challenge's metrics on degraded copies of real targets, and which prediction each loss converges to when the organelle's position or presence is uncertain |
| `n2v_check.py` | `python -m model.n2v_check --synthetic` (or `--tiff ...`): is Noise2Void (`denoise.py`) doing its job: PSNR against the clean image, J-invariant loss, blind-spot check, checkerboard, residual correlation |
| `base.py` | what all models share: the generator (plain or equivariant) and, for pix2pix, the discriminator, optimiser, lr schedules, `train_batch`, `predict` (with the exported equivariant generator), checkpoints, `Ensemble` |
| `pix2pix.py` | `Pix2Pix`: the GAN training step (`adversarial_step`, also used by refocusing's joint stage); `build_model` (older name of `model.build`) |
| `unet.py` | `UNet`: the generator on the reconstruction loss alone |
| `conditioning.py` | `MetaFiLM`: scales and biases from the metadata vector, per channel or per regular field |
| `boost.py` | `BoostedGenerator` (a boosting stage on top of the frozen chain before it) and its export, loading a previous stage |
| `vqgan.py` | `Encoder`, `Decoder` (residual and self-attention blocks), `VQGANGenerator`, `VQGAN`: the training step with LPIPS, the VQ loss and the adaptive GAN weight |
| `quantize.py` | `VectorQuantizer` (codebook or EMA, factorised l2-normalised codes, straight-through or the rotation trick), `FSQ`, `nearest` |
| `vqgan_equivariant.py` | `EquivariantVQGANGenerator` (escnn), `FieldFSQ`, `OrbitVQ`, `FieldGroupNorm`, `export()`; sizing to the plain generator |
| `perceptual.py` | `LPIPS` (VGG16 + LPIPS's learned weights), `PerceptualLoss` (masked, per channel); `python -m model.perceptual` downloads the weights |
| `__init__.py` | `build(cfg, device, log)`: `RefocusPix2Pix` with refocus.enabled, else `UNet`, `Pix2Pix` or `VQGAN` by `arch` |
