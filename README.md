# Learning to Predict Fluorescence Across Microscopy Studies

*CS-433 Machine Learning, Project 2 (ML for Science), EPFL, fall 2026, in collaboration with Daniel Sage's group at
the Biomedical Imaging Laboratory. Andrea Arsenijević, Gordan Đurić, Anastasija Stojanović.*

This page summarises the project report and explains how to reproduce it. Every folder has its own README with the
commands and options of its part.

**In short.** From a single transmitted-light image (bright field, phase contrast or DIC) at any focal plane, we
predict the best-focused fluorescence images of nuclei, mitochondria, tubulin and actin. We test on microscopy
studies never seen in training. Our best model scores 0.669 on 11 held-out studies; copying the input scores 0.102.
It is a D4-equivariant U-Net trained on L1 + SSIM + PCC, with images resampled to one physical pixel size and
multiscale Haar texture channels. The score is the mean of SSIM and PCC over the four structures.
- **Helped:** rotation and reflection equivariance and a loss matched to the metric, more than extra capacity or a
  discriminator. Physical scale and texture channels helped when combined.
- **Did not help:** intensity corrections, denoised targets and shape-aware losses.

## Task and data

Fluorescence microscopy shows where specific cell structures are. However, only a few structures can be labelled at
once, and repeated excitation light harms live cells. Virtual staining instead predicts the fluorescence from a
label-free image. The first task of Light My Cells 2 (LMC2) is a multi-output image regression: one transmitted-light
plane in, four best-focus fluorescence images out.

The [LMC2 dataset](https://doi.org/10.1038/s41597-026-07004-w) holds 2,743 paired fields of view (FOVs) from 87
studies, with 57,119 input planes: 32,852 BF, 13,855 PC and 10,412 DIC. Several focal planes of an FOV share the same
targets, so we split by study. The scores therefore measure transfer to new labs, microscopes and cell lines.

The exploratory analysis shaped three parts of the pipeline:
- **Missing targets.** Nuclei are labelled in 95.5% of FOVs, mitochondria in 50.5%, actin in 23.6% and tubulin in
  19.4%. One network predicts all four, with a loss masked to the targets each FOV has.
- **Two giant studies.** Studies 25 and 26 hold 44.9% of the FOVs (panel a). We sample each study in proportion to
  the square root of its size.
- **Different pixel sizes.** A 257-pixel patch covers 16.7–41.8 µm of specimen (10th–90th percentile; panel b), so
  the same filter sees different structures in different studies. We resample every image to 0.13 µm/px, so a
  257-pixel patch covers about 33.4 µm.

![Paired fields of view per study by modality, and the cumulative distribution of the physical width of a 257-pixel patch](assets/eda_overview.png)

*Exploratory analysis of LMC2. (a) Paired FOVs per study, by modality. (b) Cumulative distribution of the physical
width of a 257-pixel patch. Drawn from the catalogue by [`scripts/eda_figures.py`](scripts/eda_figures.py).*

Each plane is normalised by its 1st and 99.8th percentiles. Pairs with a constant or nearly empty plane are dropped
after the split. Training patches come from 512-pixel tiles where the target has signal.

## Methods

- **Baselines.** The input copied to all four outputs, and an eight-level U-Net (54.4M parameters).
- **D4 equivariance.** Rotating or mirroring the input should rotate or mirror the prediction. Steerable convolutions
  ([escnn](https://github.com/QUVA-Lab/escnn)) build this symmetry into the U-Net exactly, with 16 regular fields
  (10.2M parameters) or 32 (40.8M). One variant also conditions on the modality (FiLM).
- **Objectives.** We started with L1, then used L_mix = L1 + (1 − SSIM) + (1 − PCC), averaged over the available
  targets. We also tested foreground weighting with Dice, an auxiliary mask head, Fourier and radial-spectrum
  penalties, MS-SSIM, a conditional PatchGAN (pix2pix, 100·L_mix + L_adv), a VQGAN, and a D4 VQGAN with finite
  scalar quantisation (FSQ).
- **Representation.** Besides physical-scale resampling, the N4 representation appends undecimated Haar detail
  energy at dilations of 1, 2, 4 and 8 pixels to the input. This gives five channels that cover 0.13–1.04 µm after
  resampling.
- **Corrections.** Flat-field and quadratic background division, Fourier amplitude mixing, radial profile exchange,
  and Noise2Void or Gaussian denoising of the training targets.

![Final model: the input plane is resampled, four Haar energy maps are appended, and an eight-level D4-equivariant U-Net predicts one output per structure](assets/architecture.png)

*Final model. Each plane is resampled to 0.13 µm per pixel, and four D4-symmetrised Haar energy maps (dilations 1,
2, 4 and 8 pixels) are appended. An eight-level D4-equivariant U-Net maps the five channels to one output per
structure; outputs without a measured target are left out of the loss. The decoder mirrors the encoder. The input
and the predicted nuclei are those of the phase-contrast example under [Results](#results).*

**Protocol.**
- **Split.** 11 fixed test studies; five large studies always in training; the other 71 dealt into five validation
  folds stratified by modality. Each configuration was trained once on each of folds 0–2. Training, early stopping
  and checkpoint selection use only the training and validation studies; the test studies are only scored.
- **Optimisation.** Adam (learning rate 2·10⁻⁴, β₁ = 0.5), batches of 16 patches, 8,000 patches per epoch, mixed
  precision.
- **Screening runs.** 25 epochs at a constant learning rate, then up to 25 epochs of linear decay.
- **Final configuration.** 50 + up to 50 epochs. Early stopping on the smoothed validation score ended the three
  folds after 57, 61 and 58 epochs. The kept checkpoint is the epoch with the best score on 48 whole validation
  images.

**Score.** Predictions are mapped back to each image's native grid. As in the official evaluation, the prediction
and the raw target are each normalised by their own 2nd and 99.8th percentiles. S is the mean of SSIM and PCC over
the four structures, each averaged over its available targets. Test scores use a fixed sample of 600 of the 2,849
test planes, with 1,409 targets. Two trainings of the same pix2pix configuration differed by 0.010, so we treat
smaller differences as noise.

## Results

**Table 1.** Validation and test scores, mean of folds 0–2. Parameter counts exclude the discriminator; "mixed" is
L_mix.

| Model | Params | Val. | Test | Test, folds 0/1/2 |
|---|---|---|---|---|
| Input copied | – | – | .102 | – |
| U-Net, L1 | 54.4M | .599 | .622 | .622/.620/.624 |
| D4 U-Net, L1 | 10.2M | .614 | .635 | .629/.647/.629 |
| D4 U-Net, mixed | 10.2M | .631 | .654 | .654/.662/.646 |
| … with 32 fields | 40.8M | .631 | .654 | .657/.667/.636 |
| … with a PatchGAN (pix2pix A) | 10.2M | .626 | .648 | .643/.657/.645 |
| Three-model mean¹ | – | – | .659 | – |
| VQGAN | 14.4M | .561 | .581 | .579/.583/.582 |
| D4 VQGAN, FSQ | 1.2M | .619 | .635 | .634/.633/.639 |
| D4 U-Net, mixed, N4 + scale | 10.2M | .648 | .665 | .658/.671/.667 |
| … with the full schedule: **final model** | 10.2M | .655 | **.669** | .671/.670/.665 |

¹ Predictions of the three fold models of the mixed-loss D4 U-Net, averaged before scoring. All other rows are means
of the folds' scores.

**Table 2.** Ablations: mean paired difference in test score (ΔS, modified minus reference) over the three folds.

| Modification | Reference | ΔS |
|---|---|---|
| *Physical scale and texture* | | |
| Resample to 0.13 µm | A | +0.007 |
| Haar energy N4 | B | +0.013 |
| Add scale to N4 | B + N4 | +0.013 |
| Add scale to N4 | U + N4 | +0.016 |
| *Intensity corrections and target denoising* | | |
| Quadratic background | U | −0.002 |
| Flat-field correction | A | −0.005 |
| Fourier amplitude mixing | A | −0.003 |
| Radial profile exchange | U | −0.011 |
| Noise2Void targets | A | −0.004 |
| Gaussian targets | A | −0.011 |
| *Shape and frequency objectives* | | |
| Foreground weight + Dice | A | −0.005 |
| Complex Fourier loss | A | −0.003 |
| Auxiliary mask head | A | −0.009 |
| Multiscale SSIM | A | −0.015 |
| Radial spectrum loss | U | −0.013 |
| *Conditioning and sampling* | | |
| Modality via FiLM | U_L1 | −0.001 |
| Augmentation + balancing | U_L1 | +0.006 |
| Augmentation + balancing | U | 0.000 |

U and U_L1 are the mixed-loss and L1 D4 U-Nets. A and B are two trainings of the same pix2pix configuration (0.648
and 0.638). [`configs/`](configs/README.md#lmc2-the-screening-steps) lists every configuration with its file and test
score.

**What the experiments show.**
1. **Architecture and objective matter more than capacity.** The D4 U-Net beat the plain U-Net (0.635 against 0.622)
   with 81% fewer parameters. Adding SSIM and PCC to L1 improved all three folds, but four times the parameters did
   not. The discriminator (0.648) did not beat the mixed loss. The D4 VQGAN with FSQ (0.635, 1.2M parameters) beat
   the VQGAN (0.581).
2. **Physical scale and texture help together.** Resampling and N4 each improved pix2pix in all three folds. Adding
   resampling to N4 raised every fold, by +0.013 on average for pix2pix and +0.016 for the U-Net. With both, the D4
   U-Net reached 0.665, and 0.669 with the full schedule. It beat the resampling-only U-Net in 10 of 11 test
   studies, and the gain stayed positive (0.008–0.016) with any one study left out.
3. **Intensity corrections, denoised targets and shape losses did not help.** None improved the mean score.
   MS-SSIM and the radial spectrum loss lowered it in all three folds. Augmentation with organelle balancing helped
   the L1 model (+0.006, all folds) but not the mixed loss.
4. **Studies differ more than models.** Actin is the hardest structure (SSIM 0.567, PCC 0.624). Picking the best of
   37 runs separately for each organelle and metric would add only 0.007. In contrast, nuclear SSIM on bright field
   ranges from 0.417 in study 3 to 0.887 in study 10.
5. **A higher score is not always a better structure.**
   - For tubulin, the final model improved background SSIM (0.587 → 0.633) and mask Dice (0.713 → 0.729), while
     foreground SSIM stayed at 0.604.
   - We simulated uncertain targets by keeping each object of a real crop with probability 0.4. The pixelwise median
     of these targets maximised expected SSIM on 67% of crops; the sharp original did so on only 3%.

![Bright-field input, predicted actin, measured actin and absolute error](assets/actin_bf_study3.png)

*Actin from bright field (input, prediction, measured, absolute error). The prediction follows the outline of the
cells but misses the bright fibres at the upper left and right edge (SSIM 0.404, PCC 0.370). Final model, fold 0,
study 3, field 58, plane 19.*

![Phase-contrast input, predicted nuclei, measured nuclei and absolute error](assets/nucleus_pc_study12.png)

*Nuclei from phase contrast: well localised, but smoother inside than measured (SSIM 0.805, PCC 0.961). Study 12,
field 151, plane 20.*

![DIC input, predicted tubulin, measured tubulin and absolute error](assets/tubulin_dic_study17.png)

*Tubulin from DIC: the cluster of cells is localised, but detail around the brightest cells is lost (SSIM 0.725,
PCC 0.850). Study 17, field 236, plane 9.*

## Limitations

- Every configuration is scored on the same 11 test studies, so differences between configurations depend on
  these studies. The final configuration also has the highest validation score of the 37 configurations.
- We ran three of the five folds, with one training each, and several comparisons cross machines or code versions.
  Differences below about 0.010 may be noise.
- The combined effect of scale and texture cannot be fully separated from interpolation, field-of-view and training
  effects. Likewise, the full schedule's gain cannot be attributed solely to its larger budget.
- Single actin filaments (5–9 nm) and microtubules (25 nm) are far thinner than the resolution limit of light
  microscopy, about 0.2 µm (Alberts et al., *Molecular Biology of the Cell*, 6th ed., 2014). This may explain the
  missed fibres in the actin example and limits use at the level of single filaments.
- SSIM and PCC ignore global intensity and can reward leaving uncertain structures out. Predicted images should be
  labelled as synthetic, and quantitative biological conclusions checked against measured fluorescence.

## Reproducing the results

We trained on the EPFL RCP cluster with one NVIDIA A100 (80 GB) per fold. The software was Python 3.11, PyTorch 2.5.1
with CUDA 12.4 and escnn 1.0.11 ([`docker/`](docker/README.md) builds the image). Each fold of the final model took
3.4–5.0 h. Training and split seeds are 42. The final runs were trained from working copies with uncommitted
changes. Retraining from this repository therefore reproduces the setup, but not necessarily identical numbers.

1. **Install** the package, editable, so that `data/` and `runs/` stay in the repository. Then set this machine's
   paths in `.env` (template: [`.env.example`](.env.example); the variables are listed in
   [`src/catalog/`](src/catalog/README.md#where-things-are-env)).

   ```bash
   pip install -e ".[train]"      # PyTorch: from the Docker image, or the build for your CUDA version
   pip install --no-deps escnn==1.0.11 && pip install lie-learn pymanopt autograd joblib
   ```

2. **Get the data.** Download LMC2 from the organisers' share (563 GB; about 680 GB free while unzipping). The
   download fills the catalog `data/lmc.db` with each image's metadata and each stack's best focus
   ([`src/scraping/`](src/scraping/README.md)). Then cut the images into the tiled training store
   ([`src/preprocessing/`](src/preprocessing/README.md#the-tiled-lmdb-store-data_backend-lmdb)).

   ```bash
   python3 -m scraping.fetch_lmc2
   export LMC2_STORE="$PWD/data/lmc2.lmdb"
   python3 -m preprocessing.build_store --dataset lmc2 --out "$LMC2_STORE"
   ```

3. **Screen the configurations** on folds 0–2 with 25 + 25 epochs. [`configs/`](configs/README.md#lmc2-the-screening-steps)
   lists every step with its config and score; [`scripts/`](scripts/README.md) covers the launchers and cluster jobs.

   ```bash
   ARCHS=unet bash scripts/cv_lmc2.sh plain ref loss loss_eq32 scale wavelet_n4_unet wavelet_n4_unet_scale
   ARCHS=pix2pix bash scripts/cv_lmc2.sh loss scale wavelet_n4 wavelet_n4_scale
   bash scripts/cv_lmc2.sh vqgan vqgan_eq
   ```

4. **Train the final model** with the full schedule. On a machine with three GPUs, `bash scripts/queue_final.sh all`
   does the same.

   ```bash
   MODE=full FOLDS="0 1 2" ARCHS=unet bash scripts/cv_lmc2.sh wavelet_n4_unet_scale
   ```

5. **Score on the test studies.** Screening runs evaluate validation studies only, so evaluate each fold's run on the
   test sample ([`src/validation/`](src/validation/README.md)). Then rank the steps and write their PDF reports
   ([`src/reporting/`](src/reporting/README.md)).

   ```bash
   python3 -m training.train --eval-only runs/<cv folder>/<fold run> --checkpoint best
   bash scripts/cv_lmc2.sh board       # rank the steps as the challenge ranks teams
   bash scripts/cv_lmc2.sh report      # a PDF report per step, and all steps compared
   ```

6. **Predict new images.** [`src/inference/`](src/inference/README.md) predicts new OME-TIFFs from a trained run,
   and packs a cross-validation's fold models into one file that predicts as their average.

[`src/README.md`](src/README.md) gives the whole pipeline in order. The tests (`pytest`) run on a synthetic catalog
and need neither the data nor a GPU ([`tests/`](tests/README.md)).

## Repository layout

| Folder | What it holds |
|---|---|
| [`src/`](src/README.md) | The Python package, one folder per stage, and the pipeline in the order you run it |
| [`src/catalog/`](src/catalog/README.md) | The SQLite catalog of both datasets (`data/lmc.db`) and the machine settings (`.env`) |
| [`src/scraping/`](src/scraping/README.md) | Downloads Light My Cells 1 and 2 and reads each image's metadata into the catalog |
| [`src/eda/`](src/eda/README.md) | Dataset summaries and quality flags from the catalog |
| [`src/preprocessing/`](src/preprocessing/README.md) | Pairs, rules, the split by study, normalisation, resampling, wavelet channels, patches, the tiled store |
| [`src/model/`](src/model/README.md) | U-Net, pix2pix and VQGAN, their D4-equivariant versions, the losses |
| [`src/training/`](src/training/README.md) | Settings, the training command, cross-validation, early stopping |
| [`src/validation/`](src/validation/README.md) | The official metrics, whole-image prediction, evaluation |
| [`src/inference/`](src/inference/README.md) | Predictions for new images; a cross-validation's fold models as one file |
| [`src/reporting/`](src/reporting/README.md) | PDF reports of runs and cross-validations |
| [`configs/`](configs/README.md) | Experiment settings; `configs/lmc2/` holds every step of the report |
| [`scripts/`](scripts/README.md) | Experiment launchers, cluster setup, the EDA figures |
| [`notebooks/`](notebooks/lmc2_exploratory_data_analysis.ipynb) | The LMC2 exploratory analysis (without outputs) |
| [`tests/`](tests/README.md) | The pytest suite |
| [`docker/`](docker/README.md) | The training image |

The code also covers Light My Cells 1 (`configs/pix2pix_*`, `scripts/cv_lmc1*.sh`) and exploratory parts that the
report does not use: latent refocusing, boosting and a hyperparameter search. Data, runs, reports and machine
settings are kept out of git (see [`.gitignore`](.gitignore)).
