"""Every setting of a run: pydantic models, one per section, written in YAML in sections.

Values come from (later wins): the defaults below -> .env (machine paths) -> --config -> flags.

--config is an experiment: a folder configs/<experiment>/ with one file per section,
    preprocessing.yaml  split.yaml  model.yaml  training.yaml  validation.yaml  evaluation.yaml
    [refocus.yaml]  [boost.yaml]  [vq.yaml]
and one file per organelle (nucleus.yaml, mitochondria.yaml, tubulin.yaml, actin.yaml) with what is particular
to it: run_name, organelles, and any setting of the sections it overrides; all.yaml trains one model for all four
(one output channel each). Give the run's file (--config configs/pix2pix_baseline/tubulin.yaml) or the folder and
--organelle. The section files are read first, then that file: its settings win, except rules, which are added
after the experiment's.
A single YAML file with the sections (run, data, preprocessing, split, ...) works too, and so do flat files (older
runs' config.yaml). In `split`, `refocus`, `boost` and `vq` the keys drop their prefix
(ratios, group_by, ...; enabled, p0, ...; stages, ...; ch, codebook_size, ...).

In code, a setting is reached by its section (cfg.model.equivariant) or by its flat name (cfg.equivariant,
cfg.split_ratios): every flat name is unique. Every setting is also a flag: `batch_images` is `--batch-images`, a
bool `amp` is `--amp` / `--no-amp`, a list `studies` is `--studies 24 28 30`; `rules`, `families`, `pin` and
`meta_encoder` only in YAML. Values are checked when the config is built and when a setting is changed (pydantic).

A value can also be `opt` (lr: opt, lr: opt(1.0e-5, 1.0e-3, log), ngf: opt[32, 64]): the setting is searched by
python -m training.hpo (search_space.py); training.train and training.cv refuse a config with `opt` left in it.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from catalog import settings
from catalog.db import DATASETS, ROOT, dataset_name   # ROOT: relative paths are resolved from the repository
from preprocessing import metadata as metadata_mod
from preprocessing import rules as rules_mod
from training import search_space
from validation import windows as windows_mod

BALANCE_FIELDS = ("study", "modality", "microscope", "label", "cell_line")
EVAL_FIELDS = ("organelle", "study", "modality", "microscope", "label", "cell_line", "pixel_size", "defocus_band",
               "cell_type", "vendor", "label_kind")
SPLIT_SETS = ("train", "val", "test")
# the reconstruction loss terms (model/losses.py TERMS; not imported: config loads without torch)
LOSS_TERMS = ("l1", "l2", "ssim", "pcc", "msssim", "grad", "dice", "spectral", "complex_fourier")
YAML_ONLY = {"rules", "split_pin", "families", "meta_encoder"}
SECTION_FILES = ("preprocessing", "split", "model", "training", "validation", "evaluation")   # of an experiment
OPTIONAL_SECTION_FILES = ("refocus", "boost", "vq")   # read when the experiment has them
EVAL_EXTRA = ("focus_band",)                              # eval_group_by may also name these (not by default)
STAGES = ("pretrain_refocus", "joint")
ORGANELLES = ("Nucleus", "Mitochondria", "Tubulin", "Actin")
GROUPS = ("D4", "C4", "C8", "D8")
METRIC_CHOICES = ("ssim", "pcc", "mae", "psnr", "ssim_pcc")   # ssim_pcc: the mean of SSIM and PCC


def organelle_name(value):
    """Nucleus / Mitochondria / Tubulin / Actin from any case; the value as given if it is none of them."""
    return next((o for o in ORGANELLES if o.lower() == str(value).strip().lower()), str(value).strip())


def _as_list(value):
    if value is None:
        return []
    return [value] if isinstance(value, (str, int, float)) else list(value)


def _ratios(value):
    """[train, val, test] from a list (2 or 3 numbers) or a {train, val, test} mapping."""
    if isinstance(value, dict):
        unknown = set(value) - set(SPLIT_SETS)
        if unknown:
            raise SystemExit(f"split ratios: unknown sets {sorted(unknown)}, use {list(SPLIT_SETS)}")
        value = [value.get(s, 0.0) for s in SPLIT_SETS]
    try:
        value = [float(v) for v in (value or [])]
    except (TypeError, ValueError):
        raise SystemExit(f"split ratios must be numbers, got {value}") from None
    return (value + [0.0])[:3] if len(value) == 2 else value


# ============================================================================ sections
class Section(BaseModel):
    """A section of the config. Its settings' flat names are PREFIX + key, except the keys in UNPREFIXED."""
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    PREFIX: ClassVar[str] = ""
    UNPREFIXED: ClassVar[tuple] = ()

    @classmethod
    def flat_name(cls, key):
        return key if key in cls.UNPREFIXED else cls.PREFIX + key


class RunSection(Section):
    run_name: str = Field("nucleus", description="name of the run's folder: <arch>_<run_name>_<dataset>[_fold<k>]_"
                                                 "<time> (<arch>_ only when run_name doesn't start with it)")
    out_dir: str = Field(default_factory=lambda: settings.get("LMC_RUNS_DIR", "runs"),
                         description="where run folders go (LMC_RUNS_DIR of .env)")


class DataSection(Section):
    index: Literal["db", "folder"] = Field("db", description="db = the catalog | folder = scan data_root")
    db_path: str = Field(default_factory=lambda: str(settings.path("LMC_DB_PATH", "data/lmc.db")),
                         description="the catalog (LMC_DB_PATH of .env)")
    dataset: str = Field("", description="S-BIAD1047 (Light My Cells 1) | LMC_2026 (Light My Cells 2), or lmc1 / "
                                         "lmc2: chosen per run (asked in a terminal if missing)")
    data_root: list[str] = Field(default_factory=lambda: settings.paths("LMC_DATA_ROOTS"),
                                 description="image folders, tried in order (LMC_DATA_ROOTS of .env)")
    organelles: list[str] = Field(default_factory=lambda: ["Nucleus"],
                                  description="the targets, one output channel each: Nucleus, Mitochondria, "
                                              "Tubulin, Actin (a missing target masks its channel)")
    data_backend: Literal["tiff", "lmdb"] = Field("tiff", description="where training patches are read from: tiff "
                                                  "= the TIFFs (the strips under the patches) | lmdb = the tiled "
                                                  "store at lmdb_path (python -m preprocessing.build_store); "
                                                  "validation and evaluation read the TIFFs")
    lmdb_path: str = Field(default_factory=lambda: str(settings.path("LMC_LMDB_PATH", "data/lmc.lmdb")),
                           description="the tiled LMDB store (LMC_LMDB_PATH of .env)")
    lmdb_readahead: bool = Field(False, description="let the OS read ahead around each tile of the store: on for "
                                                    "network storage (about 3x faster there), off for a local disk")

    @field_validator("dataset", mode="before")
    @classmethod
    def _dataset(cls, v):
        v = dataset_name(v) or str(v or "")
        if v and v not in DATASETS:
            raise SystemExit(f"dataset {v!r} is not one of {list(DATASETS)} (or lmc1 / lmc2)")
        return v

    @field_validator("data_root", mode="before")
    @classmethod
    def _roots(cls, v):
        return [str(p) for p in _as_list(v) if str(p)]

    @field_validator("organelles", mode="before")
    @classmethod
    def _organelles(cls, v):
        names = [organelle_name(o) for o in _as_list(v)]
        if not names or any(o not in ORGANELLES for o in names) or len(set(names)) != len(names):
            raise SystemExit(f"organelles: one or more of {list(ORGANELLES)}, each once; got {names}")
        return names


class PreprocessingSection(Section):
    studies: list[int] = Field(default_factory=list, description="only these study numbers (empty = all)")
    modalities: list[str] = Field(default_factory=list, description="only these inputs: BF / PC / DIC (empty = all)")
    z_mode: Literal["all", "middle", "best"] = Field("all", description="which input z-slices: all | middle | best "
                                                                         "(the stack's best focus)")
    max_defocus_um: float = Field(0.0, ge=0, description="train only on slices within this distance (µm) of their "
                                                         "target's focal plane (0 = no limit)")
    norm_lo: float = Field(1.0, description="percentile normalisation of each whole image to [0, 1]: low ...")
    norm_hi: float = Field(99.8, description="... and high percentile")
    norm_from_catalog: bool = Field(True, description="normalise with the percentiles the scraper stored")
    input_background: Literal["none", "poly"] = Field("none", description="input only: divided by its own "
                                                      "illumination background, then normalised with the percentiles "
                                                      "of the result: poly = exp(a polynomial of the position) fitted "
                                                      "to the log medians of a grid of blocks over the whole image "
                                                      "(images.background_fit); none = off")
    input_background_grid: int = Field(16, ge=2, description="input_background: square blocks along the image's "
                                                              "longer side (16: 128 px blocks on 2048 px images)")
    input_background_degree: int = Field(2, ge=0, le=4, description="input_background: degree of the polynomial (2: "
                                                                    "vignetting, an off-centre lamp, a tilt)")
    segmentation_mask: bool = Field(False, description="data_backend lmdb: a foreground mask of the input (Otsu on "
                                    "its local standard deviation, variance.foreground_mask) as a second input "
                                    "channel, in training, evaluation and inference")
    mask_radius: int = Field(25, ge=1, description="segmentation_mask: radius (px) of the local standard deviation")
    lmsf_target: bool = Field(False, description="data_backend lmdb: training targets with what is darker than "
                              "lmsf_threshold x their local mean at any of 5 scales set to 0 (variance.lmsf)")
    lmsf_radius: int = Field(25, ge=1, description="lmsf_target: the middle of the 5 radii (px)")
    lmsf_threshold: float = Field(0.5, ge=0, le=1, description="lmsf_target: share of the local mean kept")
    target_variance: bool = Field(False, description="data_backend lmdb: the L1 term weighted per pixel by 1 + "
                                  "variance_alpha x the target's local variance (variance.variance_map)")
    variance_radius: int = Field(100, ge=1, description="target_variance: radius (px) of the local variance")
    variance_alpha: float = Field(2.0, ge=0, description="target_variance: weight of the variance")
    variance_cache: str = Field("data/variance_cache", description="target_variance / segmentation_mask / "
                                "lmsf_target: where their whole-image maps are cached (.npy, built as needed)")
    wavelet_mode: Literal["none", "energy", "details"] = Field("none", description="Haar input features:"
                                                               "combined energy or separate approximation and detail maps")
    wavelet_levels: list[int] = Field(default_factory=lambda: [1], description="wavelet:"
                                       " Haar levels 1 to 4 (dilations 1, 2, 4, 8)")
    pixel_size_um: float = Field(0.0, ge=0, description="resample every image to this pixel size (0 = keep each "
                                                        "study's own)")
    train_tile: int = Field(512, gt=0, description="images are cut into a grid of train_tile tiles ...")
    train_stride: int = Field(512, gt=0, description="... this far apart")
    patch_size: int = Field(256, gt=0, description="a random patch_size crop of a tile is what the model sees "
                                                   "(equivariant: 257 = 2^8 + 1 keeps 90° rotations exact)")
    fg_thresh: float = Field(0.15, description="a tile is kept if at least min_fg of its target pixels ...")
    min_fg: float = Field(0.02, description="... are brighter than fg_thresh")
    patches_per_image: int = Field(4, gt=0, description="patches taken from each image read")
    augment: bool = Field(True, description="random flips and 90° rotations (and where it is off, none of aug_*)")
    aug_p: float = Field(0.5, ge=0, le=1, description="probability of each aug_* augmentation, for each patch "
                                                      "(preprocessing/augment.py)")
    aug_scale: float = Field(0.0, ge=0, le=1, description="random zoom: a window of patch_size x s resized to "
                                                         "patch_size, log s ~ U(+-aug_scale) (0.4: 0.67x-1.49x; "
                                                         "capped at train_tile / patch_size); 0 = off")
    aug_blur: float = Field(0.0, ge=0, description="input only: Gaussian blur, sigma ~ U(0, aug_blur) px")
    aug_contrast: float = Field(0.0, ge=0, description="input only: contrast around the patch mean x e^u, "
                                                       "u ~ U(+-aug_contrast)")
    aug_brightness: float = Field(0.0, ge=0, description="input only: + u, u ~ U(+-aug_brightness) (input in [0, 1])")
    aug_gamma: float = Field(0.0, ge=0, description="input only: x^(e^u), u ~ U(+-aug_gamma)")
    aug_noise: float = Field(0.0, ge=0, description="input only: Gaussian noise, std ~ U(0, aug_noise)")
    elastic_prob: float = Field(0.0, ge=0, le=1, description="input and targets alike: warped by a smooth random "
                                "displacement field with this probability per patch (augment.elastic); 0 = off")
    elastic_alpha: float = Field(3.0, ge=0, description="elastic_prob: RMS displacement (px)")
    elastic_sigma: float = Field(10.0, gt=0, description="elastic_prob: Gaussian smoothing of the displacement (px)")
    aug_otf: float = Field(0.0, ge=0, le=1, description="input only, on the batch: the radial amplitude spectrum of "
                                                       "a share aug_p of the patches moved toward another patch's "
                                                       "(another microscope's transfer function, the phase kept), "
                                                       "by λ ~ U(0, aug_otf) (model/spectral.py); 0 = off")
    aug_fourier: float = Field(0.0, ge=0, le=1, description="input only, on the GPU: the low-frequency Fourier "
                               "amplitude mixed with another patch of the batch (FACT / FedDG), weight ~ U(0, "
                               "aug_fourier), with probability aug_p; the phase (structure) kept; 0 = off")
    aug_fourier_beta: float = Field(0.1, gt=0, le=0.5, description="aug_fourier: the frequencies mixed, |f| <= beta "
                                                                   "cycles/px in each axis (FDA's L; 0.5 = all)")
    flatfield: float = Field(0.0, ge=0, le=1, description="flat-field correction of the input: divided by its "
                             "background, a Gaussian this wide as a share of the image's shorter side (0.125 = "
                             "1/8), then normalised; data_backend lmdb needs python -m preprocessing.flatfield "
                             "first; 0 = off")
    flatfield_path: str = Field("", description="flatfield: the store's background maps (default <cache_dir>/"
                                                "flatfield_<store>_<flatfield>.npz)")
    target_denoise: str = Field("", description="training targets denoised on the GPU before the losses (validation "
                                "and evaluation score the raw ones): n2v = Noise2Void, trained at the start of the run "
                                "on its training targets | gaussian:<sigma px> | '' = off")
    n2v_steps: int = Field(2000, gt=0, description="target_denoise n2v: training steps of the denoiser (batches)")
    cache_dir: str = Field(default_factory=lambda: settings.get("LMC_CACHE_DIR", "data/cache"),
                           description="tile index cache (LMC_CACHE_DIR of .env)")
    families: dict = Field(default_factory=dict, description="own groupings of messy text (see preprocessing/rules.py)")
    rules: list = Field(default_factory=list, description="conditions on the metadata and what to do with the pairs "
                                                          "they match (see preprocessing/rules.py)")

    @field_validator("studies", mode="before")
    @classmethod
    def _studies(cls, v):
        return [int(s) for s in _as_list(v)]

    @field_validator("modalities", mode="before")
    @classmethod
    def _modalities(cls, v):
        return [str(m).upper() for m in _as_list(v)]

    @field_validator("families")
    @classmethod
    def _families(cls, v):
        rules_mod.check_families(v)
        return v

    @field_validator("target_denoise", mode="before")
    @classmethod
    def _denoise(cls, v):
        v = str(v or "").strip().lower()
        if v in ("", "n2v"):
            return v
        if v.startswith("gaussian:"):
            try:
                if float(v.split(":", 1)[1]) > 0:
                    return v
            except ValueError:
                pass
        raise ValueError("'' (off), 'n2v' or 'gaussian:<sigma px>' (sigma > 0)")


class SplitSection(Section):
    PREFIX: ClassVar[str] = "split_"
    UNPREFIXED: ClassVar[tuple] = ("val_studies", "test_studies", "val_frac")
    ratios: list[float] = Field(default_factory=list, description="[train, val, test] shares, e.g. [0.7, 0.15, 0.15] "
                                                                  "(YAML: also {train: .., val: .., test: ..})")
    group_by: str = Field("study", description="the unit kept whole in one set: study | fov | ... | SQL")
    stratify_by: list[str] = Field(default_factory=list, description="strata, each split by the ratios on its own")
    balance: Literal["images", "sqrt_images", "fovs", "groups"] = Field("images", description="what the ratios count")
    pin: dict = Field(default_factory=dict, description="groups placed first, outside the ratios: {train: [25, 26]} "
                                                        "or a match {test: {vendor: zeiss}}")
    shuffle: bool = Field(False, description="random assignment (seeded); false = largest group first")
    seed: int = Field(42, description="seed of the split")
    file: str = Field("", description="reuse the split.json of an earlier run")
    val_studies: list[int] = Field(default_factory=list, description="or pick the validation studies by hand ...")
    test_studies: list[int] = Field(default_factory=list, description="... and the test studies")
    val_frac: float = Field(0.2, description="older configs: ratios [1 - val_frac, val_frac, 0]")
    folds: int = Field(0, ge=0, description="K-fold cross-validation (0 = one train / val split): the test set as "
                                            "without folds, the groups of train + val (not the pinned ones) dealt "
                                            "into K folds, stratum by stratum; python -m training.cv runs them all")
    fold: int = Field(0, ge=0, description="which fold is the validation set (0 .. folds - 1)")

    @field_validator("ratios", mode="before")
    @classmethod
    def _ratios(cls, v):
        return _ratios(v)

    @field_validator("stratify_by", mode="before")
    @classmethod
    def _strata(cls, v):
        return [str(s) for s in _as_list(v)]

    @field_validator("val_studies", "test_studies", mode="before")
    @classmethod
    def _study_list(cls, v):
        return [int(s) for s in _as_list(v)]


class ModelSection(Section):
    arch: Literal["pix2pix", "unet", "vqgan"] = Field(
        "pix2pix", description="pix2pix = U-Net + PatchGAN, GAN + reconstruction loss | unet = the same U-Net on the "
                               "reconstruction loss alone (pix2pix without its GAN term) | vqgan = encoder, learned "
                               "codebook, decoder + PatchGAN (model/vqgan.py; settings in the vq section)")
    ngf: int = Field(64, gt=0, description="generator width")
    ndf: int = Field(64, gt=0, description="discriminator width")
    unet_depth: int = Field(0, ge=0, description="U-Net depth; 0 = from the patch size (log2)")
    d_layers: int = Field(3, gt=0, description="discriminator layers (3 = 70x70 PatchGAN)")
    norm: Literal["batch", "instance"] = Field("batch", description="normalisation layers")
    dropout: bool = Field(True, description="dropout 0.5 in the middle decoder blocks")
    gan_mode: Literal["vanilla", "lsgan"] = Field("vanilla", description="GAN loss: BCE (the paper) | least squares")
    lambda_l1: float = Field(100.0, ge=0, description="pix2pix: GAN loss + lambda_l1 x the reconstruction loss "
                                                      "(unet: unused)")
    loss_l1: float = Field(1.0, ge=0, description="the reconstruction loss, a weighted sum over the real targets "
                                                  "only: weight of L1 ...")
    loss_l2: float = Field(0.0, ge=0, description="... of L2 (MSE) ...")
    loss_ssim: float = Field(0.0, ge=0, description="... of 1 - SSIM (Zhao et al. 2017: 0.84 SSIM + 0.16 L1) ...")
    loss_pcc: float = Field(0.0, ge=0, description="... of 1 - Pearson correlation ...")
    loss_msssim: float = Field(0.0, ge=0, description="... of 1 - MS-SSIM (five scales: fine texture to nucleus) ...")
    loss_grad: float = Field(0.0, ge=0, description="... of the gradient difference (L1 of finite differences: edges) "
                                                    "...")
    loss_dice: float = Field(0.0, ge=0, description="... of 1 - soft Dice between the prediction soft-thresholded "
                                                    "midway between the means of the target's two Otsu classes and "
                                                    "the target's mask there (shape; Spotlight, Kalinin et al. "
                                                    "2025) ...")
    loss_spectral: float = Field(0.0, ge=0, description="... of the L1 distance between log radial power spectra "
                                                        "(sharpness; model/spectral.py) ...")
    loss_complex_fourier: float = Field(0.0, ge=0, description="... and of the normalised complex Fourier error per "
                                                               "ring where the target has signal (feat/vqgan)")
    loss_fg_weight: float = Field(0.0, ge=0, description="L1 / L2 weigh the target's Otsu foreground 1 + this, the "
                                                         "background 1 (0 = every pixel alike)")
    dice_tau: float = Field(0.125, gt=0, description="loss_dice: softness of its threshold, a share of each target's "
                                                     "foreground - background contrast")
    seg_head: bool = Field(False, description="the generator also predicts each organelle's foreground mask (extra "
                                              "output channels, model/seghead.py), trained on the targets' Otsu "
                                              "masks with BCE + soft Dice (loss_seg)")
    loss_seg: float = Field(1.0, ge=0, description="seg_head: weight of its BCE + soft Dice, added to the "
                                                   "reconstruction loss (inside pix2pix's lambda_l1)")
    seg_gate: float = Field(0.0, ge=0, description="seg_head: predictions are multiplied by the predicted mask "
                                                   "probability ^ seg_gate (background suppressed; 0 = off)")
    l1_mode: Literal["standard", "foreground"] = Field("standard", description="loss_l1 over every pixel, or over "
                                                       "the foreground of each target patch (above its Otsu "
                                                       "threshold; losses.otsu_foreground)")
    equivariant: bool = Field(False, description="roto-translation equivariant generator and invariant discriminator "
                                                 "(escnn); false = the baseline pix2pix")
    group: Literal["D4", "C4", "C8", "D8"] = Field("D4", description="symmetry group of the equivariant networks: "
                                                                    "D4 (90° rotations and flips) | C4 | C8 | D8")
    eq_kernel: int = Field(3, ge=3, description="kernel size of the equivariant convolutions (odd)")
    eq_fields: int = Field(0, ge=0, description="regular fields in the generator's first level (x2 per level, up to "
                                                "x8); 0 = as many as match the baseline's parameter count")
    eq_d_fields: int = Field(0, ge=0, description="the same for the discriminator; 0 = match the baseline's")
    eq_export: bool = Field(True, description="predict with the equivariant generator exported to plain PyTorch")
    meta_features: list[str] = Field(default_factory=list, description="metadata of the input image (catalog: "
                                     "pixel size, objective, microscope, ...) the generator is conditioned on with "
                                     "FiLM, e.g. [modality, pixel_size, objective_na]; python -m "
                                     "preprocessing.metadata lists them; [] = none")
    meta_hidden: int = Field(64, gt=0, description="hidden units of the MLP from the metadata to FiLM's scales and "
                                                   "biases")
    meta_drop: float = Field(0.1, ge=0, lt=1, description="training: chance that each metadata value of a patch is "
                                                          "replaced by 'unknown' (new microscopes, missing values)")
    meta_encoder: dict = Field(default_factory=dict, description="how the metadata are encoded (the training set's "
                                                                 "values, means and stds): filled in by training, "
                                                                 "kept in the run's config.yaml")

    @field_validator("eq_kernel")
    @classmethod
    def _odd(cls, v):
        if v % 2 == 0:
            raise ValueError("eq_kernel must be odd")
        return v

    @field_validator("meta_features", mode="before")
    @classmethod
    def _meta(cls, v):
        return metadata_mod.check_names([str(s) for s in _as_list(v)])


class TrainingSection(Section):
    seed: int = Field(42, description="random seed")
    device: str = Field("auto", description="auto | cuda | cpu")
    epochs: int = Field(100, ge=0, description="epochs at the initial learning rate ...")
    epochs_decay: int = Field(100, ge=0, description="... then a linear decay to 0 over this many")
    samples_per_epoch: int = Field(2000, ge=0, description="images read per epoch (0 = every training image once)")
    batch_images: int = Field(4, gt=0, description="images per batch (x patches_per_image patches)")
    lr: float = Field(2e-4, gt=0, description="learning rate (of the generator)")
    lr_d: float = Field(0.0, ge=0, description="pix2pix: discriminator learning rate (0 = lr; TTUR: e.g. 2 x lr)")
    beta1: float = Field(0.5, description="Adam beta1: 0.5 for GANs (DCGAN), 0.9 is the usual otherwise")
    optimizer: Literal["adam", "adamw"] = Field("adam", description="adam | adamw (decoupled weight decay)")
    weight_decay: float = Field(0.0, ge=0, description="weight decay of the optimiser")
    lr_policy: Literal["linear", "cosine", "plateau", "constant"] = Field(
        "linear", description="linear = constant for epochs, then linear decay to 0 over epochs_decay | cosine = "
                              "from lr to 0 over epochs + epochs_decay | plateau = lr x plateau_factor when the "
                              "validation metric hasn't improved for plateau_patience validations | constant")
    plateau_factor: float = Field(0.5, gt=0, lt=1, description="plateau: factor applied to the lr")
    plateau_patience: int = Field(10, ge=0, description="plateau: validations without improvement before it")
    study_balance: Literal["none", "sqrt", "equal"] = Field("sqrt", description="how often each group of "
                                                            "balance_by is drawn: none | sqrt (~ the square root of "
                                                            "its size) | equal; the size counts input slices, with "
                                                            "data_backend lmdb fields of view (none: each alike)")
    balance_by: list[str] = Field(default_factory=lambda: ["study"], description="the groups study_balance evens out")
    organelle_balance: Literal["none", "sqrt", "equal"] = Field(
        "none", description="then how often the inputs with each organelle's target are drawn: none | sqrt | equal "
                            "(rare organelles about as often as the commonest; an input counts for its rarest)")
    amp: bool = Field(False, description="mixed precision (CUDA)")
    num_workers: int = Field(8, ge=0, description="processes loading patches")
    max_bad_files: int = Field(50, ge=0, description="unreadable files skipped before the run gives up")
    stage: Literal["pretrain_refocus", "joint"] = Field("joint", description="with refocus: pretrain_refocus = only "
                                                        "the encoder, refocus operator, bright-field decoder and focus "
                                                        "head (no fluorescence labels needed) | joint = everything")
    init_from: str = Field("", description="start from the generator of this run folder (its latest.pt) or .pt "
                                           "file, e.g. a pretrain_refocus run; '' = from scratch")

    @field_validator("balance_by", mode="before")
    @classmethod
    def _balance(cls, v):
        return [str(s) for s in _as_list(v)]


class ValidationSection(Section):
    val_every: int = Field(1, gt=0, description="epochs between validations")
    val_pairs: int = Field(64, ge=0, description="validation images, fixed for the whole run ...")
    val_tiles_per_image: int = Field(4, gt=0, description="... and patches of each")
    best_metric: Literal["ssim", "pcc", "mae", "psnr", "ssim_pcc"] = Field(
        "ssim", description="picks checkpoints/best.pt (and steps a plateau schedule, stops early): ssim_pcc = the "
                            "mean of SSIM and PCC; on the patches, or on the whole images of val_whole")
    val_whole: int = Field(0, ge=0, description="whole validation images (of eval_z_mode, predicted as the final "
                                                "evaluation predicts) scored as the organisers score, at every "
                                                "validation: they then pick best.pt and stop early instead of the "
                                                "patches (0 = the patches)")
    n_samples: int = Field(6, ge=0, description="patches shown in samples/epoch_XXX.png")
    keep_every: int = Field(0, ge=0, description="also keep the generator every N epochs (0 = only latest / best)")
    early_stop_patience: int = Field(0, ge=0, description="stop when the (smoothed) validation metric hasn't "
                                                          "improved for this many epochs (0 = never); best.pt is "
                                                          "kept either way")
    early_stop_min_delta: float = Field(0.0, ge=0, description="smaller improvements don't count")
    early_stop_start: int = Field(-1, ge=-1, description="epochs before the patience counts; -1 = auto: epochs with "
                                                         "lr_policy linear (the decay phase), else 0")
    early_stop_smooth: float = Field(0.0, ge=0, lt=1, description="EMA of the metric for early stopping (0 = raw; "
                                                                  "e.g. 0.6)")


class EvaluationSection(Section):
    eval_pairs: int = Field(100, ge=0, description="test images predicted whole (0 = all)")
    eval_z_mode: Literal["all", "middle", "best"] = Field("middle", description="which z-slices to evaluate")
    eval_stride: int = Field(0, ge=0, description="tile stride for whole-image prediction (0 = patch_size // 2)")
    eval_window: Union[str, dict] = Field("hann", description="how overlapping tiles are blended "
                                                              "(python -m validation.windows lists them)")
    eval_whole: bool = Field(False, description="predict each whole image in one pass, padded to the next exact "
                                                "size (equivariant: 2^depth*m+1) and cropped back, instead of tiles")
    eval_batch: int = Field(16, gt=0, description="tiles per prediction batch")
    save_predictions: int = Field(20, ge=0, description="predictions saved as TIFF + PNG panel")
    eval_group_by: list[str] = Field(default_factory=lambda: list(EVAL_FIELDS), description="summaries per group")
    # feature-space metrics (validation/features.py): prediction vs target in a pretrained encoder's features
    fm_weights: str = Field("", description="feature-space metrics of the final evaluation: a pretrained ViT "
                                            "encoder: jump | hpa | sted | sim (STED-FM's ViT-S pretrained on that "
                                            "dataset, downloaded the first time into LMC_MODELS_DIR), a checkpoint "
                                            "file (python -m validation.vit --check <file>), or 'random' (the same "
                                            "ViT-S with random weights: the control); '' = off")
    fm_pool: Literal["mean", "cls"] = Field("mean", description="a crop's embedding: the mean of its patch tokens "
                                                                "(MAE) | the class token")
    fm_crop: int = Field(224, ge=16, description="crops (px) the encoder embeds (its pretraining size: 224)")
    fm_pixel_um: float = Field(0.0, ge=0, description="resample the images to this pixel size (µm) before cropping; "
                                                      "0 = native")
    fm_mean: float = Field(0.0, description="the encoder's input = (image in [0, 1] - fm_mean) / fm_std, as it was "
                                            "pretrained")
    fm_std: float = Field(1.0, gt=0, description="see fm_mean")
    fm_batch: int = Field(64, gt=0, description="crops per encoder batch")

    @field_validator("eval_window")
    @classmethod
    def _window(cls, v):
        windows_mod.window2d(8, v)                # an unknown window or parameter fails here
        return v

    @field_validator("eval_group_by", mode="before")
    @classmethod
    def _groups(cls, v):
        return [str(s) for s in _as_list(v)]


class RefocusSection(Section):
    """Refocusing in the latent space (model/refocus.py): the encoder's features carry a representation of the
    defocus group, R(δ) = rotations of pairs of regular fields; a bright-field decoder predicts other focal planes,
    the fluorescence decoder only sees features rotated back to the best focus."""
    PREFIX: ClassVar[str] = "refocus_"
    enabled: bool = Field(False, description="the refocusing model (needs model.equivariant); false = the model of "
                                             "model.equivariant / the baseline, unchanged")
    operator: Literal["pointwise", "spectral"] = Field("pointwise", description="R(δ): pointwise = rotate pairs of "
                                                       "whole regular fields by ω·δ at every pixel | spectral = a "
                                                       "learned, physics-initialised radial Fourier multiplier")
    rotate_skips: bool = Field(True, description="rotate the skip features too (false: only the bottleneck)")
    inv_frac: float = Field(0.25, ge=0, le=1, description="share of each level's fields left unrotated (ω = 0); "
                                                          "the others pair up")
    omega_min: float = Field(0.1, gt=0, description="initial ω (rad/µm) drawn log-uniform in [omega_min, omega_max], "
                                                    "times 4^-level")
    omega_max: float = Field(3.0, gt=0, description="see omega_min")
    p0: float = Field(0.1, ge=0, le=1, description="chance that the second slice is the input itself (δ = 0)")
    teacher_forcing_steps: int = Field(5000, ge=0, description="steps that rotate the fluorescence features back by "
                                                               "the true z (where known), then by the predicted ẑ")
    detach_zhat: bool = Field(True, description="no gradient from the fluorescence loss into ẑ")
    lambda_refocus: float = Field(100.0, ge=0, description="weight of L1 + w_ssim (1 - SSIM) of the refocused "
                                                           "bright-field image (images in [0, 1])")
    w_ssim: float = Field(1.0, ge=0, description="weight of 1 - SSIM in the refocus loss")
    lambda_focus: float = Field(1.0, ge=0, description="weight of SmoothL1(ẑ, z) (µm), where z is known")
    lambda_cons: float = Field(0.0, ge=0, description="weight of ||R(δ)E(I_z) - E(I_z+δ)||² / ||E(I_z+δ)||² per level")
    modality_film: bool = Field(False, description="per-field scale and bias from the modality (BF, PC, DIC) in the "
                                                   "encoder and the bright-field decoder")
    bf_width: float = Field(0.5, gt=0, le=1, description="fields of the bright-field decoder, relative to the "
                                                         "fluorescence decoder's")
    focus_hidden: int = Field(64, gt=0, description="hidden units of the focus head's MLP")
    placeholder_z_steps: list[float] = Field(default_factory=lambda: [1.0], description="z steps (µm) taken as "
                                             "unknown: those studies get a learned µm-per-slice scale")
    unit_scale_init: float = Field(0.3, gt=0, description="initial µm per slice of studies without a z step")
    omega_warn: float = Field(0.02, ge=0, description="warn when mean |ω|·4^level falls below this (collapse to "
                                                      "focus invariance)")
    pad_frac: float = Field(0.125, ge=0, lt=0.5, description="spectral: reflect padding of each side, as a share "
                                                             "of its length, before the FFT")
    wavelength_um: float = Field(0.55, gt=0, description="spectral: wavelength λ (µm) of the physics' ω")
    refractive_index: float = Field(1.33, gt=0, description="spectral: refractive index n of the medium")
    spectral_exact: bool = Field(False, description="spectral: non-paraxial ω = 2π(sqrt((n/λ)² − f²) − n/λ), "
                                                    "evanescent frequencies (f > n/λ) zeroed; false = paraxial "
                                                    "α|f|², α = −πλ/n")
    fixed_physics: bool = Field(False, description="spectral: ω frozen at the physics' (no learned α, no MLP)")
    spectral_per_level: bool = Field(False, description="spectral: one ω function per level instead of one shared")
    spectral_hidden: int = Field(16, gt=0, description="spectral: hidden units of the MLP correction of ω")
    alpha_jitter: float = Field(0.0, ge=0, description="spectral: relative random spread of the initial α per pair")
    unknown_pixel_um: float = Field(0.1, gt=0, description="spectral: initial µm per pixel of inputs without one "
                                                           "(learned)")
    spectral_warn: float = Field(0.1, ge=0, description="spectral: warn when mean |ω| falls below this share of "
                                                        "the physics'")
    val_stacks: int = Field(8, ge=0, description="validation stacks for the refocus diagnostics ...")
    val_slices: int = Field(5, gt=0, description="... and slices of each")

    @field_validator("placeholder_z_steps", mode="before")
    @classmethod
    def _steps(cls, v):
        return [float(s) for s in _as_list(v)]


class BoostSection(Section):
    """Boosting (model/boost.py): stage k is a new generator trained to correct the frozen sum of stages 1..k-1,
    F_k = F_{k-1} + 2·shrinkage·G_k(x[, F_{k-1}]), on the run's usual losses. Each stage is a run of its own;
    python -m training.cv trains the chain (per fold; --folds 0 for one split)."""
    PREFIX: ClassVar[str] = "boost_"
    stages: int = Field(1, ge=1, description="stages training.cv trains one after another, each on top of the "
                                             "last (1 = no boosting); stage k's run is <run_name>_boost<k>")
    prev: str = Field("", description="the previous stage's run folder (frozen, its best.pt): set per stage by "
                                      "training.cv, or by hand; '' = a first stage")
    shrinkage: float = Field(1.0, gt=0, le=1, description="the boosting learning rate ν: each stage's correction is "
                                                          "scaled by it")
    prev_input: bool = Field(True, description="the new stage also sees the previous stages' prediction (a second "
                                               "input channel); false = the image alone, as classical boosting")


class VQSection(Section):
    """VQGAN as a translator (model/vqgan.py, model.arch vqgan): transmitted light -> encoder -> nearest codes of a
    codebook -> decoder -> fluorescence, trained on the reconstruction loss (model.loss_*) + LPIPS + the codebook
    losses + an adaptively weighted PatchGAN term (Esser et al. 2021; the papers in docs/papers/vq)."""
    PREFIX: ClassVar[str] = "vq_"
    ch: int = Field(64, gt=0, description="width of the first level (VQGAN's: 128)")
    ch_mult: list[int] = Field(default_factory=lambda: [1, 2, 4], description="width of each level, times ch; "
                               "len - 1 downsamplings: each code stands for f x f pixels, f = 2^(len - 1) (Rombach "
                               "et al.: f 4-16; 4 keeps the detail pixel scores see)")
    res_blocks: int = Field(2, gt=0, description="residual blocks per level (the decoder has one more)")
    attention: bool = Field(True, description="a non-local (self-attention) block in the middle of the encoder and "
                                              "the decoder, at the lowest resolution (VQGAN's Table 7)")
    norm: Literal["group", "batch"] = Field("group", description="normalisation of the generator: group (VQGAN's: "
                                            "per tile, can leave seams between tiles) | batch (the training's "
                                            "running statistics)")
    dropout: float = Field(0.0, ge=0, lt=1, description="dropout inside the residual blocks")
    z_channels: int = Field(64, gt=0, description="channels of the encoder's output and the decoder's input")
    quantizer: Literal["vq", "fsq"] = Field("vq", description="vq = a learned codebook (VQ-VAE) | fsq = finite "
                                            "scalar quantization (Mentzer et al. 2023): rounded bounded channels, "
                                            "no codebook, no loss")
    codebook_size: int = Field(8192, ge=2, description="vq: codes in the codebook")
    code_dim: int = Field(32, gt=0, description="vq: dimension of the codes (factorised codes, Yu et al. 2021: a "
                                                "low dimension, 8-32, raises codebook use)")
    l2_norm: bool = Field(True, description="vq: features and codes l2-normalised, nearest = highest cosine "
                                            "similarity (Yu et al. 2021)")
    beta: float = Field(0.25, ge=0, description="vq: weight of the commitment loss ||z - sg[e]||² (VQ-VAE, "
                                                "ViT-VQGAN: 0.25)")
    ema: float = Field(0.0, ge=0, lt=1, description="vq: codes updated as moving averages of their features with "
                                                    "this decay (VQ-VAE appendix: 0.99) instead of the codebook "
                                                    "loss; 0 = the codebook loss")
    estimator: Literal["ste", "rotation"] = Field("rotation", description="vq: gradient through the lookup: ste = "
                                                  "straight-through | rotation = the rotation trick (Fifty et al. "
                                                  "2024)")
    fsq_levels: list[int] = Field(default_factory=lambda: [8, 8, 8, 6, 5], description="fsq: values per channel "
                                  "(Mentzer et al. Table 1: [8, 5, 5, 5] ~ 2^10 codes, [7, 5, 5, 5, 5] ~ 2^12, "
                                  "[8, 8, 8, 6, 5] ~ 2^14, [8, 8, 8, 5, 5, 5] ~ 2^16)")
    codebook_weight: float = Field(1.0, ge=0, description="weight of the VQ loss (codebook + beta x commitment)")
    lpips: float = Field(1.0, ge=0, description="weight of LPIPS, the perceptual term (VGG16 weights downloaded on "
                                                "first use: python -m model.perceptual); 0 = none")
    disc_weight: float = Field(1.0, ge=0, description="weight of the GAN term (times the adaptive lambda)")
    disc_start: int = Field(5, ge=0, description="epochs without the GAN term and discriminator (VQGAN: at least "
                                                 "one; longer warm-ups reconstruct better)")
    adaptive: bool = Field(True, description="lambda = |grad L_rec| / |grad L_GAN| at the decoder's last layer "
                                             "(Esser et al. eq. 7); false = 1")
    disc_conditional: bool = Field(True, description="the discriminator also sees the input (pix2pix's); false = "
                                                     "the target alone (VQGAN's)")
    eq_fields: int = Field(8, ge=0, description="with model.equivariant (model/vqgan_equivariant.py): regular fields "
                           "of the first level, |G| channels each (8 = 64 channels for D4, the plain width, at ~1/8 of "
                           "its parameters); 0 = as many as match the plain generator's parameter count (~8x its "
                           "compute)")

    @field_validator("ch_mult", "fsq_levels", mode="before")
    @classmethod
    def _ints(cls, v):
        return [int(x) for x in _as_list(v)]

    @field_validator("ch_mult")
    @classmethod
    def _mult(cls, v):
        if not v or min(v) < 1:
            raise ValueError("at least one level, each multiplier >= 1")
        return v

    @field_validator("fsq_levels")
    @classmethod
    def _levels(cls, v):
        if not v or min(v) < 2:
            raise ValueError("at least one channel, each with >= 2 values")
        return v


SECTION_MODELS = {"run": RunSection, "data": DataSection, "preprocessing": PreprocessingSection,
                  "split": SplitSection, "model": ModelSection, "training": TrainingSection,
                  "validation": ValidationSection, "evaluation": EvaluationSection, "refocus": RefocusSection,
                  "boost": BoostSection, "vq": VQSection}
SECTION_ALIASES = {"train": "training", "eval": "evaluation"}
RETIRED_SECTIONS = ("postprocessing", "post")   # sections of earlier versions, no longer used: skipped when an
RETIRED_PREFIX = "post_"                        # older run's config.yaml is read, so its runs still load
FLAT = {cls.flat_name(key): (section, key) for section, cls in SECTION_MODELS.items() for key in cls.model_fields}
assert len(FLAT) == sum(len(c.model_fields) for c in SECTION_MODELS.values()), "flat setting names must be unique"
SECTIONS = {section: [cls.flat_name(k) for k in cls.model_fields] for section, cls in SECTION_MODELS.items()}
SECTION_OF = {name: section for name, (section, _) in FLAT.items()}
FORMER_SECTION = {"studies": "data", "modalities": "data", "z_mode": "data", "max_defocus_um": "data",
                  "seed": "run", "device": "run", "organelle": "data"}   # where earlier files had them: accepted
LEGACY_KEYS = ("source_id", "sources", "drop_flat_images", "min_dynamic_range", "organelle")   # see _upgrade


# ============================================================================ the whole config
class Config(BaseModel):
    """All sections. cfg.model.equivariant and cfg.equivariant are the same setting."""
    model_config = ConfigDict(extra="forbid", validate_assignment=True, protected_namespaces=())
    run: RunSection = Field(default_factory=RunSection)
    data: DataSection = Field(default_factory=DataSection)
    preprocessing: PreprocessingSection = Field(default_factory=PreprocessingSection)
    split: SplitSection = Field(default_factory=SplitSection)
    model: ModelSection = Field(default_factory=ModelSection)
    training: TrainingSection = Field(default_factory=TrainingSection)
    validation: ValidationSection = Field(default_factory=ValidationSection)
    evaluation: EvaluationSection = Field(default_factory=EvaluationSection)
    refocus: RefocusSection = Field(default_factory=RefocusSection)
    boost: BoostSection = Field(default_factory=BoostSection)
    vq: VQSection = Field(default_factory=VQSection)

    # ---- flat names (cfg.patch_size) reach the setting in its section
    def __getattr__(self, name):
        loc = FLAT.get(name)
        if loc is not None:
            return getattr(getattr(self, loc[0]), loc[1])
        return super().__getattr__(name)

    def __setattr__(self, name, value):
        loc = FLAT.get(name)
        if loc is not None and name not in type(self).model_fields:
            setattr(getattr(self, loc[0]), loc[1], value)
        else:
            super().__setattr__(name, value)

    @classmethod
    def from_flat(cls, values):
        """The config from {flat name: value}; values left out keep their defaults."""
        sections = {s: {} for s in SECTION_MODELS}
        for name, value in values.items():
            if name not in FLAT:
                raise SystemExit(f"unknown setting {name}")
            section, key = FLAT[name]
            sections[section][key] = value
        return cls(**sections)

    def flat(self):
        """{flat name: value} of every setting (what checkpoints store; from_flat reads it back)."""
        return {name: getattr(getattr(self, s), k) for name, (s, k) in FLAT.items()}

    # ---- checks across sections
    @model_validator(mode="after")
    def _check(self):
        if self.preprocessing.patch_size > self.preprocessing.train_tile:
            raise SystemExit("patch_size must be <= train_tile")
        r = self.ratios
        if len(self.split.ratios or [0, 0, 0]) != 3 or min(r.values()) < 0 or abs(sum(r.values()) - 1) > 1e-6:
            raise SystemExit(f"split ratios must be 3 shares >= 0 adding up to 1, got {self.split.ratios or r}")
        sp = self.split
        if not (r["train"] > 0 and (r["val"] > 0 or sp.folds)) and not (sp.val_studies or sp.file):
            raise SystemExit(f"split ratios: train and val need a share, got {r}")
        if sp.folds == 1:
            raise SystemExit(f"split folds: 0 (no cross-validation) or at least 2, got {sp.folds}")
        if sp.folds and not sp.fold < sp.folds:
            raise SystemExit(f"split fold must be in 0..{sp.folds - 1}, got {sp.fold}")
        if sp.folds and (sp.val_studies or sp.test_studies):
            raise SystemExit("split folds can't be combined with val_studies / test_studies picked by hand")
        if sp.folds and sp.pin.get("val"):
            raise SystemExit("split pin val: with split folds every fold is the validation set once; pin to train / "
                             "test")
        m = self.model
        pp = self.preprocessing
        if sum((pp.target_variance, pp.segmentation_mask, pp.lmsf_target,
                pp.wavelet_mode != "none")) > 1:
            raise SystemExit("target_variance, segmentation_mask, lmsf_target, wavelet: one at a time")
        if pp.wavelet_mode != "none":
            if not pp.wavelet_levels or any(l < 1 or l > 4 for l in pp.wavelet_levels):
                raise SystemExit("wavelet_levels: expected levels between 1 and 4")
            if len(set(pp.wavelet_levels)) != len(pp.wavelet_levels):
                raise SystemExit("wavelet_levels: duplicate levels")
            if pp.wavelet_mode == "details" and len(pp.wavelet_levels) != 1:
                raise SystemExit("wavelet details: expected one level")
            if self.refocus.enabled or self.boost.prev or self.boost.stages > 1:
                raise SystemExit("wavelet: not with refocusing or boosting")
        if (pp.target_variance or pp.segmentation_mask or pp.lmsf_target) and (self.data.data_backend != "lmdb"
                                                                               or self.refocus.enabled):
            raise SystemExit("target_variance, segmentation_mask, lmsf_target: need data_backend lmdb, and not "
                             "refocus.enabled")
        if pp.segmentation_mask and (pp.input_background != "none" or pp.flatfield):
            raise SystemExit("segmentation_mask is computed from the uncorrected input: not with input_background "
                             "or flatfield")
        if not any(getattr(m, f"loss_{t}") for t in LOSS_TERMS):
            raise SystemExit(f"{', '.join('loss_' + t for t in LOSS_TERMS)}: at least one weight must be > 0")
        if (pp.target_variance or m.l1_mode != "standard") and not m.loss_l1:
            raise SystemExit("target_variance and l1_mode foreground change the L1 term: loss_l1 must be > 0")
        if m.loss_fg_weight and not (m.loss_l1 or m.loss_l2):
            raise SystemExit("loss_fg_weight weighs the L1 / L2 terms: loss_l1 or loss_l2 must be > 0")
        if m.seg_head and (self.refocus.enabled or self.boost.prev or self.boost.stages > 1):
            raise SystemExit("model.seg_head: not with refocus.enabled or boosting")
        pin = self.split.pin
        if set(pin) - set(SPLIT_SETS) or not all(isinstance(v, (list, dict)) for v in pin.values()):
            raise SystemExit("split pin: sets to a list of groups or a match, e.g. {train: [25, 26], test: "
                             f"{{vendor: zeiss}}}}; got {pin}")
        names = rules_mod.Names(self.preprocessing.families)
        for spec in pin.values():
            if isinstance(spec, dict):
                names.match(spec)                 # malformed patterns fail here
        if self.data.index == "folder" and any(isinstance(v, dict) for v in pin.values()):
            raise SystemExit("split pin by match needs --index db (it matches the catalog's metadata)")
        for name, allowed in (("balance_by", (*BALANCE_FIELDS, *names.families)),
                              ("eval_group_by", (*EVAL_FIELDS, *EVAL_EXTRA, *names.families))):
            unknown = set(getattr(self, name)) - set(allowed)
            if unknown:
                raise SystemExit(f"{name}: unknown {sorted(unknown)}, choose from {list(allowed)}")
        if self.evaluation.eval_stride > self.preprocessing.patch_size:
            raise SystemExit(f"eval_stride must be between 1 and patch_size ({self.patch_size}), or 0 for "
                             "patch_size // 2")
        rules_mod.parse(self.preprocessing.rules, names)   # malformed rules fail here, before anything runs
        if self.data.index == "folder" and self.preprocessing.rules:
            raise SystemExit("rules need --index db (they are SQL on the catalog's metadata)")
        rf = self.refocus
        if rf.enabled and self.model.arch != "pix2pix":
            raise SystemExit("refocus.enabled needs model.arch: pix2pix (its joint stage trains the discriminator)")
        if rf.enabled and not self.model.equivariant:
            raise SystemExit("refocus.enabled needs model.equivariant: true (its encoder is the equivariant U-Net's)")
        if rf.enabled and self.preprocessing.z_mode != "all":
            raise SystemExit(f"refocus.enabled needs z_mode: all (pairs of slices of a stack), got {self.preprocessing.z_mode}")
        if self.training.stage == "pretrain_refocus" and not rf.enabled:
            raise SystemExit("stage pretrain_refocus needs refocus.enabled: true")
        if rf.operator != "spectral" and (rf.fixed_physics or rf.spectral_exact or rf.spectral_per_level):
            raise SystemExit("refocus fixed_physics / spectral_exact / spectral_per_level need operator: spectral")
        if rf.omega_min > rf.omega_max:
            raise SystemExit(f"refocus omega_min ({rf.omega_min}) must be <= omega_max ({rf.omega_max})")
        if self.model.meta_features and rf.enabled:
            raise SystemExit("model.meta_features: not with refocus.enabled (its own FiLM conditions on the "
                             "modality: refocus.modality_film)")
        if self.data.index == "folder" and set(self.model.meta_features) - {"modality"}:
            raise SystemExit("model.meta_features other than modality need --index db (the catalog's metadata)")
        if (self.boost.prev or self.boost.stages > 1) and rf.enabled:
            raise SystemExit("boosting stacks plain or equivariant U-Nets: not with refocus.enabled")
        if self.preprocessing.aug_scale and rf.enabled:
            raise SystemExit("aug_scale changes the pixel size the network sees: not with refocus.enabled (its "
                             "physics uses the true pixel size)")
        if self.preprocessing.aug_otf and rf.enabled:
            raise SystemExit("aug_otf acts in the plain and equivariant U-Net's training step: not with refocus.enabled")
        if self.preprocessing.aug_scale and "pixel_size" in self.model.meta_features:
            raise SystemExit("aug_scale changes the pixel size the network sees: leave pixel_size out of "
                             "model.meta_features, or set aug_scale 0")
        pp = self.preprocessing
        if rf.enabled and (pp.flatfield or pp.aug_fourier or pp.target_denoise):
            raise SystemExit("flatfield, aug_fourier and target_denoise: not with refocus.enabled (its pairs of "
                             "slices and losses don't apply them)")
        if pp.flatfield and pp.input_background != "none":
            raise SystemExit("flatfield and input_background both divide the input by its background: choose one")
        if m.arch == "vqgan":
            factor = 2 ** (len(self.vq.ch_mult) - 1)
            if m.equivariant and (pp.patch_size - 1) % factor:
                raise SystemExit(f"arch vqgan with model.equivariant: patch_size ({pp.patch_size}) must be "
                                 f"{factor} k + 1 (f = 2^(len(vq.ch_mult) - 1)): its stride-2 convolutions are exactly "
                                 f"equivariant on odd sizes only (e.g. {factor * ((pp.patch_size - 1) // factor) + 1})")
            if not m.equivariant and pp.patch_size % factor:
                raise SystemExit(f"arch vqgan: patch_size ({pp.patch_size}) must be divisible by f = {factor} "
                                 f"(2^(len(vq.ch_mult) - 1))")
            for flag, why in ((bool(m.meta_features), "model.meta_features (no FiLM in its networks)"),
                              (bool(self.boost.prev or self.boost.stages > 1), "boosting (it stacks U-Nets)"),
                              (self.evaluation.eval_whole, "eval_whole (it pads to the U-Net's sizes): predict "
                                                           "in tiles")):
                if flag:
                    raise SystemExit(f"arch vqgan: not with {why}")
        return self

    # ---- helpers
    def replace(self, **changes):
        """A copy with these settings (flat names) changed, checked like any config (as dataclasses.replace)."""
        return _build({**self.flat(), **changes}, "config")

    def resolve(self, path):
        """Relative paths are relative to the repository root, so the scripts run from anywhere."""
        p = Path(path)
        return p if p.is_absolute() else ROOT / p

    @property
    def ratios(self):
        """{train, val, test} shares of the split."""
        r = self.split.ratios or [1 - self.split.val_frac, self.split.val_frac, 0.0]
        return dict(zip(SPLIT_SETS, (list(r) + [0.0, 0.0])[:3]))


def fields(_cls=None):
    """The settings by flat name (each with .name, .section, .key, .default), in section order."""
    out = []
    for name, (section, key) in FLAT.items():
        info = SECTION_MODELS[section].model_fields[key]
        default = info.default_factory() if info.default_factory is not None else info.default
        out.append(SimpleNamespace(name=name, section=section, key=key, default=default,
                                   description=info.description or ""))
    return out


def _build(values, source="config"):
    """Config.from_flat with pydantic's errors as one readable SystemExit naming the settings."""
    try:
        return Config.from_flat(values)
    except ValidationError as e:
        problems = []
        for err in e.errors():
            loc = [str(p) for p in err["loc"]]
            name = SECTION_MODELS[loc[0]].flat_name(loc[1]) if len(loc) >= 2 and loc[0] in SECTION_MODELS else ".".join(loc)
            problems.append(f"{name}: {err['msg'].removeprefix('Value error, ')} (got {err.get('input')!r})")
        raise SystemExit(f"{source}: " + "; ".join(problems)) from None


# ============================================================================ YAML files
def _check(cfg):
    """Check a config again after its settings were changed (they are checked on assignment one by one; this checks
    them together). Returns the checked config; raises SystemExit if it isn't valid."""
    return _build(cfg.flat(), "config")


def flatten(data, source="config"):
    """Settings from a YAML mapping: sections ({data: {...}, split: {ratios: ...}}) or flat (older files)."""
    out = {}
    for key, value in (data or {}).items():
        if key in RETIRED_SECTIONS or key.startswith(RETIRED_PREFIX):
            continue                              # settings of an earlier version, no longer used
        section = SECTION_ALIASES.get(key, key)
        if section in SECTION_MODELS:
            if not isinstance(value, dict):
                raise SystemExit(f"{source}: section {key}: expected settings under it")
            cls = SECTION_MODELS[section]
            for k, v in value.items():
                if k in cls.model_fields:
                    out[cls.flat_name(k)] = v
                elif FORMER_SECTION.get(k) == section:
                    out[k] = v
                elif k in FLAT or f"split_{k}" in FLAT:
                    name = k if k in FLAT else f"split_{k}"
                    raise SystemExit(f"{source}: {k} belongs in section {SECTION_OF[name]}:, not {key}:")
                else:
                    raise SystemExit(f"{source}: unknown setting {key}.{k}")
        elif key in FLAT or key in LEGACY_KEYS:
            out[key] = value                      # flat file, or a setting of an older version (see _upgrade)
        else:
            raise SystemExit(f"{source}: unknown setting {key}")
    return out


def build_parser(description=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", help="the run's YAML file (e.g. configs/pix2pix_baseline/nucleus.yaml), or an "
                                         "experiment folder with --organelle; flags override it")
    parser.add_argument("--organelle", help="one organelle: --organelles X, and with an experiment folder its x.yaml")
    groups = {}
    for f in fields():
        if f.name in YAML_ONLY:
            continue
        group = groups.setdefault(f.section, parser.add_argument_group(f"{f.section} settings"))
        name = "--" + f.name.replace("_", "-")
        kind, text = type(f.default), f"{f.description} (default: {f.default})"
        if kind is bool:
            group.add_argument(name, dest=f.name, action=argparse.BooleanOptionalAction, default=None, help=text)
        elif kind is list:
            group.add_argument(name, dest=f.name, nargs="*", default=None, help=text)
        else:
            group.add_argument(name, dest=f.name, type=kind if kind in (int, float) else str, default=None, help=text)
    return parser


def _yaml(path):
    try:
        return yaml.safe_load(Path(path).read_text()) or {}
    except yaml.YAMLError as e:
        raise SystemExit(f"{path}: not valid YAML: {e}") from None


def merge(base, extra):
    """Settings of `extra` over `base`; rules add up (base's first)."""
    out = dict(base)
    for key, value in extra.items():
        out[key] = list(out.get(key) or []) + list(value or []) if key == "rules" else value
    return out


def read_config(path, organelle=None):
    """The settings of --config: an experiment's organelle file (section files read first), the experiment
    folder with --organelle, or a single YAML file."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"--config {path}: no such file or folder")
    folder = path if path.is_dir() else path.parent
    present = [s for s in SECTION_FILES if (folder / f"{s}.yaml").is_file()]
    if path.is_file() and path.stem in SECTION_FILES + OPTIONAL_SECTION_FILES and present:
        raise SystemExit(f"{path} is one part of the experiment {folder}: give an organelle file of it, or the folder "
                         "and --organelle")
    if path.is_dir() and not present:
        raise SystemExit(f"{path}: not an experiment folder: it needs {', '.join(f'{s}.yaml' for s in SECTION_FILES)}")
    values = {}
    if present:
        missing = [f"{s}.yaml" for s in SECTION_FILES if s not in present]
        if missing:
            raise SystemExit(f"experiment {folder} lacks {', '.join(missing)}")
        for section in SECTION_FILES + tuple(s for s in OPTIONAL_SECTION_FILES if (folder / f"{s}.yaml").is_file()):
            file = folder / f"{section}.yaml"
            data = _yaml(file)
            if isinstance(data, dict) and set(data) == {section}:   # also accepted: wrapped in its section
                data = data[section]
            if not isinstance(data, dict):
                raise SystemExit(f"{file}: expected the settings of {section}")
            values = merge(values, flatten({section: data}, str(file)))
    if path.is_dir():
        if not organelle:
            raise SystemExit(f"{path} is an experiment: name the organelle with --organelle, or give its file, e.g. "
                             f"--config {path / 'nucleus.yaml'}")
        path = folder / f"{str(organelle).lower()}.yaml"
        if not path.is_file():
            files = sorted(p.name for p in folder.glob("*.yaml") if p.stem not in SECTION_FILES + OPTIONAL_SECTION_FILES)
            raise SystemExit(f"experiment {folder} has no {path.name} (its organelle files: {files})")
    run = flatten(_yaml(path), str(path))
    if present and run.get("rules") is not None and not isinstance(run["rules"], list):
        raise SystemExit(f"{path}: rules must be a list")
    return merge(values, run)


def from_args(args, base=None, search=None):
    """Config from parsed args: base (or defaults) <- --config <- flags that were given. Settings marked `opt`
    (search_space.py) are taken out into the dict `search` ({name: Dist}), at their defaults in the config;
    without `search`, a config with `opt` in it is refused (it is for python -m training.hpo)."""
    values = base.flat() if base is not None else {}
    if getattr(args, "config", None):
        values.update(_upgrade(read_config(args.config, getattr(args, "organelle", None))))
    for name in FLAT:
        v = getattr(args, name, None)
        if v is not None:
            values[name] = v
    one = getattr(args, "organelle", None)
    if one:
        if getattr(args, "organelles", None) and [organelle_name(o) for o in args.organelles] != [organelle_name(one)]:
            raise SystemExit("--organelle and --organelles disagree: give one of them")
        values["organelles"] = [one]
    source = str(getattr(args, "config", None) or "settings")
    values, space = search_space.extract(_upgrade(values), source)
    if space:
        if search is None:
            flag = next(iter(space)).replace("_", "-")
            raise SystemExit(f"{source}: {', '.join(space)} marked opt (to be searched): that is a config for "
                             f"python -m training.hpo; to train, give values (or flags, e.g. --{flag} ...)")
        search.update(space)
    cfg = _build(values, source)
    config = Path(getattr(args, "config", None) or "")
    named = next((o for o in ORGANELLES if o.lower() == config.stem.lower()), None) if config.suffix else None
    if named and cfg.organelles != [named]:
        other = cfg.organelles[0].lower() + ".yaml" if len(cfg.organelles) == 1 else "all.yaml"
        raise SystemExit(f"{config} is the {named} file, but the organelles are {cfg.organelles}: use "
                         f"{config.with_name(other)} (or set data: organelles: in it)")
    return cfg


def _upgrade(values):
    """Settings written by earlier versions (config.yaml of older runs), in today's form."""
    values = dict(values)
    if "organelle" in values:                     # one organelle -> the list of output channels
        old = values.pop("organelle")
        values["organelles"] = [old] if old else []
    if "source_id" in values:                     # runs from before the dataset choice: their one source
        old = values.pop("source_id")
        values.setdefault("dataset", old or "")
    if "sources" in values:                       # briefly a list of sources
        old = values.pop("sources") or []
        old = [old] if isinstance(old, str) else list(old)
        if len(old) > 1:
            raise SystemExit(f"sources {old}: a run is on one dataset now, choose it with --dataset")
        values.setdefault("dataset", old[0] if old else "")
    flat, min_range = values.pop("drop_flat_images", None), values.pop("min_dynamic_range", 25.0)
    if flat and not values.get("rules"):          # briefly a switch: now a rule
        values["rules"] = [{"name": "blank / dark images", "drop_from": list(SPLIT_SETS),
                            "where": f"input_std = 0 OR target_std = 0 OR input_p99_8 - input_p1 < {min_range} "
                                     f"OR target_p99_8 - target_p1 < {min_range}"}]
    return values


def save(cfg, path):
    """config.yaml of a run, in sections (load() reads it back)."""
    data = cfg.model_dump()
    data["split"]["ratios"] = cfg.ratios
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def load(path):
    cfg = _build(_upgrade(flatten(yaml.safe_load(Path(path).read_text()), str(path))), str(path))
    return _moved_prev(cfg, Path(path))


def _moved_prev(cfg, path):
    """A boosting stage's boost.prev is the previous stage's run folder where it trained (e.g. /scratch/... on the
    pod). When that is gone (the CV folder copied or seen from elsewhere: the server mounts it at /mnt/lib/scratch),
    the run of the same name next to this one (path: <run>/config.yaml) is the previous stage."""
    prev = cfg.boost_prev
    if prev and not (Path(prev) / "config.yaml").exists():
        here = path.parent.parent / Path(prev).name
        if (here / "config.yaml").exists():
            cfg = cfg.replace(boost_prev=str(here))
    return cfg
