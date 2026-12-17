# `training/`: the training command and its settings

## Train

```bash
python3 -m training.train --config configs/pix2pix_baseline/nucleus.yaml --dataset lmc1
```

On the server, in the background so it survives the SSH session (there `--dataset` is required):

```bash
nohup python3 -m training.train --config configs/pix2pix_baseline/nucleus.yaml --dataset lmc1 > train.log 2>&1 &
tail -f train.log
```

| What | Command |
|---|---|
| the U-Net alone (no discriminator) | `--arch unet` (the same generator and settings: only the GAN term is gone) |
| a VQGAN (encoder, codebook, decoder + PatchGAN) | `--arch vqgan --patch-size 256` (settings `--vq-*`, see [`model/`](../model/README.md#the-vqgan-arch-vqgan)), or `--config configs/lmc2/vqgan.yaml` |
| the D4-equivariant VQGAN | `--arch vqgan --equivariant --patch-size 257 --vq-quantizer fsq` (`--vq-eq-fields`, see [`model/`](../model/README.md#the-d4-equivariant-vqgan-arch-vqgan--modelequivariant-true)), or `--config configs/lmc2/vqgan_eq.yaml` |
| another organelle | `--config configs/pix2pix_baseline/tubulin.yaml`, or `--config configs/pix2pix_baseline --organelle Tubulin` |
| all four organelles, one model | `--config configs/pix2pix_baseline/all.yaml` |
| Light My Cells 2 | `--dataset lmc2` |
| any setting | a flag: `--epochs 5`, `--pixel-size-um 0.1`, `--split-ratios 0.8 0.1 0.1`, `--num-workers 4` |
| continue (pods stop after 12 h) | `python3 -m training.train --resume runs/<run>` (same dataset and split; flags still override, e.g. `--epochs-decay 150`) |
| evaluate again | `python3 -m training.train --eval-only runs/<run> --checkpoint latest` (`best`, `latest` or a `.pt` file) |
| evaluate with another blending window | `python3 -m training.train --eval-only runs/<run> --eval-window tukey:alpha=0.5` (written to `eval_best_<window>/`) |
| all flags | `python3 -m training.train --help` |

A quick try-out: `--epochs 1 --epochs-decay 1 --samples-per-epoch 16 --eval-pairs 4`.

## Cross-validation, and pix2pix and the U-Net side by side

```bash
# 5 folds of both models, two runs at a time on GPUs 0 and 1 (any training flag can be added)
python3 -m training.cv --config configs/pix2pix_baseline/nucleus.yaml --dataset lmc1 --folds 5 --archs pix2pix unet --jobs 2 --gpus 0 1 --early-stop-patience 20
# no CV: one run of each model on the usual split, at the same time
python3 -m training.cv --config configs/pix2pix_baseline/nucleus.yaml --dataset lmc1 --folds 0 --archs pix2pix unet --jobs 2
# the pod stopped (12 h): the same command + --cv-dir runs/cv_<...> skips finished runs, resumes interrupted ones
python3 -m training.cv --summarize runs/cv_<...>       # again, e.g. after some folds ran on another pod (--run-folds, --cv-dir)
python3 -m training.cv --ensemble runs/cv_<...>        # each model's K fold generators as one, on the test set
# refocusing: each fold pretrains, then trains joint from its own pretraining
python3 -m training.cv --config configs/refocus_pointwise/joint.yaml --pretrain configs/refocus_pointwise/pretrain.yaml --dataset lmc1 --folds 5
```

All of LMC1, step by step (5-fold CVs with the baseline's folds, from the tile store):
`bash scripts/cv_lmc1_steps.sh equivariant | pointwise | spectral | ... | summary` (`SMOKE=1` for
a quick check first; see the script's header for the RCP commands).

LMC2, the data the final submission is judged on (`configs/lmc2/`: split by study with the 11 test studies chosen
so every organelle and modality is in several, one model for the four organelles):
`bash scripts/cv_lmc2.sh <step>` screens one variant (3 folds, 25 + 25 epochs; `MODE=full` for 5 folds and the
full schedule); the steps (A–W, the wavelet steps, the VQGAN steps X–Xf), what each changes and its score are listed in
[`configs/README.md`](../../configs/README.md#lmc2-the-screening-steps). `bash scripts/cv_lmc2.sh board` ranks them as the
challenge ranks teams (`python3 -m validation.leaderboard`: 14 columns, Mean Position). `bash scripts/cv_lmc2.sh
boost` adds a second boosting stage on top of `ref`'s runs, in its folder (it trains `ref`'s folds first
where they aren't done; `BOOST_ON=<step>` boosts another step), and the board shows `unet` and `unet_boost2` side by
side. Several steps in one call run one after another (`bash scripts/cv_lmc2.sh loss robust modality plain eq32`):
one job per GPU works through its queue.

- **Folds** (`split: folds`, `fold`; see [`preprocessing/split.py`](../preprocessing/split.py)): the test set is
  made as without folds; the other groups (studies, or fields of view with `group_by: fov`) that aren't pinned are
  dealt into K folds, stratum by stratum. Fold k validates, the others and the pins train. Every run of a CV, of
  either model, gets the same folds. On LMC1 by study: 5 folds for nucleus, mitochondria and `all`; 3 for tubulin;
  actin (3 studies) only `--folds 3`, leave-one-study-out without a test set. By study the folds can't be of equal
  size when one study is large (nucleus: one fold has ~6.5k validation images, the others ~1k); by field of view
  they are.
- **What each fold reports**: `best.pt` and early stopping on its validation fold; `eval_best/` scores the test set,
  `eval_best_val/` the validation fold's whole images. `cv_summary.csv` / `.json`: per run, per model (mean ± std
  over the folds, median best epoch) and the paired difference pix2pix - U-Net fold by fold; columns `test_*` and
  `val_*`.
- **Refocusing** (`--pretrain CONFIG`): a fold's job is a chain on its GPU slot, pretraining (stage
  `pretrain_refocus`), then the joint run with `--init-from` that pretraining; the two configs must split
  the data alike and build the same generator. Pretraining runs are left out of the summary and the ensemble.
- **Reporting**: the validation-fold mean is the CV estimate (slightly optimistic: that fold chose the checkpoint and
  when to stop); the test studies choose neither. The final model: the ensemble of the folds (`--ensemble`), or one
  run on all of train + val with the median best epoch.
- **Parallel runs** are separate processes: `--jobs N` at a time, spread over `--gpus` (`0 0` = two on GPU 0, if it
  has the memory). Each loads its own data, so lower `--num-workers` when several share a machine.

## Hyperparameter search (Optuna)

Mark the settings to search with `opt` in any config file (a section file, an organelle file, a single YAML); every
other setting is fixed for all trials ([`search_space.py`](search_space.py)):

```yaml
lr: opt                            # the built-in range (search_space.DEFAULTS): log-uniform 2e-5 .. 1e-3
lambda_l1: opt(20.0, 300.0, log)   # a range of your own: floats (log scale) ...
epochs: opt(10, 60, step=10)       # ... or integers (bounds without a point)
ngf: opt[32, 48, 64]               # a choice; a bool or a setting with fixed values (norm, ...) needs only `opt`
meta_features: opt[pixel_size, objective_na, modality]   # a list: each item in or out
```

```bash
python3 -m training.hpo --config configs/pix2pix_equivariant/hpo_nucleus.yaml --dataset lmc1 --trials 30 --jobs 2 --gpus 0 1
python3 -m training.hpo --config configs/pix2pix_equivariant/nucleus.yaml --dataset lmc1 --opt lr lambda_l1   # no opt in files
python3 -m training.hpo --study-dir runs/hpo_<...> --jobs 2 --gpus 0 1   # another pod joins (shared disk), or one continues
python3 -m training.hpo --study-dir runs/hpo_<...> --stale resume        # ... and continues the trials a stopped pod left
python3 -m training.hpo --summarize runs/hpo_<...>
python3 -m training.cv --config runs/hpo_<...>/best.yaml --dataset lmc1 --folds 5     # then the best, properly scored
```

- **A trial** is an ordinary run (`training.train --no-eval`, in the study's `trials/`) of the config with the
  trial's values; it is scored on its best validation `best_metric` (whole images with `val_whole`), the number that
  picks its `best.pt`. Flags given to `training.hpo` (`--epochs 15 --epochs-decay 15`) apply to every trial: short
  trials ranked early is the usual trade. `--trial-folds 0 1 2` (with `--split-folds K`): each trial trains these
  folds and is scored on their mean. The test set is never scored by a trial.
- **Pruning**: `training.hpo` reads each trial's `metrics.csv` while it trains and reports every validation to
  Optuna; the median pruner stops trials clearly worse than the others at the same epoch, after
  `--prune-warmup` epochs (default a quarter of the planned ones). `--pruner none | hyperband`.
- **Sampler**: TPE (multivariate, constant liar for parallel trials) after `--startup-trials` random ones;
  `--sampler random`.
- **Several processes / pods** share one study through its journal file (`study.journal`): `--trials` is the total.
  A trial whose process died stays RUNNING: `--stale resume` (one process) continues its run from its checkpoint,
  `--stale fail` gives it up. Ctrl-C / SIGTERM stops the running trials and leaves them RUNNING.
- **The study folder**: `config.yaml` and `search_space.yaml` (what every trial starts from), `trials.csv` (state,
  value, values, epochs, run of every trial), `best.json`, `best.yaml` (the config with the best values: train or
  cross-validate it), `importance.json` (fANOVA, from 4 finished trials), `hpo_log.txt`, `configs/`, `logs/`,
  `trials/`. A finished trial keeps only `best.pt`, a pruned or failed one no checkpoint (`--keep-checkpoints`).
- `training.train` and `training.cv` refuse a config with `opt` left in it.
- Not searchable: what defines the data and the objective (`run`, `data`, `split` and `evaluation` sections,
  `seed`, `best_metric`, the validation sets), paths and bookkeeping.

## Boosting

`boost.stages: N` (or `--boost-stages N`): each fold of `training.cv` trains stage 1 (the model as configured), then
stage 2 on top of it, ... Stage k is a new generator trained on the usual losses of
F_k = F_{k-1} + 2ν·G_k(x, F_{k-1}(x)), with F_{k-1} frozen: it fits what the stages before it still get wrong
(gradient boosting / residual refinement; [`model/boost.py`](../model/boost.py)). Its last layer starts at zero, so
F_k starts as F_{k-1}.

```bash
python3 -m training.cv --config configs/pix2pix_equivariant/nucleus.yaml --dataset lmc1 --folds 5 --boost-stages 2
python3 -m training.cv --config ... --folds 0 --boost-stages 3            # the chain on one split
python3 -m training.cv --config <its config> ... --boost-stages 2 --cv-dir runs/<a finished CV>   # on top of its runs
python3 -m training.train --config ... --boost-prev runs/<stage 1 run> --run-name <name>_boost2   # one stage by hand
```

- `boost.shrinkage` (ν, default 1): the boosting learning rate; `boost.prev_input` (default true): G_k also sees
  F_{k-1}(x) as a second input channel (false: the image alone, as classical boosting).
- Stage k's runs are `<run_name>_boost<k>`; the summary lists them as `<arch>_boost<k>` next to `<arch>`, with
  the paired difference fold by fold, and `--ensemble` ensembles each stage on its own. Each stage's `eval_best/`
  scores the chain up to it.
- A stage's checkpoints hold the whole chain, rebuilt from the previous stages' run folders: keep them where they
  are. Not with `refocus.enabled`.

## Early stopping

In `validation.yaml`: `early_stop_patience` epochs without an improvement of the validation `best_metric` larger than
`early_stop_min_delta` stop the run (0 = off); `early_stop_smooth` averages the metric (EMA) first. The wait only
counts after `early_stop_start` epochs, by default `epochs` with `lr_policy: linear`: pix2pix's scores oscillate
while the lr is constant and usually improve once it decays, so it isn't stopped before the decay. With
`lr_policy: plateau` (lr x `plateau_factor` after `plateau_patience` epochs without a gain) it counts from the
start. `best.pt` is the best epoch either way; `summary.json` says where it stopped.

LMC2 (`configs/lmc2/validation.yaml`): the metric is the mean of SSIM and PCC on 48 whole validation images, its EMA
m_t = 0.6 m_{t−1} + 0.4 S_t must gain more than 0.001 within 7 epochs, and the wait starts with the decay (epoch 25
of a screening run, epoch 50 of the full schedule). The final model's folds stopped at epochs 57, 61 and 58, with
`best.pt` from epochs 47, 47 and 31.

## Settings

Values come from (later wins): the defaults in `config.py` → `.env` (machine paths) → the config → flags.
An experiment is a folder `configs/<experiment>/` with `preprocessing.yaml`, `split.yaml`, `model.yaml`,
`training.yaml`, `validation.yaml`, `evaluation.yaml`, and one file per organelle (`nucleus.yaml`, ...,
`all.yaml`) with what is particular to it; the organelle file's settings win, its rules are added to the
experiment's. For a new experiment, copy the folder. `training.yaml`:

| Setting | Default | What |
|---|---|---|
| `seed`, `device` | 42, `auto` | random seed; `auto` / `cuda` / `cpu` |
| `epochs`, `epochs_decay` | 100, 100 | epochs at the initial learning rate, then decaying to 0 |
| `samples_per_epoch`, `batch_images` | 2000, 4 | images per epoch; images per batch (× `patches_per_image` patches) |
| `lr`, `beta1` | 2e-4, 0.5 | Adam |
| `lr_d` | 0 | pix2pix: discriminator lr (0 = `lr`) |
| `optimizer`, `weight_decay` | `adam`, 0 | `adam` / `adamw` |
| `lr_policy` | `linear` | `linear` (constant, then decay) / `cosine` / `plateau` / `constant` |
| `plateau_factor`, `plateau_patience` | 0.5, 10 | `plateau`: lr x factor after patience epochs without a gain |
| `study_balance`, `balance_by` | `sqrt`, `[study]` | how often each group is sampled (`none` / `sqrt` / `equal`) and which groups; the size counts input slices, with `data_backend: lmdb` fields of view |
| `organelle_balance` | `none` | then how often the inputs with each organelle's target are drawn: `sqrt` / `equal` draw tubulin and actin more often (an input counts for its rarest organelle); the log prints the mix |
| `amp` | false | mixed precision (CUDA) |
| `num_workers` | 8 | processes loading patches |
| `stage` | `joint` | with refocusing: `pretrain_refocus` (no fluorescence) or `joint` |
| `init_from` | `''` | start the generator from a run folder's `latest.pt` (or a `.pt`), e.g. a pretraining |

The refocusing model's settings are a section of their own, `refocus.yaml` in an experiment folder (`refocus:` in
a single file, `--refocus-<setting>` as flags); so are the VQGAN's, `vq.yaml` (`vq:`, `--vq-<setting>`); see
[`model/`](../model/README.md).

Training patches come from the TIFFs (`data_backend: tiff`, in `data:`) or from the tiled LMDB store
(`data_backend: lmdb`, `lmdb_path`): faster, the same patches, its unit a field of view (uniformly, or weighted by
`study_balance` / `organelle_balance` / rule weights); see
[`../preprocessing/README.md`](../preprocessing/README.md#the-tiled-lmdb-store-data_backend-lmdb), which also
serves refocusing's pairs of slices.

The training data must be on the machine: the catalog (`index: db`; training needs write access to it, as it brings
its views and `focus` table up to date) and the images, in the folders `LMC_DATA_ROOTS` of `.env` lists (or
`--data-root`), each holding `Study_N/…` or `Files/Images/Study_N/…`. Validation and the final evaluation read the
TIFFs even when training reads the store. Without `--dataset`, a command started in a terminal asks which dataset;
one started in the background stops and names the choices.

## What a run writes

`runs/<arch>_<run_name>_<lmc1|lmc2>[_fold<k>]_<timestamp>/` (in `LMC_RUNS_DIR`), e.g. `pix2pix_nucleus_lmc1_...`:

| File | What |
|---|---|
| `config.yaml` | every setting, merged (resume and eval-only read it back) |
| `run_info.json` | git commit, torch version, GPU, start time, command |
| `split.json` | the split: groups, strata, shares, studies per set |
| `split_images.json` | every image of train / val / test, which were scored, what was left out and why |
| `log.txt`, `metrics.csv`, `curves.png` | everything printed; losses and validation metrics per epoch |
| `samples/epoch_XXX.png` | input, prediction and target of a few validation patches |
| `checkpoints/latest.pt`, `best.pt` | everything to resume (early stopping included); the generator with the best validation SSIM (pretrain_refocus: the lowest refocus L1) |
| `summary.json` | best epoch and score, epochs trained, whether early stopping stopped it |
| `refocus/epoch_XXX_*.png` | refocusing runs: the diagnostics' panel, ẑ-vs-z scatter and ω histograms |
| `eval_best/` | the final evaluation on the test set (see [`validation/`](../validation/README.md)) |
| `eval_best_val/` | in a CV fold: the validation fold's whole images |

## Files

| File | What |
|---|---|
| `config.py` | every setting: pydantic models, one per section (`cfg.model.equivariant`; flat names like `cfg.patch_size` work too), with types, ranges and checks; experiment folders; flags (`--help` shows each setting's description and default) |
| `train.py` | the command: data, model, training loop, validation, checkpoints, final evaluation |
| `cv.py` | K-fold cross-validation / both models side by side: runs in parallel, boosting chains, summary, ensemble |
| `hpo.py` | the hyperparameter search (Optuna): trials as training runs, pruning, shared studies, summary, `best.yaml` |
| `search_space.py` | `opt` markers in config files: their parsing, built-in ranges, what can't be searched |
| `early_stop.py` | early stopping on the validation metric |
| `run.py` | the run folder: log, run info, `metrics.csv`, curves, atomic checkpoint writes |
