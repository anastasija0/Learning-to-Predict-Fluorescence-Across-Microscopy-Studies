# `src/`: running everything

The code is one installable package with nine parts. Each folder has a README with its commands and options;
this page is the whole pipeline, in the order you run it. Run every command from the repository folder.

| Folder | What it does | Commands |
|---|---|---|
| [`catalog/`](catalog/README.md) | The SQLite catalog of the dataset (`data/lmc.db`), machine settings (`.env`) | `catalog.db`, `catalog.focus` |
| [`scraping/`](scraping/README.md) | Downloads the data, reads each image's metadata into the catalog | `scraping.fetch_lmc2`, `scraping.index_archive`, `scraping.fetch` |
| [`eda/`](eda/README.md) | Exploratory data analysis of a dataset from the catalog: shares, optics, intensities, focus, foreground, suspicious images | `eda.report` |
| [`preprocessing/`](preprocessing/README.md) | Pairs, rules, the train / val / test split, normalisation, patches, the tiled store | `preprocessing.split`, `preprocessing.build_store` |
| [`model/`](model/README.md) | The U-Net, pix2pix and the VQGAN, their D4-equivariant networks, the losses, latent refocusing | (used by training) |
| [`training/`](training/README.md) | Settings, the training command, cross-validation, run folders | `training.train`, `training.cv` |
| [`validation/`](validation/README.md) | Metrics, whole-image prediction, blending windows, evaluation | `validation.leaderboard`, `training.train --eval-only` |
| [`inference/`](inference/README.md) | Predictions for new transmitted-light images from a trained run | `inference.predict`, `inference.bundle` |
| [`reporting/`](reporting/README.md) | A PDF lab report (LaTeX) of a run, a cross-validation, or several compared | `reporting.report` |

## 0. Once per machine

```bash
pip install -e ".[train]"            # the package (PyTorch comes with the Docker image, or install it yourself)
pip install --no-deps escnn==1.0.11 && pip install lie-learn pymanopt autograd joblib   # the D4-equivariant networks
pip install pytest                   # only for the tests
```

`-e` (editable) keeps the package pointing at this folder, so edits apply at once and `data/` and `runs/` stay in the
repository. Without installing (e.g. in a fresh pod), `export PYTHONPATH=$PWD/src` does the same.

Where things are on this machine (the catalog, the image folders, the runs) is set in `.env` at the repository
root: `.env.example` is the template, [`catalog/`](catalog/README.md#where-things-are-env) lists the variables.
Without a `.env`, everything is inside the repository. In an RCP pod the scratch volume is mounted at `/scratch`:

```bash
export LMC_SCRATCH=/scratch/<user>              # in a pod started with scripts/dev_pod_rcp.sh
export LMC_ENV_FILE=none                        # ignore .env: the repository's own data/
```

## 1. The data and the catalog

Light My Cells 2 (the organisers' share, 563 GB; about 680 GB free while it unzips), in the background on the server:

```bash
nohup python3 -m scraping.fetch_lmc2 > lmc2.log 2>&1 &  # download, unzip, fill data/lmc.db and the best focus
tail -f lmc2.log                                        # stop: pkill -INT -f scraping.fetch_lmc2; rerun to continue
```

Light My Cells 1 (BioImage Archive, S-BIAD1047), uploaded to Google Drive (connect rclone once, see
[`scraping/`](scraping/README.md#setup)):

```bash
python3 -m scraping.index_archive                       # lists every file of the study in the catalog
python3 -m scraping.fetch                               # downloads, reads metadata, uploads to Drive (LMC_REMOTE)
```

Both can be stopped and rerun: they continue where they stopped. `python3 -m catalog.db` creates or checks the
catalog on its own, `python3 -m catalog.focus` rebuilds the best focus of every stack; the scrapers do both.

## 2. The tiled training store

Built once per dataset, on the machine that trains ([`preprocessing/`](preprocessing/README.md#the-tiled-lmdb-store-data_backend-lmdb)):

```bash
python3 -m preprocessing.build_store --dataset lmc2 --out data/lmc2.lmdb             # resumable
python3 -m preprocessing.check_store --dataset lmc2 --lmdb-path data/lmc2.lmdb --n 1000
```

## 3. Look at the data and the split, without training

```bash
python3 -m eda.report --dataset LMC_2026                                    # the dataset, from the catalog
python3 -m preprocessing.split --config configs/lmc2/loss.yaml --dataset lmc2
python3 -m preprocessing.split --config configs/lmc2/loss.yaml --dataset lmc2 --images split_images.json
```

`--dataset` is `lmc2` (LMC_2026) or `lmc1` (S-BIAD1047).

## 4. Train

The report's experiments are cross-validations of the steps in `configs/lmc2/`
([`configs/`](../configs/README.md#lmc2-the-screening-steps), [`scripts/`](../scripts/README.md)):

```bash
ARCHS=unet bash scripts/cv_lmc2.sh loss                                    # one step: folds 0-2, 25 + 25 epochs
MODE=full FOLDS="0 1 2" ARCHS=unet bash scripts/cv_lmc2.sh wavelet_n4_unet_scale   # the final model
bash scripts/cv_lmc2.sh board                                              # rank the finished steps
```

One run of any config, with any setting as a flag ([`training/`](training/README.md)):

```bash
nohup python3 -m training.train --config configs/lmc2/loss.yaml --dataset lmc2 > train.log 2>&1 &
```

Each run writes a folder in `runs/` (or `LMC_RUNS_DIR`): settings, the split, every image it used, metrics per
epoch, checkpoints, and the final evaluation. The Light My Cells 1 experiments (pix2pix baselines, D4 networks,
latent refocusing) are in `configs/pix2pix_*` and `configs/refocus_*`, run by `scripts/cv_lmc1*.sh`.

## 5. Continue, evaluate again, report

```bash
python3 -m training.train --resume runs/<run>                                    # after the pod stopped (12 h)
python3 -m training.train --eval-only runs/<run> --checkpoint best               # evaluate again
python3 -m training.train --eval-only runs/<run> --eval-window tukey:alpha=0.5   # another blending window
python3 -m reporting.report runs/<cv folder>                                     # a PDF report
```

## 6. Predict new images

```bash
python3 -m inference.predict --run runs/<run> --input image.ome.tiff ... --out predictions/
```

One float32 TIFF per organelle per input: the network's prediction; see [`inference/`](inference/README.md).

## 7. Tests

```bash
pytest                               # on a small synthetic catalog: no data, no GPU
```

See [`tests/`](../tests/README.md) for the areas covered and the failures to expect on Windows.
