# `scripts/`: running the experiments

Shell entry points around the Python package. Each script's header comment lists its options; this page says
which one to use for what. Run them from the repository folder.

## Experiments

| Script | What it runs |
|---|---|
| [`cv_lmc2.sh`](cv_lmc2.sh) | **The main experiments (LMC2).** `bash scripts/cv_lmc2.sh <step> [<step> ...]` trains the cross-validation of each step of [`configs/lmc2/`](../configs/README.md#lmc2-the-screening-steps) (A–W, the wavelet steps `wavelet_n*`, the VQGAN steps X–Xf). `board` ranks the finished steps, `report` writes their PDF reports, `summary` lists what is done. Options as environment variables: `MODE=screen` (folds 0–2, 25 + 25 epochs; default) or `full` (5 folds, the config's schedule, then the ensemble), `ARCHS=unet` or `pix2pix`, `FOLDS=k` (one fold), `GPU=g`, `SMOKE=1` (minutes, to check the chain). |
| [`queue_lmc2.sh`](queue_lmc2.sh) | Steps R–W on three GPUs: `smoke`, then one `lane` per fold (`FOLD=k GPU=k`), `board` at the end. |
| [`queue_final.sh`](queue_final.sh) | **The final model:** `wavelet_n4_unet_scale` on the U-Net with the full schedule (50 + 50 epochs) on folds 0–2, next to the U-Net's `scale` screen, one `lane` per fold (`FOLD=k`), or `all` on a machine with three GPUs; `finish` then builds the ensembles and the boards. |
| [`cv_lmc1.sh`](cv_lmc1.sh) | pix2pix vs the U-Net on LMC1, 5 folds, split by study and by field of view. |
| [`cv_lmc1_steps.sh`](cv_lmc1_steps.sh), [`cv_lmc1_eq32.sh`](cv_lmc1_eq32.sh) | The LMC1 model steps one at a time (D4 networks, robustness, refocusing), with 16 or 32 fields. |
| [`overnight_preproc.sh`](overnight_preproc.sh), [`overnight_preproc_v2.sh`](overnight_preproc_v2.sh) | The flat-field, Noise2Void and Fourier preprocessing steps, fold 0, one night on three GPUs. |

A typical round on the RCP cluster, from the jumphost. Each job gets one GPU, so `GPU=0` inside the job:

```bash
bash scripts/dev_pod_rcp.sh train --name l2-scale --cpu 16 --memory 96G -- \
    bash -lc 'cd /scratch/<user>/ML-Second-Project && ARCHS=unet GPU=0 bash scripts/cv_lmc2.sh scale'
bash scripts/cv_lmc2.sh board            # no GPU: any time, unfinished folds are left out
bash scripts/cv_lmc2.sh report           # on the jumphost (LaTeX does not run inside the pods)
```

## Cluster and machine setup

| Script | What it does |
|---|---|
| [`setup_rcp_ssh.sh`](setup_rcp_ssh.sh) | One-time SSH setup for the EPFL RCP jumphost (each person with their own account). |
| [`dev_pod_rcp.sh`](dev_pod_rcp.sh) | Run:ai pods on RCP: `start` (interactive pod with a shell), `train --name ... -- <command>` (a training job that keeps running after you disconnect), `shell`, `status`, `logs`, `list`, `stop`. |
| [`drive_setup.sh`](drive_setup.sh), [`drive_setup.ps1`](drive_setup.ps1) | Connect rclone to Google Drive once (Linux/macOS, Windows), for the scraper's uploads. |

## Other

| Script | What it does |
|---|---|
| [`calibrate_vqgan_fourier.py`](calibrate_vqgan_fourier.py) | Before a large VQGAN run: measures the complex Fourier loss's coefficient on training crops and runs one full GAN update. |
| [`eda_figures.py`](eda_figures.py) | The report's EDA figures (study sizes by modality, width of a 257-px patch, modality × organelle coverage) as PDFs in `report/figures/eda/`, from the catalogue only: `python scripts/eda_figures.py --ssh rcp` (or `--db` with a local copy of the server's `lmc.db`). Prints the numbers the report quotes. |
