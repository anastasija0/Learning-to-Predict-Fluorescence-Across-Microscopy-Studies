# `eda/`: exploratory data analysis

A dataset summary from the catalog. Images are read only where the catalog lacks their statistics. The dataset is
too large to explore image by image on a laptop, so the summary runs where the data is (the RCP server) and writes
small files to copy back.

```bash
python3 -m eda.report --dataset S-BIAD1047                                # LMC1, from the catalog only: seconds
python3 -m eda.report --dataset LMC_2026 --compute-missing --workers 16   # LMC2, + statistics read from the images
python3 -m eda.report --dataset LMC_2026 --compute-missing --sample 30    # at most 30 images per study and channel
python3 -m eda.report --config configs/lmc2/loss.yaml --dataset lmc2      # with that run's normalisation and tiles
```

Outputs go to `eda/<dataset>/`, or to `--out`:

| File | What |
|---|---|
| `summary.json` | Everything, by dataset, modality, organelle and study. |
| `studies.csv` | One row per study: modality, organelles, fields of view, pixel size, intensities, focus. |
| `images.csv` | One row per image: catalog metadata, pixel statistics, and the foreground of each training target (share above `fg_thresh` and above Otsu's threshold; tiles kept for training). |
| `flags.csv` | Suspicious images, one row per image and reason: dark, saturated, mostly zero, and, for training targets, low contrast (almost empty) or a bright tail (hot pixels). The thresholds are at the top of `summarize.py`; consistency checks such as incomplete stacks are in `summary.json`. |
| `cache.jsonl` | What was read from the images, so an interrupted run continues. |

| File | What it does |
|---|---|
| [`report.py`](report.py) | The command: reads the catalog, brings its views and focus table up to date, writes the files above. |
| [`collect.py`](collect.py) | The per-image table: catalog metadata, pixel statistics, and the foreground of each training target. |
| [`summarize.py`](summarize.py) | The summaries, consistency checks and flags, with the thresholds that define them. |

The report's Figure 1 (study sizes by modality, physical width of a 257 px patch) and the numbers its data section
quotes come from [`scripts/eda_figures.py`](../../scripts/eda_figures.py), which reads only the catalog
(`--ssh <host>` on the server, or `--db` with a local copy).

The exploration behind them is
[`notebooks/lmc2_exploratory_data_analysis.ipynb`](../../notebooks/lmc2_exploratory_data_analysis.ipynb), in git
without its outputs (running it draws the figures; clear them before committing a change: `jupyter nbconvert
--clear-output --inplace notebooks/lmc2_exploratory_data_analysis.ipynb`). It reads the catalog `data/lmc.db` and
the saved split `runs/lmc2_screen_loss/folds.json` on the RCP storage, mounted or over `ssh rcp` (`LMC2_EDA_ROOT`,
`LMC2_EDA_SSH` choose others). It covers fields of view per study and organelle, the physical width of a training
patch, quality checks of input and target planes, input sharpness against distance from focus, and examples of the
foreground mask.
