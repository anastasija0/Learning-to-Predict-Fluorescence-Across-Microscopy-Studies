# `reporting/`: PDF reports of runs

A lab report of a folder in `runs/`, written as LaTeX and compiled to a PDF. Give it a run folder, a
cross-validation folder, or several folders to compare. Everything in the report comes from the folder's files;
nothing is trained or predicted again.

## Commands

```bash
python3 -m reporting.report runs/lmc2_screen_loss                       # a CV folder  -> runs/lmc2_screen_loss/report/
python3 -m reporting.report runs/lmc2_screen_loss/unet_..._fold0_...    # one run      -> <run>/report/
python3 -m reporting.report runs/lmc2_screen_*                          # compared     -> runs/reports/lmc2_screen/
python3 -m reporting.report runs/a runs/b --name a_vs_b                 # compared     -> runs/reports/a_vs_b/
python3 -m reporting.report runs/lmc2_screen_loss --out /tmp/rep        # anywhere else
python3 -m reporting.report runs/lmc2_screen_loss --no-pdf              # the .tex only
python3 -m reporting.report runs/lmc2_screen_loss --panels 8            # image panels, spread over the organelles (default: a run 8, a CV 4 images x its folds)
bash scripts/cv_lmc2.sh report                                          # every LMC2 step's CV folder, then all compared
```

Each report folder holds `report.tex`, `report.pdf`, `figures/` (the plots as PDF, the copied image panels) and
`compile.log`. Running the command again replaces them. The report folder doesn't disturb training: `training.cv`
and `validation.leaderboard` only read subfolders that have a `summary.json`.

## LaTeX

The PDF is compiled with [Tectonic](https://tectonic-typesetting.github.io), a single binary that downloads the
LaTeX packages it needs once. The report looks for it, in order, in `$TECTONIC`, on the `PATH`, and in `tools/tectonic`
next to the repository: on the RCP server that is `/mnt/lib/scratch/gduric/tools/tectonic`, which a pod sees
as `/scratch/gduric/tools/tectonic`. Its downloaded packages are kept in the `tectonic-cache/` folder next to it.
Without Tectonic the `.tex` is still written; compile it anywhere with `tectonic -X compile report.tex` (or
`pdflatex`, twice).

## What a report holds

| | Run | CV folder | Comparison |
|---|---|---|---|
| Summary box | status, model, best epoch, SSIM / PCC per organelle, time, machine | folds, model, runs, mean of the folds (test, validation), ensembles | entries, folds compared, Mean Position |
| Findings | rule-based (below) | the same, per architecture or boosting stage | ranking, columns won, best per fold |
| Settings | config.yaml, grouped | the same | only the settings that differ |
| Data split | split.json: sets, targets per organelle, validation and test studies | folds.json: validation studies per fold | |
| Training | losses, validation, learning rate, time per epoch; per organelle; epoch table; training sample | every fold's curves | mean validation curve per entry |
| Scores | per evaluation: n, SSIM, PCC, MAE, E_dist, C_dist, input-as-prediction; the 14 leaderboard columns | per fold and their mean, best fold in bold; the 14 columns | mean of the shared folds, best in bold; the 14 columns; every fold |
| Breakdowns | per-image boxes; per study, modality and focus band (test and validation) | the same, one column per fold | heatmaps per study |
| Image panels | the evaluation's saved panels | the same images from every fold | |
| Log | its key lines | cv_log.txt | |

Numbers below 0.40 are red in the breakdown tables. The best value per column (per row in the 14-column tables)
is bold.

**Findings** are fixed rules, thresholds in `findings.py`:

- where training stopped, and how much validation gained in each learning-rate phase;
- the weakest test studies per organelle, and the ones below 0.40;
- organelles whose SSIM and PCC differ by 0.25 or more;
- the test-minus-validation gap;
- for a CV, the fold-to-fold range, studies weak in every fold, and ensembles against the fold mean.

**Comparisons** rank the folders that have test scores, on the folds they all have (the others are listed as not
scored yet). The ranking is the challenge's: the mean over the 14 leaderboard columns of each folder's position
(`validation.leaderboard`).

## Files

| File | What it does |
|---|---|
| `collect.py` | Reads the folders: config.yaml, log.txt, metrics.csv, summary.json, run_info.json, split.json, eval_*/ (metrics.json, per_image.csv, panels/), samples/; a CV's folds.json and cv_log.txt |
| `stats.py` | Means per organelle, over folds, per study; the 14 leaderboard columns |
| `findings.py` | The rule-based findings |
| `figures.py` | The plots (matplotlib, saved as PDF) |
| `latex.py` | The LaTeX document (booktabs tables, summary box) and the Tectonic compile |
| `report.py` | The three kinds of report and the command |
