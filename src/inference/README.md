# `inference/`: predicting new images

The challenge inference command: fluorescence predictions for transmitted-light images that aren't in the catalog,
from a trained run.

```bash
python -m inference.predict --run runs/<run> --input image.ome.tiff [more.ome.tiff ...] --out predictions/
python -m inference.predict --run runs/<run> --input in/*.ome.tiff --out predictions/ --checkpoint latest --whole
```

For each input (one transmitted-light image: bright field, phase contrast or DIC, at any focal plane) it writes one
float32 TIFF per organelle the run predicts, `<out>/<input name>_<Organelle>.tiff`, with values in [0, 1]. Each
image is normalised with its own percentiles (`norm_lo`, `norm_hi`), and resampled to the run's `pixel_size_um` and
back if the run used one (the pixel size is read from the OME-XML).

| Option | Default | What |
|---|---|---|
| `--run` | | the run folder (`config.yaml` and `checkpoints/`) |
| `--input` | | one or more OME-TIFFs |
| `--out` | | the folder for the predictions (created) |
| `--checkpoint` | `best` | `best`, `latest`, or a `.pt` file |
| `--device` | `auto` | `auto` (the run's `device`), `cuda` or `cpu` |
| `--whole` / `--no-whole` | the run's `eval_whole` | one pass over the image padded to an exact size, or tiles of the patch size blended with `eval_window` every `eval_stride` |

An equivariant run (`model.equivariant`) predicts with its generator exported to plain PyTorch (`eq_export`), and
`--whole` keeps it exactly equivariant on any image size: the image is reflect-padded to the next 2^depth·m + 1 px
and cropped back.

Standalone prediction applies the run’s input normalization and resampling rules to each image.
For an array, pass `modality="BF"`, `"PC"`, or `"DIC"` when a rule uses modality. TIFF prediction also
reads the filename and OME metadata. A rule that changes input settings using unavailable information,
such as the target fluorescence label, raises an error naming that rule.

From Python: `load_run(run_dir, checkpoint, device)` → `(model, cfg, epoch)`, then
`predict_array(model, cfg, image, pixel_size)` → `{organelle: array}` or `predict_file(model, cfg, path, out_dir)`.

## One file per ensemble (`bundle.py`)

The fold models of a cross-validation, packed into one TorchScript file for the submission: the folds that
`python -m training.cv --ensemble` averages (each run's `best.pt`, the equivariant ones exported to plain PyTorch),
traced as one network that returns the mean of their predictions.

```bash
python -m inference.bundle runs/lmc2_screen_loss            # -> runs/lmc2_screen_loss/ensemble_unet.pt
python -m inference.bundle runs/cv_all_lmc1_study_5fold_lmdb # one file per architecture: ensemble_pix2pix.pt, ensemble_unet.pt
python -m inference.predict --run runs/lmc2_screen_loss/ensemble_unet.pt --input image.ome.tiff --out predictions/
```

The network takes tiles `(N, 1, P, P)` in [0, 1] and returns `(N, C, P, P)` in [0, 1], C = the organelles in
`info["organelles"]` order. Loading it needs PyTorch only (the version that wrote it or newer), no escnn and no
code of this repository:

```python
extra = {"lmc_ensemble.json": ""}
net = torch.jit.load("ensemble_unet.pt", map_location="cuda", _extra_files=extra).eval()
info = json.loads(extra["lmc_ensemble.json"])
```

`info` holds what the rest of the prediction needs: the patch size and tile blending (`tiles`: `eval_stride`,
`eval_window`), the input normalisation (`normalisation`: `norm_lo`, `norm_hi`, `pixel_size_um`, input corrections),
`amp` (the runs predicted under float16 autocast on a GPU), the folds (run, epoch, validation score), the ensemble's test scores,
the check of the traced network against the folds' own models, and the first fold's `config.yaml`. With this
repository, `inference.bundle.load(path, device)` gives `(model, cfg, info)` for `predict_array`, and `--run` above
takes the file.

Runs that can't be packed: boosting stages after the first, refocusing runs, runs conditioned on metadata.

| File | What |
|---|---|
| `predict.py` | the command, `load_run`, `predict_array`, `predict_file` |
| `bundle.py` | `python -m inference.bundle`: a CV's fold models as one TorchScript file; `load`, `read_info` |
