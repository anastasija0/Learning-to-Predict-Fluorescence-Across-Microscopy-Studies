# `tests/`: the test suite

```bash
pip install -e ".[train]" pytest
pytest -q                                   # everything, about 5 to 12 minutes on a laptop CPU
pytest -q tests/test_store.py               # one file
pytest -q -k "physical_scale"               # tests whose name matches
```

The tests run on a **small synthetic catalog and synthetic images** that they create in a temporary folder, so they
need neither the dataset nor a GPU. `escnn` is needed for the equivariant tests, and they are skipped without it.
Whole training runs are a few steps long. They check that the chain runs and that the files come out, not that
a model is good.

| Area | Files |
|---|---|
| Data: catalog, pairs, split, rules | `test_catalog.py`, `test_catalog_merge.py`, `test_pairs.py`, `test_split.py`, `test_rules.py`, `test_names.py`, `test_manifest.py`, `test_lmc2_fetch.py`, `test_settings.py` |
| Images and patches | `test_images.py`, `test_store.py` (tiled LMDB store, physical scale), `test_augment.py`, `test_preprocessing_methods.py` (flat-field, Noise2Void, Fourier mixing), `test_wavelet.py` (D4-equivariant Haar features), `test_windows.py` (stitching) |
| Models and losses | `test_models.py`, `test_multi.py` (four organelles, masked losses), `test_equivariant.py`, `test_metadata.py` (FiLM), `test_boost.py`, `test_spectral.py`, `test_shape_losses.py` (Dice, MS-SSIM, foreground weighting, Fourier terms, segmentation head), `test_vqgan.py` (VQGAN, quantizers, LPIPS), `test_vqgan_equivariant.py` (the D4 VQGAN commutes with all 8 rotations and flips), `test_refocus.py`, `test_refocus_spectral.py` |
| Training and configs | `test_training.py` (whole runs), `test_cv.py`, `test_hpo.py`, `test_search_space.py`, `test_config.py`, `test_experiments.py` (experiment folders: section files plus one file per organelle) |
| Evaluation, inference and reports | `test_leaderboard.py` (our metrics equal the organisers' code), `test_fast_metrics.py` (the GPU metrics equal `metrics.py`; whole-image validation picks `best.pt`), `test_features.py`, `test_bundle.py` (a CV's fold models as one TorchScript file), `test_eda.py`, `test_report.py` |
| Regressions across stages | `test_pipeline_audit.py` (checkpoint identity, cohort selection, image provenance), `test_review_regressions.py` (cases from the LMC2 implementation review) |

`data/` holds the regression fixtures: saved weights, inputs and outputs of the networks as the code was before a
change (`baseline_forward.pt` for the plain pix2pix, `equivariant_forward.pt` for the D4 one, with
`equivariant_phase1_basis.pt`, the D4 networks' sampled bases of that code). With the new options off, the networks
must still give exactly those outputs.

## Known failures on Windows

The suite is run on Linux (the RCP pods). On Windows:
- `test_settings.py::test_paths_resolve_against_the_repository` fails on path separators.
- `test_training.py::test_whole_run_on_lmc1` fails when it reads a log with "µ"; set `PYTHONUTF8=1`.
- `test_store.py`, `test_metadata.py` and the lmdb cases of `test_pipeline_audit.py` and `test_review_regressions.py`
  can fail with "paging file too small" under memory pressure; they pass when run alone.
- `test_catalog_merge.py` is not collected: it uses `os.geteuid`, which Windows lacks.
- `test_review_regressions.py::test_recovery_cannot_claim_an_active_hpo_study` needs `fcntl` (Linux only).
- `test_cv.py::test_writers_with_the_same_pid_each_get_a_temporary_file_of_their_own`: file replacement can be
  denied while another process holds the file.
- `test_pipeline_audit.py::test_standalone_input_rules_match_validation`: `catalog.naming.parse` does not read a
  file name out of a full Windows path (backslashes), so a rule on `z` finds no value.

`test_leaderboard.py::test_official_metrics_equal_the_organisers_code` fails with some scikit-image versions (SSIM
tolerance).
