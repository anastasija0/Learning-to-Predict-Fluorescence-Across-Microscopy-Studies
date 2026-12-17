#!/usr/bin/env bash
# The three preprocessing experiments of docs/appendix_preprocessing.tex on pix2pix, one night, three GPUs (one
# training job each), fold 0 of the LMC2 screening (25 + 25 epochs, the same 11 test studies as every LMC2 run):
#
#   gpu1   the reference (pix2pix, configs/lmc2/loss.yaml) and L, the flat field, side by side on one GPU
#          (L first builds the store's background maps on the CPUs, ~15 min, once)
#   gpu2   M, the targets denoised by Noise2Void (configs/lmc2/denoise.yaml; the N2V network first, ~10-15 min)
#   gpu3   N, Fourier amplitude mixing (configs/lmc2/fourier.yaml)
#
#   bash scripts/dev_pod_rcp.sh train --name pp-gpu1 --cpu 16 --memory 96G -- bash scripts/overnight_preproc.sh gpu1
#   bash scripts/dev_pod_rcp.sh train --name pp-gpu2 --cpu 16 --memory 96G -- bash scripts/overnight_preproc.sh gpu2
#   bash scripts/dev_pod_rcp.sh train --name pp-gpu3 --cpu 16 --memory 96G -- bash scripts/overnight_preproc.sh gpu3
#
# Or all of it one after another on a single GPU (~3x longer): bash scripts/overnight_preproc.sh all
# SMOKE=1: each in minutes (one epoch of 64 patches, 4 images, 20 N2V steps), in runs/smoke_lmc2_<step>: do it once
# first. FOLDS="0 1": two folds of each, side by side on its GPU. Rerunning is safe: what finished is skipped, what
# was interrupted resumes. Then (no GPU): bash scripts/cv_lmc2.sh board, and bash scripts/cv_lmc2.sh report.

set -uo pipefail
cd "$(dirname "$0")/.."
export ARCHS="${ARCHS:-pix2pix}"
export FOLDS="${FOLDS:-0}"

case "${1:-}" in
  gpu1)
    bash scripts/cv_lmc2.sh loss & a=$!
    bash scripts/cv_lmc2.sh flatfield & b=$!
    wait $a; ra=$?
    wait $b; rb=$?
    exit $(( ra || rb )) ;;
  gpu2) exec bash scripts/cv_lmc2.sh denoise ;;
  gpu3) exec bash scripts/cv_lmc2.sh fourier ;;
  all)  exec bash scripts/cv_lmc2.sh loss flatfield denoise fourier ;;
  *) echo "usage: bash scripts/overnight_preproc.sh gpu1 | gpu2 | gpu3 | all   (SMOKE=1, FOLDS=\"0 1\", ARCHS=...)" >&2
     exit 2 ;;
esac
