#!/usr/bin/env bash
set -euo pipefail

export ARCHS=pix2pix MODE=screen PER_GPU=1
export FOLDS="${FOLDS:-0 1 2}"

case "${1:-}" in
  variance|segmentation_mask|lmsf_target|loss)
    bash scripts/cv_lmc2.sh "$1"
    ;;

  baseline_lmsf)
    bash scripts/cv_lmc2.sh loss
    bash scripts/cv_lmc2.sh lmsf_target
    ;;

  all)
    bash scripts/cv_lmc2.sh loss variance segmentation_mask lmsf_target
    ;;

  *)
    echo "Usage: $0 variance|segmentation_mask|lmsf_target|loss|baseline_lmsf|all" >&2
    exit 2
    ;;
esac
