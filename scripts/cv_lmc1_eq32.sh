#!/usr/bin/env bash
# cv_lmc1_steps.sh's equivariant steps with networks twice as wide: 32 regular fields instead of 16 (generator
# 10.2M -> 40.8M parameters, discriminator 0.52M -> 2.07M; configs/pix2pix_equivariant/*_eq32.yaml). Each is a
# 5-fold cross-validation on all of LMC1 (every study, every input slice, all four organelles), pix2pix and the
# U-Net, trained from the tile store.
#
#   bash scripts/cv_lmc1_eq32.sh equivariant        # study split, as trained so far (all_eq32.yaml): against
#                                                   #   cv_eq16_all, what the width alone gives
#   bash scripts/cv_lmc1_eq32.sh robust             # study split, balanced mix + augmentation (all_robust_eq32.yaml):
#                                                   #   against equivariant's CV
#   bash scripts/cv_lmc1_eq32.sh equivariant-fov    # field-of-view split (all_fov_eq32.yaml): against cv_eq16_all_fov
#   bash scripts/cv_lmc1_eq32.sh robust-fov         # field-of-view split, balanced mix + augmentation
#                                                   #   (all_robust_fov_eq32.yaml): against equivariant-fov's CV
#   bash scripts/cv_lmc1_eq32.sh ensemble           # each finished CV's 5 fold models as one, on the test set
#   bash scripts/cv_lmc1_eq32.sh summary            # every CV's summary, side by side (no GPU)
#   bash scripts/cv_lmc1_eq32.sh compare            # the ensembles' SSIM / PCC per organelle, 16 vs 32 fields
#
# Cost (estimated from the 16-field CV, not measured): the convolutions do ~4x the work, so a step goes from ~0.5 s
# to ~2 s (two runs on one GPU) and a fold job (pix2pix and the U-Net side by side) from ~5 h to ~18-20 h.
# One RCP training job per fold, all writing into the step's CV folder; then, once every fold is done, the ensemble:
#   for k in 0 1 2 3 4; do
#     bash scripts/dev_pod_rcp.sh train --name eq32-f$k --cpu 16 --memory 96G --env FOLDS=$k \
#         -- bash scripts/cv_lmc1_eq32.sh equivariant
#   done
#   bash scripts/dev_pod_rcp.sh train --name eq32-ens --cpu 16 --memory 96G -- bash scripts/cv_lmc1_eq32.sh ensemble
# Without FOLDS one job trains the 5 folds one after the other and makes the ensemble at the end.
# ARCHS=unet: the U-Net alone (default: pix2pix and the U-Net); the job's GPU then trains two folds side by side.
#
# PER_GPU=1: one run at a time on the job's GPU (pix2pix, then the U-Net) if two 32-field runs don't fit in its
# memory (activations are ~2x the 16-field ones'): twice the time per fold job.
# SMOKE=1: fold 0 only, one epoch of 64 patches, 4 images everywhere, in runs/smoke_<step>: the whole chain in
# minutes, before the real run.
#
# Rerunning a step (or a fold) is safe: training.cv skips what is finished in its --cv-dir and resumes what was
# interrupted. Don't start the same fold twice at once: both would train the same runs.
# Settings live in the experiments' YAML; only the machine's paths and the parallelism are flags here.

set -uo pipefail
# two runs share the GPU: let PyTorch's cache grow and shrink in place instead of fragmenting
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STEP="${1:-${STEP:-}}"
STORE="${LMC1_STORE:-/scratch/anstojan/ML-Second-Project/data/lmc1.lmdb}"
if [[ "${PER_GPU:-2}" == "1" ]]; then
  JOBS=(--jobs 1 --gpus 0)                     # one run at a time on the job's GPU
else
  JOBS=(--jobs 2 --gpus 0 0)                   # two runs side by side on the job's one GPU
fi

COMMON=(
  --dataset lmc1 --folds 5
  --data-backend lmdb --lmdb-path "$STORE" --lmdb-readahead   # training patches from the store
  "${JOBS[@]}"
)
FOLDS="${FOLDS:-}"
if [[ -n "$FOLDS" ]]; then
  read -r -a fold_list <<< "$FOLDS"            # FOLDS="0" or FOLDS="0 1"
  COMMON+=(--run-folds "${fold_list[@]}")
fi
SUFFIX=""
if [[ "${SMOKE:-0}" == "1" ]]; then
  COMMON+=(--run-folds 0 --epochs 1 --epochs-decay 1 --samples-per-epoch 64 --val-pairs 4 --val-whole 4
           --eval-pairs 4 --save-predictions 1)
  SUFFIX="_smoke"
fi

cv() {                                         # cv <cv dir> <training.cv arguments...>
  local dir="$1"; shift
  [[ -n "$SUFFIX" ]] && dir="runs/smoke_$(basename "$dir")"
  echo "== $(date '+%F %T') $STEP -> $dir"
  python3 -m training.cv "$@" "${COMMON[@]}" --cv-dir "$dir" || return 1
  if [[ -z "$SUFFIX" && -z "$FOLDS" ]]; then   # all folds trained here: the 5 fold models as one, on the test set
    python3 -m training.cv --ensemble "$dir"
  fi
}

STEP_DIRS=(runs/cv_eq32_all_lmc1_study_5fold runs/cv_eq32_robust_lmc1_study_5fold
           runs/cv_eq32_all_lmc1_fov_5fold runs/cv_eq32_robust_lmc1_fov_5fold)
# the 16-field CVs they compare with, fold by fold (scripts/cv_lmc1_steps.sh: the same folds)
EQ16_DIRS=(runs/cv_eq16_all_lmc1_study_5fold runs/cv_eq16_robust_lmc1_study_5fold
           runs/cv_eq16_all_lmc1_fov_5fold runs/cv_eq16_robust_lmc1_fov_5fold)
read -r -a ARCHS <<< "${ARCHS:-pix2pix unet}"  # ARCHS=unet: the U-Net alone

case "$STEP" in
  equivariant)
    cv runs/cv_eq32_all_lmc1_study_5fold --config configs/pix2pix_equivariant/all_eq32.yaml --archs "${ARCHS[@]}" ;;
  robust)
    cv runs/cv_eq32_robust_lmc1_study_5fold --config configs/pix2pix_equivariant/all_robust_eq32.yaml \
       --archs "${ARCHS[@]}" ;;
  equivariant-fov)
    cv runs/cv_eq32_all_lmc1_fov_5fold --config configs/pix2pix_equivariant/all_fov_eq32.yaml \
       --archs "${ARCHS[@]}" ;;
  robust-fov)
    cv runs/cv_eq32_robust_lmc1_fov_5fold --config configs/pix2pix_equivariant/all_robust_fov_eq32.yaml \
       --archs "${ARCHS[@]}" ;;
  ensemble)
    # every CV here whose folds are all finished (training.cv skips an architecture with a fold missing); a CV whose
    # ensembles are all scored already is skipped (--ensemble would score them again)
    for dir in "${STEP_DIRS[@]}"; do
      [[ -d "$dir" ]] || continue
      done_all=1
      for arch in "${ARCHS[@]}"; do
        [[ -f "$dir/eval_ensemble_${arch}/metrics.json" ]] || done_all=0
      done
      if [[ "$done_all" == "1" ]]; then
        echo "== $dir: ensembles already scored (delete its eval_ensemble_* to score them again)"
      else
        python3 -m training.cv --ensemble "$dir"
      fi
    done
    exit 0 ;;
  summary)
    for dir in "${EQ16_DIRS[@]}" "${STEP_DIRS[@]}"; do
      [[ -d "$dir" ]] && python3 -m training.cv --summarize "$dir"
    done
    exit 0 ;;
  compare)
    # the ensembles on the test set: SSIM / PCC per organelle, and their mean over the organelles
    # (the headline averages the images instead, 88% of them nucleus and mitochondria)
    for dir in "${EQ16_DIRS[@]}" "${STEP_DIRS[@]}"; do
      for arch in "${ARCHS[@]}"; do
        f="$dir/eval_ensemble_${arch}/metrics.json"
        [[ -f "$f" ]] || continue
        python3 - "$f" "$(basename "$dir") $arch" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))["by_organelle"]
cells = "  ".join(f"{o[:4]} {v['ssim']:.3f}/{v['pcc']:.3f}" for o, v in sorted(m.items()))
mean = (sum(v["ssim"] for v in m.values()) / len(m), sum(v["pcc"] for v in m.values()) / len(m))
print(f"{sys.argv[2]:44s} {cells}   mean {mean[0]:.3f}/{mean[1]:.3f}")
EOF
      done
    done
    exit 0 ;;
  *)
    echo "usage: bash scripts/cv_lmc1_eq32.sh equivariant | robust | equivariant-fov | robust-fov | ensemble |" \
         "summary | compare   (SMOKE=1 for a quick check, FOLDS=k for one fold, PER_GPU=1 for one run per GPU," \
         "ARCHS=unet for the U-Net alone)" >&2
    exit 2 ;;
esac
