#!/usr/bin/env bash
# The project's models on all of LMC1, one step at a time: each a 5-fold cross-validation on every study, every
# input slice and all four organelles, with the baseline's split (configs/pix2pix_baseline/all.yaml: the same
# folds, so every comparison is fold by fold), trained from the tile store.
#
#   bash scripts/cv_lmc1_steps.sh equivariant          # 1: D4-equivariant pix2pix and U-Net
#   bash scripts/cv_lmc1_steps.sh robust               #    the same with a balanced mix and augmentation
#                                                      #    (all_robust.yaml): compare with equivariant's CV
#   bash scripts/cv_lmc1_steps.sh equivariant-fov      #    step 1 split by field of view (all_fov.yaml)
#   bash scripts/cv_lmc1_steps.sh robust-fov           #    robust split by field of view: compare with
#                                                      #    equivariant-fov's CV
#   bash scripts/cv_lmc1_steps.sh pointwise            # 2: latent refocusing, Lie group (pretrain -> joint)
#   bash scripts/cv_lmc1_steps.sh pointwise-ablation   #    the same, only the bottleneck turning
#   bash scripts/cv_lmc1_steps.sh spectral             # 3: latent refocusing, Fourier operator (pretrain -> joint)
#   bash scripts/cv_lmc1_steps.sh spectral-ablation    #    the same, ω frozen at the physics
#   bash scripts/cv_lmc1_steps.sh ensemble             # each finished CV's 5 fold models as one, on the test set
#   bash scripts/cv_lmc1_steps.sh summary              # every CV's summary, side by side (no GPU)
# The equivariant steps with networks twice as wide (32 fields, 40.8M parameters): scripts/cv_lmc1_eq32.sh
#
# One RCP training job per fold (FOLDS=k: training.cv --run-folds k), all writing into the step's CV folder; the
# equivariant models do ~4x the baseline's work per step, so the folds run side by side, each job training its
# fold's runs two at a time on its GPU. Then, once every fold is done, the ensemble as one more job:
#   for k in 0 1 2 3 4; do
#     bash scripts/dev_pod_rcp.sh train --name eq-f$k --cpu 16 --memory 96G --env FOLDS=$k \
#         -- bash scripts/cv_lmc1_steps.sh equivariant
#   done
#   bash scripts/dev_pod_rcp.sh train --name eq-ens --cpu 16 --memory 96G -- bash scripts/cv_lmc1_steps.sh ensemble
# Without FOLDS one job trains the 5 folds one after the other and makes the ensemble at the end.
# ARCHS=unet: the equivariant steps train the U-Net alone (default: pix2pix and the U-Net); with --jobs 2 the job's
# GPU then trains two folds side by side: one GPU for a whole CV, e.g.
#   bash scripts/dev_pod_rcp.sh train --name robust-unet --cpu 16 --memory 96G --env ARCHS=unet \
#       -- bash scripts/cv_lmc1_steps.sh robust
#
# SMOKE=1: fold 0 only, one epoch of 64 patches, 4 images everywhere, in runs/smoke_<step>: the whole chain
# (pretraining, training, whole-image validation, evaluation) in minutes, before the real run. Do it once
# per step: amp has not been tried with the equivariant networks.
#
# Rerunning a step (or a fold) is safe: training.cv skips what is finished in its --cv-dir and resumes what was
# interrupted. Don't start the same fold twice at once: both would train the same runs.
# Settings live in the experiments' YAML (configs/<experiment>/: schedule, early stopping, whole-image
# validation); only the machine's paths and the parallelism are flags here.

set -uo pipefail
# two runs share the GPU: let PyTorch's cache grow and shrink in place instead of fragmenting
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STEP="${1:-${STEP:-}}"
STORE="${LMC1_STORE:-/scratch/anstojan/ML-Second-Project/data/lmc1.lmdb}"
JOBS=(--jobs 2 --gpus 0 0)                     # two runs side by side on the job's one GPU
BASELINE_STUDY=runs/cv_all_lmc1_study_5fold_lmdb
BASELINE_FOV=runs/cv_all_lmc1_fov_5fold_lmdb

COMMON=(
  --dataset lmc1 --folds 5
  --data-backend lmdb --lmdb-path "$STORE" --lmdb-readahead   # training patches (and slice pairs) from the store
  "${JOBS[@]}"
)
read -r -a ARCHS <<< "${ARCHS:-pix2pix unet}"  # the equivariant steps' architectures (the refocus ones: pix2pix)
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

STEP_DIRS=(runs/cv_eq16_all_lmc1_study_5fold runs/cv_eq16_robust_lmc1_study_5fold
           runs/cv_eq16_all_lmc1_fov_5fold runs/cv_eq16_robust_lmc1_fov_5fold
           runs/cv_refocus_pw_lmc1_study_5fold runs/cv_refocus_pw_no_skip_lmc1_study_5fold
           runs/cv_refocus_sp_lmc1_study_5fold runs/cv_refocus_sp_fixed_lmc1_study_5fold)

case "$STEP" in
  equivariant)
    # eq16: 16 regular fields (model.yaml); runs/cv_eq_all_lmc1_study_5fold was the parameter-matched 37
    cv runs/cv_eq16_all_lmc1_study_5fold --config configs/pix2pix_equivariant/all.yaml --archs "${ARCHS[@]}" ;;
  robust)
    # all.yaml + study / organelle balance + augmentation (all_robust.yaml): fold by fold against equivariant's CV
    cv runs/cv_eq16_robust_lmc1_study_5fold --config configs/pix2pix_equivariant/all_robust.yaml \
       --archs "${ARCHS[@]}" ;;
  equivariant-fov)
    # every study in every set (all_fov.yaml), uniform fields of view as equivariant's CV: robust-fov's reference
    cv runs/cv_eq16_all_lmc1_fov_5fold --config configs/pix2pix_equivariant/all_fov.yaml --archs "${ARCHS[@]}" ;;
  robust-fov)
    # all_fov.yaml + study / organelle balance + augmentation (all_robust_fov.yaml): against equivariant-fov's CV
    cv runs/cv_eq16_robust_lmc1_fov_5fold --config configs/pix2pix_equivariant/all_robust_fov.yaml \
       --archs "${ARCHS[@]}" ;;
  pointwise)
    cv runs/cv_refocus_pw_lmc1_study_5fold --config configs/refocus_pointwise/joint.yaml \
       --pretrain configs/refocus_pointwise/pretrain.yaml --archs pix2pix ;;
  pointwise-ablation)
    cv runs/cv_refocus_pw_no_skip_lmc1_study_5fold --config configs/refocus_pointwise/no_skip_rotation.yaml \
       --pretrain configs/refocus_pointwise/pretrain_no_skip_rotation.yaml --archs pix2pix ;;
  spectral)
    cv runs/cv_refocus_sp_lmc1_study_5fold --config configs/refocus_spectral/joint.yaml \
       --pretrain configs/refocus_spectral/pretrain.yaml --archs pix2pix ;;
  spectral-ablation)
    cv runs/cv_refocus_sp_fixed_lmc1_study_5fold --config configs/refocus_spectral/fixed_physics.yaml \
       --pretrain configs/refocus_spectral/pretrain_fixed_physics.yaml --archs pix2pix ;;
  ensemble)
    # every step's CV whose folds are all finished (training.cv skips an architecture with a fold missing); not the
    # baseline's: its runs evaluate other images (middle slices of 100) than the steps'
    for dir in "${STEP_DIRS[@]}"; do
      [[ -d "$dir" ]] && python3 -m training.cv --ensemble "$dir"
    done
    exit 0 ;;
  summary)
    for dir in "$BASELINE_STUDY" "$BASELINE_FOV" "${STEP_DIRS[@]}"; do
      [[ -d "$dir" ]] && python3 -m training.cv --summarize "$dir"
    done
    exit 0 ;;
  *)
    echo "usage: bash scripts/cv_lmc1_steps.sh equivariant | robust | equivariant-fov |" \
         "robust-fov | pointwise |" \
         "pointwise-ablation | spectral | spectral-ablation | ensemble | summary" \
         "  (SMOKE=1 for a quick check, FOLDS=k for one fold)" >&2
    exit 2 ;;
esac
