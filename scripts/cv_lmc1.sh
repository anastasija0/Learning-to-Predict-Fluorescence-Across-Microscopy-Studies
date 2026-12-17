#!/usr/bin/env bash
# 5-fold cross-validation of pix2pix vs the U-Net on LMC1, all four organelles, once with the study split
# (all.yaml: scores on unseen studies) and once with the field-of-view split (all_fov.yaml: unseen fields of view
# of known studies). Both models get the same data, schedule and optimiser: they differ only in the GAN term.
#
# Run it from the repository, as an RCP training job (no 12 h limit):
#   bash scripts/dev_pod_rcp.sh train --name cv1 --cpu 16 --memory 96G --script scripts/cv_lmc1.sh
# or in a pod: bash scripts/cv_lmc1.sh
#
# Rerunning it is safe: training.cv skips finished runs in its --cv-dir and resumes interrupted ones.
# When both are done:
#   python3 -m training.cv --summarize runs/cv_all_lmc1_study_5fold_lmdb   # mean ± std, paired pix2pix - unet
#   python3 -m training.cv --ensemble  runs/cv_all_lmc1_study_5fold_lmdb   # the 5 fold models as one, on test

STORE="${LMC1_STORE:-/scratch/anstojan/ML-Second-Project/data/lmc1.lmdb}"

COMMON=(
  --dataset lmc1 --folds 5 --archs pix2pix unet
  --jobs 2 --gpus 0 0                          # both models side by side on the one GPU of the job
  # training patches from the tiled store: shared page cache, ~3x faster reads on scratch
  --data-backend lmdb --lmdb-path "$STORE" --lmdb-readahead
  --patches-per-image 1 --batch-images 16      # 16 patches per batch, each from another image
  --samples-per-epoch 8000                     # keeps 8000 patches per epoch (default: 2000 images x 4 patches)
  --num-workers 4 --amp                        # amp: mixed precision; drop it if the losses turn NaN
  # schedule: 50 epochs constant lr, then 50 decaying; early stopping counts from epoch 50 on a smoothed metric
  --epochs 50 --epochs-decay 50
  --early-stop-patience 7 --early-stop-smooth 0.6
  --save-predictions 5                         # whole-image predictions saved per run (disk)
)

failed=0                                       # both CVs run either way; the exit code says if one failed

echo "== $(date '+%F %T') CV by study"
python3 -m training.cv --config configs/pix2pix_baseline/all.yaml "${COMMON[@]}" \
    --cv-dir runs/cv_all_lmc1_study_5fold_lmdb || failed=1

echo "== $(date '+%F %T') CV by field of view"
python3 -m training.cv --config configs/pix2pix_baseline/all_fov.yaml "${COMMON[@]}" \
    --cv-dir runs/cv_all_lmc1_fov_5fold_lmdb || failed=1

echo "== $(date '+%F %T') done$([[ $failed -eq 0 ]] || echo ', with errors (see above)')"
exit $failed
