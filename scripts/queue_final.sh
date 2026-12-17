#!/usr/bin/env bash
# The two LMC2 runs the report still needs, on three GPUs: lane k trains fold k of both, side by side on its GPU (as
# scripts/queue_lmc2.sh), so the three folds train at the same time.
#   A: scale, U-Net, the screen (MODE=screen: 25 + 25 epochs, runs/lmc2_screen_scale/unet_fold<k>): the physical scale
#      without the wavelet features. With wavelet_n4_unet_scale's screen (validation 0.648, test 0.665) it tells what
#      the wavelets add on top of the scale, and with the U-Net's loss (validation 0.631, test 0.654) what the scale
#      adds to the U-Net.
#   B: wavelet_n4_unet_scale, U-Net, retrained with the full schedule (MODE=full: 50 + 50 epochs,
#      runs/lmc2_wavelet_n4_unet_scale/unet_fold<k>), on folds 0-2 instead of all 5 (time), then the ensemble of the 3.
#
#   bash scripts/queue_final.sh smoke          # first: both chains in minutes (SMOKE=1: fold 0, one epoch)
#   FOLD=k bash scripts/queue_final.sh lane    # one lane: fold k (0, 1 or 2) of A and B on the job's GPU (GPU=g)
#   bash scripts/queue_final.sh all            # the three lanes in one job or machine with 3 GPUs: lane k on GPU k
#   bash scripts/queue_final.sh finish         # after the lanes: the ensembles of the 3 folds of A and B, the boards
#
# On RCP, from the jumphost, in the repository on this branch (one 1-GPU job per lane, as cv_lmc2.sh's jobs):
#   bash scripts/dev_pod_rcp.sh train --name l2-final-smoke --cpu 16 --memory 96G -- bash scripts/queue_final.sh smoke
#   for k in 0 1 2; do
#     bash scripts/dev_pod_rcp.sh train --name l2-final-f$k --cpu 16 --memory 96G --env FOLD=$k \
#         -- bash scripts/queue_final.sh lane
#   done
#   bash scripts/dev_pod_rcp.sh train --name l2-final-ens --cpu 16 --memory 96G -- bash scripts/queue_final.sh finish
#
# Rerunning is safe: training.cv skips what is finished and resumes what was interrupted, and an ensemble waits until
# none of its folder's folds is still training (finish says so and can simply be run again). Each lane logs to
# runs/jobs/queue_final_f<k>{A,B}.log and, prefixed, to the job's output.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export ARCHS=unet                              # both runs: the U-Net (cv_lmc2.sh's --archs)
SCREEN_DIR=runs/lmc2_screen_scale              # A's CV folder (MODE=screen), as cv_lmc2.sh names it
FULL_DIR=runs/lmc2_wavelet_n4_unet_scale       # B's (MODE=full)
mkdir -p runs/jobs

queue() {                                      # queue <fold> <gpu> <tag> <mode> <step>: cv_lmc2.sh on one fold
  local k="$1" g="$2" tag="$3" mode="$4" step="$5"
  MODE="$mode" FOLDS="$k" GPU="$g" PER_GPU=1 bash scripts/cv_lmc2.sh "$step" 2>&1 \
    | tee -a "runs/jobs/queue_final_f$k$tag.log" | sed -u "s/^/[fold $k $tag] /"
}

lane() {                                       # lane <fold> <gpu>: fold k of A and B at the same time
  local k="$1" g="$2" rc=0 a b
  case "$k" in 0|1|2) ;; *) echo "FOLD must be 0, 1 or 2 (the screen's folds), not '$k'" >&2; return 2 ;; esac
  echo "== $(date '+%F %T') fold $k on GPU $g: A scale (screen) | B wavelet_n4_unet_scale (full schedule)"
  queue "$k" "$g" A screen scale &
  a=$!
  queue "$k" "$g" B full wavelet_n4_unet_scale &
  b=$!
  wait "$a" || rc=1
  wait "$b" || rc=1
  echo "== $(date '+%F %T') fold $k done$([[ $rc == 0 ]] || echo ', with failures: see the logs above')"
  return $rc
}

finish() {                                     # the 3-fold ensembles (--partial: 3 of the split's 5), then the boards
  local rc=0
  python3 -m training.cv --ensemble "$SCREEN_DIR" --archs unet --partial || rc=1
  python3 -m training.cv --ensemble "$FULL_DIR" --archs unet --partial || rc=1
  bash scripts/cv_lmc2.sh board || rc=1                  # the screen steps, A among them
  MODE=full bash scripts/cv_lmc2.sh board || rc=1        # the full-schedule CVs, B among them
  return $rc
}

case "${1:-}" in
  smoke)
    SMOKE=1 bash scripts/cv_lmc2.sh scale wavelet_n4_unet_scale ;;
  lane)
    [[ -n "${FOLD:-}" ]] || { echo "lane: FOLD=0, 1 or 2" >&2; exit 2; }
    lane "$FOLD" "${GPU:-0}" ;;
  all)
    rc=0
    lane 0 0 & p0=$!
    lane 1 1 & p1=$!
    lane 2 2 & p2=$!
    for p in $p0 $p1 $p2; do wait "$p" || rc=1; done
    exit $rc ;;
  finish)
    finish ;;
  *)
    sed -n '2,26p' "$0" >&2
    exit 2 ;;
esac
