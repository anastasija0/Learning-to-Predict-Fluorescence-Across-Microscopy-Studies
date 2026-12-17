#!/usr/bin/env bash
# The screening of steps R to W of scripts/cv_lmc2.sh (scale, fgdice, msssim, seghead, fourierloss, gauss) on three
# GPUs, as three lanes: lane k trains fold k of every step, two steps side by side on its GPU (as cv_lmc2.sh puts two
# runs on a GPU), so a step's three folds train at the same time and the steps finish two by two, most useful first:
#   lane A: loss (their reference: skipped where it is done), fgdice, seghead, fourierloss
#   lane B: scale, msssim, gauss
#
#   bash scripts/queue_lmc2.sh smoke          # first: each step's whole chain in minutes (SMOKE=1: fold 0, 1 epoch)
#   FOLD=k bash scripts/queue_lmc2.sh lane    # one lane: fold k (0, 1 or 2) on the job's GPU (GPU=g: GPU g)
#   bash scripts/queue_lmc2.sh all            # the three lanes in one job or machine with 3 GPUs: lane k on GPU k
#   bash scripts/queue_lmc2.sh board          # the steps ranked as the leaderboard ranks teams (no GPU, any time)
#
# On RCP, one training job per GPU (from the jumphost, in the repository; each job 2 runs, as cv_lmc2.sh's):
#   bash scripts/dev_pod_rcp.sh train --name l2-smoke --cpu 16 --memory 96G -- bash scripts/queue_lmc2.sh smoke
#   for k in 0 1 2; do
#     bash scripts/dev_pod_rcp.sh train --name l2-lane$k --cpu 16 --memory 96G --env FOLD=$k \
#         -- bash scripts/queue_lmc2.sh lane
#   done
#
# ARCHS: pix2pix by default, as the screen's loss, flatfield, denoise and fourier runs, so that the board compares
# like with like (ARCHS=unet: the U-Net; "unet pix2pix": both, one after the other in a lane). LANE_A / LANE_B: other
# steps. MODE=screen (cv_lmc2.sh's default): 25 + 25 epochs into runs/lmc2_screen_<step>. Each lane's two queues log
# to runs/jobs/queue_lmc2_f<k>{A,B}.log and, prefixed, to the job's output. Rerunning is safe: training.cv skips
# what is finished and resumes what was interrupted (a job the cluster restarts just runs again).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export ARCHS="${ARCHS:-pix2pix}"
read -r -a LANE_A <<< "${LANE_A:-loss fgdice seghead fourierloss}"
read -r -a LANE_B <<< "${LANE_B:-scale msssim gauss}"
mkdir -p runs/jobs

queue() {                                      # queue <fold> <gpu> <tag> <steps...>: cv_lmc2.sh on one fold
  local k="$1" g="$2" tag="$3"
  shift 3
  FOLDS="$k" GPU="$g" PER_GPU=1 bash scripts/cv_lmc2.sh "$@" 2>&1 \
    | tee -a "runs/jobs/queue_lmc2_f$k$tag.log" | sed -u "s/^/[fold $k $tag] /"
}

lane() {                                       # lane <fold> <gpu>: fold k of every step, two steps at a time
  local k="$1" g="$2" rc=0
  case "$k" in 0|1|2) ;; *) echo "FOLD must be 0, 1 or 2 (the screen's folds), not '$k'" >&2; return 2 ;; esac
  echo "== $(date '+%F %T') fold $k on GPU $g, ARCHS=$ARCHS: A: ${LANE_A[*]} | B: ${LANE_B[*]}"
  queue "$k" "$g" A "${LANE_A[@]}" &
  local a=$!
  queue "$k" "$g" B "${LANE_B[@]}" &
  local b=$!
  wait "$a" || rc=1
  wait "$b" || rc=1
  echo "== $(date '+%F %T') fold $k done$([[ $rc == 0 ]] || echo ', with failures: see the logs above')"
  return $rc
}

case "${1:-}" in
  smoke)
    SMOKE=1 bash scripts/cv_lmc2.sh "${LANE_A[@]}" "${LANE_B[@]}" ;;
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
  board)
    bash scripts/cv_lmc2.sh board ;;
  *)
    sed -n '2,27p' "$0" >&2
    exit 2 ;;
esac
