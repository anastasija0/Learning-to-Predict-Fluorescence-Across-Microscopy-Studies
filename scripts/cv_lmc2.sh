#!/usr/bin/env bash
# Light My Cells 2, the data the final submission is judged on: the screening round, then the full cross-validations
# of what wins. Every step is a cross-validation by study on LMC2 (configs/lmc2/: 87 studies, the same 11 test studies
# for every step and fold), all four organelles, the U-Net, trained from the LMC2 tile store.
#
#   bash scripts/cv_lmc2.sh ref        # A: the equivariant U-Net, 16 fields, L1 (configs/lmc2/ref.yaml)
#   bash scripts/cv_lmc2.sh loss       # B: + SSIM and PCC terms in the loss
#   bash scripts/cv_lmc2.sh robust     # C: + organelle balance and augmentation for unseen microscopes
#   bash scripts/cv_lmc2.sh modality   # D: + conditioned on the modality (BF / PC / DIC)
#   bash scripts/cv_lmc2.sh eq32       # E: 32 fields (40.8M parameters, ~4x the work of a step)
#   bash scripts/cv_lmc2.sh plain      # F: without the equivariance (the plain U-Net, 54.4M parameters)
#   bash scripts/cv_lmc2.sh boost      # G: a second boosting stage on top of ref's runs (BOOST_ON=<step>: another's)
#   bash scripts/cv_lmc2.sh otf        # H: loss + the transfer-function swap between studies (model/spectral.py)
#   bash scripts/cv_lmc2.sh spectrum   # I: loss + a radial power-spectrum term in the loss (model/spectral.py)
#   ARCHS=pix2pix FOLDS=0 bash scripts/cv_lmc2.sh sharpness loss
#   bash scripts/cv_lmc2.sh background # J: loss + each input divided by its own illumination background (images.py)
#   bash scripts/cv_lmc2.sh loss_eq32  # K: loss with eq32's 32-field networks
#   bash scripts/cv_lmc2.sh flatfield  # L: loss + the input flat-field corrected (builds the store's maps first)
#   bash scripts/cv_lmc2.sh denoise    # M: loss + targets denoised by Noise2Void for training
#   bash scripts/cv_lmc2.sh fourier    # N: loss + Fourier amplitude mixing of the input
#   bash scripts/cv_lmc2.sh variance           # O: loss + the L1 weighted by the targets' local variance
#   bash scripts/cv_lmc2.sh segmentation_mask  # P: loss + the input's foreground mask as a second input channel
#   bash scripts/cv_lmc2.sh lmsf_target        # Q: loss + targets with their local background suppressed (LMSF)
#   bash scripts/cv_lmc2.sh scale      # R: loss + every image resampled to 0.13 µm/px (physical scale)
#   bash scripts/cv_lmc2.sh fgdice     # S: loss + foreground-weighted L1 and a soft Dice shape term
#   bash scripts/cv_lmc2.sh msssim     # T: loss with MS-SSIM in place of SSIM
#   bash scripts/cv_lmc2.sh seghead    # U: loss + a segmentation head (Otsu masks, BCE + Dice)
#   bash scripts/cv_lmc2.sh fourierloss  # V: loss + 0.1 complex Fourier loss (feat/vqgan's)
#   bash scripts/cv_lmc2.sh gauss      # W: loss + targets denoised by a Gaussian (sigma 1 px) for training
#   bash scripts/cv_lmc2.sh vqgan              # X: a VQGAN instead of the U-Net, loss's reconstruction loss +
#                                              #    LPIPS + codebook + adaptive GAN (configs/lmc2/vqgan.yaml)
#   bash scripts/cv_lmc2.sh vqgan_bn03         # Xb: vqgan with BatchNorm and the GAN term x 0.3
#   bash scripts/cv_lmc2.sh vqgan_bn01         # Xc: vqgan with BatchNorm and the GAN term x 0.1
#   bash scripts/cv_lmc2.sh vqgan_eq           # Xd: vqgan_bn03 D4-equivariant (escnn, FSQ, 257 px patches)
#   bash scripts/cv_lmc2.sh vqgan_fsq          # Xe: vqgan_bn03 on FSQ, the plain control of vqgan_eq
#   bash scripts/cv_lmc2.sh vqgan_eq16         # Xf: vqgan_eq with 16 regular fields instead of 8 (twice as wide)
#   (L-W each change one thing against loss, configs/lmc2/<step>.yaml; for pix2pix: ARCHS=pix2pix, with its
#    reference ARCHS=pix2pix bash scripts/cv_lmc2.sh loss;
#    R to W on three GPUs at once: scripts/queue_lmc2.sh; the X steps train the VQGAN whatever ARCHS says)
#   bash scripts/cv_lmc2.sh board      # the steps ranked as the leaderboard ranks teams (no GPU)
#   bash scripts/cv_lmc2.sh summary    # each CV's summary (no GPU)
#   bash scripts/cv_lmc2.sh ensemble   # each finished CV's fold models as one, on the test set (MODE=screen: its
#                                      #   3 folds, training.cv --partial, once none is still training)
#   bash scripts/cv_lmc2.sh loss robust plain   # several steps: one after another
#
# MODE=screen (default): folds 0, 1, 2 of the 5 and a shorter schedule (25 + 25 epochs), into runs/lmc2_screen_<step>;
#   the board pools the raw out-of-fold validation scores for each step. The fold-by-fold spread on LMC1 was
#   ~0.01 SSIM, so 3 folds show differences of ~0.02-0.03.
# MODE=full: the 5 folds and the YAML's schedule (50 + 50), into runs/lmc2_<step>, then the ensemble of the 5.
#
# Several steps in one call run one after another (a queue; names are checked first, a failed step doesn't stop
# the rest). Without FOLDS a step trains its folds two at a time on the job's GPU. Two GPUs, one job each, the
# boosting chain on the faster one:
#   bash scripts/dev_pod_rcp.sh train --name l2-boost --pool h100,default --cpu 16 --memory 96G \
#       -- bash scripts/cv_lmc2.sh boost
#   bash scripts/dev_pod_rcp.sh train --name l2-steps --cpu 16 --memory 96G \
#       -- bash scripts/cv_lmc2.sh loss robust modality plain eq32
# With more GPUs, one job per fold (all writing into the step's CV folder), e.g. the whole round at once:
#   for s in boost loss robust modality eq32 plain; do      # boost: ref's fold, then its second stage
#     for k in 0 1 2; do
#       bash scripts/dev_pod_rcp.sh train --name l2-$s-f$k --cpu 16 --memory 96G --env FOLDS=$k \
#           -- bash scripts/cv_lmc2.sh $s
#     done
#   done
# then (no GPU, any time: unfinished folds are left out of a step's mean): bash scripts/cv_lmc2.sh board
# and `bash scripts/cv_lmc2.sh report`: a PDF report (src/reporting) of every step's CV folder in <folder>/report/,
#   and the steps compared in runs/reports/lmc2_screen/ (MODE=full: runs/reports/lmc2/). No GPU; any time.
#
# boost: boosting (model/boost.py) on top of a step's CV, in its folder. That step's runs are stage 1 (trained
#   first where they aren't yet, so `boost` jobs can replace that step's jobs); stage 2 is a new generator
#   trained on what the frozen stage 1 still gets wrong. The board shows both, on the same folds
#   (lmc2_screen_ref/unet and lmc2_screen_ref/unet_boost2). Stage 2 takes longer than stage 1 (~4-5 h a fold in
#   screening: stage 1 runs inside every step). BOOST_ON=robust: on top of another step (or a new config of
#   configs/lmc2/); BOOST_STAGES=3: one stage more. Don't start it while that step's own jobs train the same folds.
#
# SMOKE=1: fold 0 only, one epoch of 64 patches, 4 images everywhere, in runs/smoke_lmc2_<step>: the whole chain in
#   minutes (training, whole-image validation, tuning, evaluation). Do it once per step before the real run.
# ARCHS="unet pix2pix": also pix2pix (default: the U-Net alone). PER_GPU=1: one run at a time on the job's GPU.
# GPU=g: the runs on GPU g of the machine (default 0; training.cv sets each run's CUDA_VISIBLE_DEVICES to it).
#
# Rerunning a step (or a fold) is safe: training.cv skips what is finished in its --cv-dir and resumes what was
# interrupted. Don't start the same fold twice at once. Settings live in configs/lmc2/; only the machine's paths,
# the parallelism and the screening schedule are flags here.

set -uo pipefail
# two runs share the GPU: let PyTorch's cache grow and shrink in place instead of fragmenting
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODE="${MODE:-screen}"
STORE="${LMC2_STORE:-${LMC_LMDB_PATH:-/scratch/anstojan/ML-Second-Project/data/lmc2.lmdb}}"
STEPS=(ref loss sharpness robust modality eq32 plain otf spectrum background loss_eq32 flatfield denoise fourier variance
       segmentation_mask unet_mask lmsf_target scale fgdice msssim seghead fourierloss gauss
       wavelet_n1 wavelet_n2 wavelet_n3 wavelet_n4 wavelet_n4_unet wavelet_n4_unet_scale wavelet_n4_scale
       vqgan vqgan_bn03 vqgan_bn01 vqgan_eq vqgan_fsq vqgan_eq16 vqgan_eq_fourier50)
BOOST_ON="${BOOST_ON:-ref}"                    # boost: the step whose runs are stage 1
BOOST_STAGES="${BOOST_STAGES:-2}"
read -r -a ARCHS <<< "${ARCHS:-unet}"
GPU="${GPU:-0}"
if [[ "${PER_GPU:-2}" == "1" ]]; then
  JOBS=(--jobs 1 --gpus "$GPU")                # one run at a time on the job's GPU
else
  JOBS=(--jobs 2 --gpus "$GPU" "$GPU")         # two runs side by side on the job's one GPU
fi

case "$MODE" in
  screen) PREFIX=runs/lmc2_screen_; SCHEDULE=(--epochs 25 --epochs-decay 25 --validation-only); DEFAULT_FOLDS="0 1 2" ;;
  full)   PREFIX=runs/lmc2_;        SCHEDULE=();                              DEFAULT_FOLDS="" ;;
  *) echo "MODE must be screen or full, not '$MODE'" >&2; exit 2 ;;
esac

COMMON=(
  --dataset lmc2 --folds 5
  --data-backend lmdb --lmdb-path "$STORE" --lmdb-readahead   # training patches from the store
  "${SCHEDULE[@]}" "${JOBS[@]}"
)
# Screening (--validation-only) scores the validation folds; only full runs also score the held-out test set.
FOLDS="${FOLDS:-$DEFAULT_FOLDS}"
if [[ -n "$FOLDS" ]]; then
  read -r -a fold_list <<< "$FOLDS"            # FOLDS="0" or FOLDS="0 1"
  COMMON+=(--run-folds "${fold_list[@]}")
fi
SUFFIX=""
if [[ "${SMOKE:-0}" == "1" ]]; then
  COMMON+=(--run-folds 0 --epochs 1 --epochs-decay 1 --samples-per-epoch 64 --val-pairs 4 --val-whole 4
           --eval-pairs 4 --save-predictions 1 --n2v-steps 20)
  SUFFIX="_smoke"
fi

dir_of() {                                     # dir_of <step>: the step's CV folder
  if [[ -n "$SUFFIX" ]]; then echo "runs/smoke_lmc2_$1"; else echo "${PREFIX}$1"; fi
}

train_cv() {                                   # train_cv <step> [flags]: the step's CV (training, then tuning)
  local step="$1" dir
  dir="$(dir_of "$1")"
  shift
  echo "== $(date '+%F %T') $step ($MODE${*:+, $*}) -> $dir"
  python3 -m training.cv --config "configs/lmc2/$step.yaml" --archs "${ARCHS[@]}" "${COMMON[@]}" "$@" --cv-dir "$dir"
}

ensemble_if_full() {                           # all 5 folds trained here (MODE=full, no FOLDS): the fold models as
  if [[ -z "$SUFFIX" && "$MODE" == "full" && -z "${FOLDS:-}" ]]; then   # one, on the test set (each boosting
    python3 -m training.cv --ensemble "$(dir_of "$1")"                    # stage on its own)
  fi
}

existing() {                                   # the steps' CV folders of this MODE that exist
  local s
  for s in "${STEPS[@]}"; do [[ -d "${PREFIX}$s" ]] && echo "${PREFIX}$s"; done
  if [[ " ${STEPS[*]} " != *" $BOOST_ON "* && -d "${PREFIX}$BOOST_ON" ]]; then echo "${PREFIX}$BOOST_ON"; fi
}

usage() {
  echo "usage: bash scripts/cv_lmc2.sh STEP [STEP ...], run one after another: ref | loss | sharpness | robust | modality |" \
       "eq32 | plain | otf | spectrum | background | loss_eq32 | flatfield | denoise | fourier | variance |" \
       "segmentation_mask | unet_mask | lmsf_target | scale | fgdice | msssim | seghead | fourierloss | gauss |" \
       "wavelet_n1 | wavelet_n2 | wavelet_n3 | wavelet_n4 | wavelet_n4_unet | wavelet_n4_unet_scale | wavelet_n4_scale |" \
       "vqgan | vqgan_bn03 | vqgan_bn01 | vqgan_eq | vqgan_fsq | vqgan_eq16 | vqgan_eq_fourier50 |" \
       "boost | board | report | summary | ensemble (MODE=screen|full, SMOKE=1, FOLDS=k, ARCHS=...," \
       "PER_GPU=1, GPU=g, BOOST_ON=<step>, BOOST_STAGES=n)" >&2
}

run_step() {                                   # run_step <step>: status 0 when it went through
  local dir dirs arch run g done_all rc=0
  case "$1" in
    ref|loss|sharpness|robust|modality|eq32|plain|otf|spectrum|background|loss_eq32|denoise|fourier|variance|\
unet_mask|segmentation_mask|lmsf_target|scale|fgdice|msssim|seghead|fourierloss|gauss|\
wavelet_n1|wavelet_n2|wavelet_n3|wavelet_n4|wavelet_n4_unet|wavelet_n4_unet_scale|wavelet_n4_scale)
      train_cv "$1" || return 1
      ensemble_if_full "$1" ;;
    vqgan|vqgan_bn03|vqgan_bn01|vqgan_eq|vqgan_fsq|vqgan_eq16|vqgan_eq_fourier50)
      train_cv "$1" --archs vqgan || return 1     # its own architecture, whatever ARCHS says (the last --archs wins)
      ensemble_if_full "$1" ;;
    flatfield)
      # the background maps of the store's input planes, once (skipped when the file exists)
      python3 -m preprocessing.flatfield --config configs/lmc2/flatfield.yaml --dataset lmc2 \
          --lmdb-path "$STORE" --lmdb-readahead || return 1
      train_cv "$1" || return 1
      ensemble_if_full "$1" ;;
    boost)
      train_cv "$BOOST_ON" || return 1                                  # stage 1: skipped where done
      train_cv "$BOOST_ON" --boost-stages "$BOOST_STAGES" || return 1   # stages 2.. on top
      ensemble_if_full "$BOOST_ON" ;;
    board)
      # Screen on pooled validation predictions. Full mode reports the final test evaluations.
      mapfile -t dirs < <(existing)
      [[ ${#dirs[@]} -gt 0 ]] || { echo "no ${PREFIX}* folder yet" >&2; return 1; }
      local board_args=()
      if [[ "$MODE" == screen ]]; then board_args+=(--validation); fi
      python3 -m validation.leaderboard "${board_args[@]}" "${dirs[@]}" ;;
    report)
      # a lab report (LaTeX and its PDF) of each step's CV folder, in <folder>/report/, then the steps compared
      mapfile -t dirs < <(existing)
      [[ ${#dirs[@]} -gt 0 ]] || { echo "no ${PREFIX}* folder yet" >&2; return 1; }
      for dir in "${dirs[@]}"; do python3 -m reporting.report "$dir" || rc=1; done
      if [[ ${#dirs[@]} -gt 1 ]]; then
        g="${PREFIX##*/}"
        python3 -m reporting.report "${dirs[@]}" --name "${g%_}" || rc=1     # runs/reports/lmc2_screen (or lmc2)
      fi
      return $rc ;;
    summary)
      for dir in $(existing); do python3 -m training.cv --summarize "$dir" || rc=1; done
      return $rc ;;
    ensemble)
      partial=""                               # screening trains 3 of the 5 folds: the ensemble of those
      [[ "$MODE" == "full" ]] || partial="--partial"
      for dir in $(existing); do
        python3 -m training.cv --ensemble "$dir" $partial || rc=1
      done
      return $rc ;;
  esac
}

QUEUE=("$@")                                   # the steps, in order (or STEP="ref loss" in the environment)
[[ ${#QUEUE[@]} -gt 0 ]] || read -r -a QUEUE <<< "${STEP:-}"
[[ ${#QUEUE[@]} -gt 0 ]] || { usage; exit 2; }
for s in "${QUEUE[@]}"; do                     # every name checked before anything runs: a typo in a queue would
  case "$s" in                                 # otherwise surface days later
    ref|loss|sharpness|robust|modality|eq32|plain|otf|spectrum|background|loss_eq32|flatfield|denoise|fourier|variance|\
unet_mask|segmentation_mask|lmsf_target|scale|fgdice|msssim|seghead|fourierloss|gauss|\
wavelet_n1|wavelet_n2|wavelet_n3|wavelet_n4|wavelet_n4_unet|wavelet_n4_unet_scale|wavelet_n4_scale|\
vqgan|vqgan_bn03|vqgan_bn01|vqgan_eq|vqgan_fsq|vqgan_eq16|vqgan_eq_fourier50|\
boost|board|report|summary|ensemble) ;;
    *) echo "unknown step '$s'" >&2; usage; exit 2 ;;
  esac
done
if [[ " ${QUEUE[*]} " == *" boost "* && ! -f "configs/lmc2/$BOOST_ON.yaml" ]]; then
  echo "BOOST_ON=$BOOST_ON: no configs/lmc2/$BOOST_ON.yaml" >&2
  exit 2
fi

# The tile store's Python packages (docker/requirements.txt): installed for the user (~/.local) where the job's
# image lacks them, once (the lanes of scripts/queue_lmc2.sh start together: hence the lock).
store_packages() {
  local missing
  missing="$(python3 -c 'import importlib.util as u
print(" ".join(p for m, p in (("lmdb", "lmdb>=1.4"), ("zstandard", "zstandard>=0.22")) if u.find_spec(m) is None))')" \
    || return 1
  [[ -z "$missing" ]] && return 0
  mkdir -p runs
  (
    command -v flock > /dev/null && flock 9
    if ! python3 -c "import lmdb, zstandard" 2> /dev/null; then
      echo "== $(date '+%F %T') the store's packages are missing here: python3 -m pip install --user $missing"
      # shellcheck disable=SC2086
      python3 -m pip install --user --quiet $missing
    fi
  ) 9> runs/.store_packages.lock
  python3 -c "import lmdb, zstandard" || {
    echo "lmdb / zstandard missing and not installable here: install them into the job's environment" >&2
    return 1
  }
}
for s in "${QUEUE[@]}"; do                     # training reads the store: its packages first, not 2 minutes in
  case "$s" in board|report|summary) ;; *) store_packages || exit 1; break ;; esac
done

failed=()
for s in "${QUEUE[@]}"; do
  run_step "$s" || failed+=("$s")             # a failed step doesn't stop the queue (rerun the job to retry it:
done                                           # what finished is skipped)
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "== $(date '+%F %T') failed: ${failed[*]} (see each CV folder's logs/)" >&2
  exit 1
fi
