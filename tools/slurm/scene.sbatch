#!/bin/bash
# One stage of an own-footage scene build: tools/build_scene.py STAGE @ARGS. submit.py scene submits three of these
# and one light.sbatch (DiffusionLight, its own image):
#     segment (normalise the object video + SAM 2) || calibrate (Depth Pro 2 geometry, Intrinsic shading, CLIP)
#       -> light -> assemble (prepare.py, relight preprocessing, scene bundle), with --dependency=afterok
#     python3 tools/slurm/submit.py scene --object scenes/inputs/fg.mp4 --background scenes/inputs/bg.mp4 \
#         --box X Y W H --height 0.6 --name my-dog
#     cat grounded-scene-JOB_ID.out
# Env: STAGE (segment | calibrate | assemble, required) ARGS (build_scene.py argument file, one argument per line,
#      written by submit.py; required) DEVICE (cuda)
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=grounded-scene-%j.out
#SBATCH --partition=ICF-Research

set -euo pipefail
DEVICE="${DEVICE:-cuda}"
NEED_CUDA=$([[ "$DEVICE" == cuda ]] && echo 1 || echo 0)
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/tools/slurm/common.sh"

case "${STAGE:-}" in segment|calibrate|assemble) ;; *) die "STAGE=${STAGE:-<unset>}: expected segment, calibrate or assemble" ;; esac
[[ -n "${ARGS:-}" && -f "$ARGS" ]] || die "ARGS=${ARGS:-<unset>} is not a file (submit.py scene writes it)"
EXTRA=(--device "$DEVICE")
[[ "$STAGE" == segment ]] && EXTRA+=(--sam2-work-dir "$JOB_SCRATCH/tmp")
echo "scene stage $STAGE | args $ARGS | $DEVICE"
cat "$ARGS"

run python tools/build_scene.py "$STAGE" "@$ARGS" "${EXTRA[@]}"
