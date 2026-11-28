#!/bin/bash
# MoGe-2 vs Depth Pro 2 as calibration backends for one static background: tools/compare_depth_backends.py ->
# $OUT/report.json, summary.md and median-frame previews. From the repo root on the head node (submit.py sets --time /
# --mem and passes the env below):
#     python3 tools/slurm/submit.py depth                          # every background in clips.py BACKGROUNDS
#     python3 tools/slurm/submit.py depth --bg autumn-park         # one of them
#     python3 tools/slurm/submit.py depth --background scenes/inputs/my.mp4 [--homography H.txt]
#     cat grounded-depth-JOB_ID.out
# Background videos are not in git: rsync them into scenes/inputs/ first (docs/CLUSTER.md, step 1).
# Env: BACKGROUND (video, required) NAME (output folder name) OUT (artifacts/cluster/depth/$NAME) HOMOGRAPHY (VIRAT
#      img2world .txt, optional) BACKENDS ("moge depthpro2") DEPTHPRO2_SIZE (l) FRAMES (10) VIDEO_FRAMES (32)
#      VIDEO_WINDOW (16) DEVICE (cuda)
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=grounded-depth-%j.out
#SBATCH --partition=ICF-Research

set -euo pipefail
DEVICE="${DEVICE:-cuda}"
NEED_CUDA=$([[ "$DEVICE" == cuda ]] && echo 1 || echo 0)
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/tools/slurm/common.sh"

[[ -n "${BACKGROUND:-}" && -f "$BACKGROUND" ]] || die "BACKGROUND=${BACKGROUND:-<unset>} is not a file (backgrounds are not in git; see docs/CLUSTER.md, step 1)"
NAME="${NAME:-$(basename "${BACKGROUND%.*}")}"
OUT="${OUT:-artifacts/cluster/depth/$NAME}"
read -r -a BACKS <<< "${BACKENDS:-moge depthpro2}"
EXTRA=()
if [[ -n "${HOMOGRAPHY:-}" ]]; then
    [[ -f "$HOMOGRAPHY" ]] || die "HOMOGRAPHY=$HOMOGRAPHY is not a file"
    EXTRA=(--homography "$HOMOGRAPHY")
fi
mkdir -p "$OUT"
echo "background $BACKGROUND -> $OUT | backends ${BACKS[*]} (Depth Pro 2 ${DEPTHPRO2_SIZE:-l}) on $DEVICE"

run python tools/compare_depth_backends.py "$BACKGROUND" --id "$NAME" --out "$OUT" --backends "${BACKS[@]}" \
    --depthpro2-size "${DEPTHPRO2_SIZE:-l}" --frames "${FRAMES:-10}" --video-frames "${VIDEO_FRAMES:-32}" \
    --video-window "${VIDEO_WINDOW:-16}" --device "$DEVICE" "${EXTRA[@]}"
ls -la "$OUT"
