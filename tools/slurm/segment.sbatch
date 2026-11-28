#!/bin/bash
# SAM 2 foreground mask for one clip: tools/segment_sam2.py -> $OUT/mask.webm + mask.json. From the repo root on the
# head node (submit.py sets --time / --mem from the clip and passes the env below):
#     python3 tools/slurm/submit.py segment --clip dog                       # a bundled validation clip
#     python3 tools/slurm/submit.py segment --object my.webm --box X Y W H   # your own clip
#     cat grounded-segment-JOB_ID.out
# submit.py adds --gres=gpu:1 unless --device cpu; by hand: sbatch --gres=gpu:1 tools/slurm/segment.sbatch.
# Runs with --resume: a clip whose mask already matches its inputs and settings is skipped, so a resubmit is cheap.
# Env: OBJECT (video, required) NAME (output folder name) OUT (artifacts/cluster/segment/$NAME)
#      PROMPT_ARGS (e.g. "--box 66 234 539 440 --point 300 400") BOX_FROM_MASK (reference mask: prompt with its
#      frame-PROMPT_FRAME bounds; validation only) PROMPT_FRAME (0) CHECKPOINT (facebook/sam2.1-hiera-large)
#      DEVICE (cuda) OFFLOAD (0; 1 keeps frames and state in host RAM) FEATHER (1.0)
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=grounded-segment-%j.out
#SBATCH --partition=ICF-Research

set -euo pipefail
DEVICE="${DEVICE:-cuda}"
NEED_CUDA=$([[ "$DEVICE" == cuda ]] && echo 1 || echo 0)
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/tools/slurm/common.sh"

[[ -n "${OBJECT:-}" && -f "$OBJECT" ]] || die "OBJECT=${OBJECT:-<unset>} is not a file (inputs are not all in git; see docs/CLUSTER.md, step 1)"
NAME="${NAME:-$(basename "${OBJECT%.*}")}"
OUT="${OUT:-artifacts/cluster/segment/$NAME}"
PROMPT_FRAME="${PROMPT_FRAME:-0}"
read -r -a PROMPT <<< "${PROMPT_ARGS:-}"
if [[ -n "${BOX_FROM_MASK:-}" ]]; then
    read -r -a BOX <<< "$(run python tools/compare_masks.py box --reference "$BOX_FROM_MASK" --frame "$PROMPT_FRAME")"
    PROMPT+=("${BOX[@]}")
fi
(( ${#PROMPT[@]} )) || die "no prompt: set PROMPT_ARGS (--box / --point) or BOX_FROM_MASK"
EXTRA=(); [[ "${OFFLOAD:-0}" == 1 ]] && EXTRA=(--offload)
mkdir -p "$OUT"
echo "clip $OBJECT -> $OUT | prompt frame $PROMPT_FRAME: ${PROMPT[*]} | ${CHECKPOINT:-facebook/sam2.1-hiera-large} on $DEVICE"

run python tools/segment_sam2.py --object "$OBJECT" --output "$OUT/mask.webm" "${PROMPT[@]}" \
    --prompt-frame "$PROMPT_FRAME" --checkpoint "${CHECKPOINT:-facebook/sam2.1-hiera-large}" --device "$DEVICE" \
    --feather "${FEATHER:-1.0}" --work-dir "$JOB_SCRATCH/tmp" --resume "${EXTRA[@]}"
ls -la "$OUT"
