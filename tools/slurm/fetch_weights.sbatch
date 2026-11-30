#!/bin/bash
# Download the model weights (SAM 2.1 large + small, MoGe-2, Depth Pro 2 L + its FOV estimator) into $ASSETS/hf. The other jobs read this directory
# offline. From the repo root on the head node, once (after build_image.sbatch):
#     sbatch tools/slurm/fetch_weights.sbatch
#     cat grounded-weights-JOB_ID.out          # ends with "all weights cached in ..."
# Rerunning it fetches only what is missing. This is the only job that goes online.
# Env: ASSETS (~/grounded_assets) SIF SAM2_SIZES ("large small"; any of tiny small base-plus large) MOGE (1)
#      DEPTHPRO2_SIZES ("l"; any of s b l h, e.g. "l h" for H+ too, 3.5 GB; "" skips). Depth Pro 2 weights are
#      research-only (Apple Machine Learning Research Model License, THIRD_PARTY.md); they go to $ASSETS/hf/depthpro2.
#      DIFFUSIONLIGHT (1: SDXL, ControlNet depth, VAE, DPT for light.sbatch) LIGHT (1: Intrinsic + CLIP; Intrinsic's
#      weights go to $ASSETS/torch and are academic use only).
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=grounded-weights-%j.out
#SBATCH --partition=ICF-Research

set -euo pipefail
ONLINE=1 NEED_WEIGHTS=0
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/tools/slurm/common.sh"

read -r -a SIZES <<< "${SAM2_SIZES:-large small}"
EXTRA=(); [[ "${MOGE:-1}" == 1 ]] && EXTRA=(--moge)
read -r -a DP2 <<< "${DEPTHPRO2_SIZES-l}"
(( ${#DP2[@]} )) && EXTRA+=(--depthpro2 "${DP2[@]}")
[[ "${DIFFUSIONLIGHT:-1}" == 1 ]] && EXTRA+=(--diffusionlight)     # ~20 GB: SDXL base + ControlNet depth + VAE + DPT
[[ "${LIGHT:-1}" == 1 ]] && EXTRA+=(--light)                       # Intrinsic (academic use only) + CLIP
run python tools/slurm/precache_weights.py --sam2 "${SIZES[@]}" "${EXTRA[@]}"
du -sh "$HF_HOME"
