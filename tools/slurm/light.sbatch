#!/bin/bash
# DiffusionLight light probe for one scene's background (tools/diffusionlight_probe.py), in the DiffusionLight image.
# submit.py scene runs it between calibrate (which writes the median frame) and assemble:
#     calibrate -> light -> assemble        (segment runs alongside)
# Env: SCENE (scene id; reads and writes scenes/calibration/$SCENE/) DEVICE (cuda) ALGORITHM (iterative | normal)
#      SIF (default $ASSETS/diffusionlight.sif; build it from tools/slurm/diffusionlight.def, docs/CLUSTER.md)
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=grounded-light-%j.out
#SBATCH --partition=ICF-Research

set -euo pipefail
DEVICE="${DEVICE:-cuda}"
NEED_CUDA=$([[ "$DEVICE" == cuda ]] && echo 1 || echo 0)
SIF="${SIF:-${ASSETS:-$HOME/grounded_assets}/diffusionlight.sif}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/tools/slurm/common.sh"

[[ "${SCENE:-}" =~ ^[a-z0-9][a-z0-9-]{0,47}$ ]] || die "SCENE=${SCENE:-<unset>}: expected a scene id"
REFERENCE="scenes/calibration/$SCENE/median.png"
[[ -f "$REFERENCE" ]] || die "no $REFERENCE: the calibrate stage writes it"
echo "light probe $SCENE | $REFERENCE | ${ALGORITHM:-iterative}"
run python tools/diffusionlight_probe.py "$REFERENCE" --work "$JOB_SCRATCH/diffusionlight" --algorithm "${ALGORITHM:-iterative}"
