#!/bin/bash
# Score the SAM 2 masks of the bundled clips against their DAVIS manual masks (IoU, contact-anchor drift, PNG
# overlays, a prepare.py run on each mask) -> artifacts/cluster/validate/. No model loads, so this is a CPU job.
# From the repo root on the head node (submit.py all chains it after the segment jobs):
#     python3 tools/slurm/submit.py validate
#     cat grounded-validate-JOB_ID.out
# Env: CLIPS ("dog camel breakdance-flare")
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=grounded-validate-%j.out
#SBATCH --partition=ICF-Research

set -euo pipefail
NEED_WEIGHTS=0
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/tools/slurm/common.sh"

read -r -a NAMES <<< "${CLIPS:-dog camel breakdance-flare}"
run python tools/slurm/validate_sam2.py --clips "${NAMES[@]}"
