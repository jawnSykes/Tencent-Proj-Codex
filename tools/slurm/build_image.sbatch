#!/bin/bash
# Build the job image ($SIF, default ~/grounded_assets/grounded-ml.sif) from tools/slurm/grounded-ml.def on a
# compute node. From the repo root on the head node, once, and again after any requirements*.txt change:
#     sbatch tools/slurm/build_image.sbatch
#     cat grounded-build-JOB_ID.out
# Env: ASSETS (~/grounded_assets) SIF ($ASSETS/grounded-ml.sif) Build space: /disk/scratch/$USER/grounded/<job id>
#      (node-local; the unpacked build, ~20-30 GB, cannot go on Lustre/NFS with --fakeroot).
#      Partition: ICF-Research (header); SBATCH_PARTITION or -p overrides.
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=grounded-build-%j.out
#SBATCH --partition=ICF-Research

set -euo pipefail
NEED_IMAGE=0
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-.}/tools/slurm/common.sh"   # build space: $APPTAINER_TMPDIR / $APPTAINER_CACHEDIR in job scratch
mkdir -p "$APPTAINER_CACHEDIR" "$(dirname "$SIF")"
echo "building $SIF"

apptainer build --fakeroot --force "$SIF.tmp" tools/slurm/grounded-ml.def
mv "$SIF.tmp" "$SIF"                       # a failed build never replaces a working image
apptainer exec "$SIF" cat /opt/req/built-at.txt
ls -la "$SIF"
