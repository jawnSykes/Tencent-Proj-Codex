#!/bin/bash
# Build the job image ($SIF, default ~/grounded_assets/grounded-ml.sif) from tools/slurm/grounded-ml.def on a
# compute node. From the repo root on the head node, once, and again after any requirements*.txt change:
#     sbatch tools/slurm/build_image.sbatch
#     cat grounded-build-JOB_ID.out
# Env: ASSETS (~/grounded_assets) SIF ($ASSETS/grounded-ml.sif) BUILD_SCRATCH (build space; default $TMPDIR or /tmp,
#      point it at node-local disk if those are small). Partition: ICF-Research (header); SBATCH_PARTITION or -p overrides.
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=grounded-build-%j.out
#SBATCH --partition=ICF-Research

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
[[ -f tools/slurm/grounded-ml.def ]] || { echo "error: submit from the repository root" >&2; exit 1; }
ASSETS="${ASSETS:-$HOME/grounded_assets}"
SIF="${SIF:-$ASSETS/grounded-ml.sif}"
SCRATCH="${BUILD_SCRATCH:-${TMPDIR:-/tmp}}/grounded-build-$USER-${SLURM_JOB_ID:-local}"
export APPTAINER_TMPDIR="$SCRATCH/tmp" APPTAINER_CACHEDIR="$SCRATCH/cache"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "$(dirname "$SIF")"
trap 'rm -rf "$SCRATCH"' EXIT
echo "$(hostname): building $SIF (build space $SCRATCH, $(df -h --output=avail "$SCRATCH" | tail -1 | tr -d ' ') free)"

apptainer build --fakeroot --force "$SIF.tmp" tools/slurm/grounded-ml.def
mv "$SIF.tmp" "$SIF"                       # a failed build never replaces a working image
apptainer exec "$SIF" cat /opt/req/built-at.txt
ls -la "$SIF"
