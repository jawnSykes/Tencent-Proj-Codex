#!/bin/bash
# Build the job image ($SIF, default ~/grounded_assets/grounded-ml.sif) from tools/slurm/grounded-ml.def on a
# compute node. From the repo root on the head node, once, and again after any requirements*.txt change:
#     sbatch tools/slurm/build_image.sbatch
#     cat grounded-build-JOB_ID.out
# Needs ~20-30 GB free on node-local /disk/scratch (--fakeroot cannot build on Lustre/NFS). When scratch is full,
# build on a workstation instead: tools/slurm/build_image_local.sh, then rsync the image (docs/CLUSTER.md, step 2).
# Env: ASSETS (~/grounded_assets) DEF (tools/slurm/grounded-ml.def) SIF ($ASSETS/grounded-ml.sif). Partition: ICF-Research (header); -p overrides.
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=grounded-build-%j.out
#SBATCH --partition=ICF-Research

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
DEF="${DEF:-tools/slurm/grounded-ml.def}"   # or tools/slurm/diffusionlight.def (with SIF=$ASSETS/diffusionlight.sif)
[[ -f "$DEF" ]] || { echo "error: no $DEF: submit from the repository root" >&2; exit 1; }
ASSETS="${ASSETS:-$HOME/grounded_assets}"
SIF="${SIF:-$ASSETS/grounded-ml.sif}"
SCRATCH="/disk/scratch/$USER/grounded-build-${SLURM_JOB_ID:-local}"   # as in ../Tencent_Project; emptied before and after
rm -rf "$SCRATCH"
export APPTAINER_TMPDIR="$SCRATCH/tmp" APPTAINER_CACHEDIR="$SCRATCH/cache"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "$(dirname "$SIF")"
trap 'rm -rf "$SCRATCH"' EXIT
trap 'exit 143' TERM INT
echo "$(hostname): building $SIF (build space $SCRATCH, $(df -h --output=avail "$SCRATCH" | tail -1 | tr -d ' ') free)"

apptainer build --fakeroot --force "$SIF.tmp" "$DEF"
mv "$SIF.tmp" "$SIF"                       # a failed build never replaces a working image
apptainer exec "$SIF" sh -c 'cat /opt/req/built-at.txt 2>/dev/null || cat /opt/DiffusionLight/built-at.txt'
ls -la "$SIF"
