# Sourced by the tools/slurm/*.sbatch jobs. `run CMD...` runs CMD inside the job image, with the repo and the
# assets directory mounted. ASSETS (default ~/grounded_assets) holds the image (grounded-ml.sif; SIF overrides it)
# and the model weights (hf/). See docs/CLUSTER.md.
# ONLINE=1 allows downloads (fetch_weights.sbatch only). NEED_CUDA=1 stops the job early when torch cannot use the GPU.
# NEED_IMAGE=0 (build_image.sbatch) stops after the scratch setup: no image, weights or torch checks.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
ASSETS="${ASSETS:-$HOME/grounded_assets}"
SIF="${SIF:-$ASSETS/grounded-ml.sif}"
die() { echo "error: $*" >&2; exit 1; }
[[ -f tools/segment_sam2.py ]] || die "submit from the repository root (no tools/segment_sam2.py in $PWD)"

# Job scratch: node-local disk, never the shared filesystem or the node's /tmp. Every job gets
# $SCRATCH_ROOT/<job id>, emptied when the job starts and removed when it ends (also on scancel / time limit).
# Leftovers of this user's grounded jobs on this node that are no longer in squeue are removed at start too.
SCRATCH_ROOT="${SCRATCH_ROOT:-/disk/scratch/$USER}/grounded"
JOB_SCRATCH="$SCRATCH_ROOT/${SLURM_JOB_ID:-local-$$}"
mkdir -p "$SCRATCH_ROOT" 2>/dev/null && [[ -w "$SCRATCH_ROOT" ]] \
    || die "cannot write $SCRATCH_ROOT on $(hostname): node-local scratch is required (set SCRATCH_ROOT; docs/CLUSTER.md)"
if live="$(squeue -h -o %i -u "$USER" 2> /dev/null)"; then    # skipped if squeue cannot answer
    for old in "$SCRATCH_ROOT"/*/; do
        [[ -d "$old" ]] || continue
        id="$(basename "$old")"
        [[ "$old" == "$JOB_SCRATCH/" ]] || grep -qx "$id" <<< "$live" || rm -rf "$old"
    done
fi
rm -rf "$JOB_SCRATCH"
mkdir -p "$JOB_SCRATCH/tmp"
trap 'rm -rf "$JOB_SCRATCH"' EXIT
trap 'exit 143' TERM INT           # Slurm sends TERM on scancel / time limit: exit so the EXIT trap cleans up
export APPTAINER_TMPDIR="$JOB_SCRATCH/tmp" APPTAINER_CACHEDIR="$JOB_SCRATCH/cache"
export APPTAINERENV_TMPDIR="$JOB_SCRATCH/tmp"    # TMPDIR inside the image: Python tempfiles, SAM 2 frames
echo "$(hostname) | job ${SLURM_JOB_ID:-local} | scratch $JOB_SCRATCH ($(df -h --output=avail "$JOB_SCRATCH" | tail -1 | tr -d ' ') free)"
[[ "${NEED_IMAGE:-1}" == 1 ]] || return 0

[[ -f "$SIF" ]] || die "no job image at $SIF: run 'sbatch tools/slurm/build_image.sbatch' first (docs/CLUSTER.md, step 2)"

# Set here, not inherited, so a stale value in the submitting shell cannot break the job.
export HF_HOME="$ASSETS/hf" TORCH_HOME="$ASSETS/torch"
OFFLINE=$([[ "${ONLINE:-0}" == 1 ]] && echo 0 || echo 1)
export HF_HUB_OFFLINE=$OFFLINE TRANSFORMERS_OFFLINE=$OFFLINE PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$TORCH_HOME"

BINDS=(--bind "$PWD" --bind "$ASSETS" --bind "$JOB_SCRATCH")
run() { apptainer exec --nv "${BINDS[@]}" --pwd "$PWD" "$SIF" "$@"; }

if [[ "$OFFLINE" == 1 && "${NEED_WEIGHTS:-1}" == 1 ]]; then
    [[ -d "$HF_HOME/hub" ]] || die "no model weights in $HF_HOME: run 'sbatch tools/slurm/fetch_weights.sbatch' first (docs/CLUSTER.md, step 3)"
fi

echo "image $SIF | weights $HF_HOME ($(du -sh "$HF_HOME" 2>/dev/null | cut -f1)) | offline $OFFLINE"
nvidia-smi -L 2>/dev/null || echo "no NVIDIA GPU visible"
run python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
if [[ "${NEED_CUDA:-0}" == 1 ]]; then
    run python -c "import sys, torch; sys.exit(not torch.cuda.is_available())" \
        || die "DEVICE=cuda but torch sees no GPU on $(hostname): no GPU allocated, or the NVIDIA driver is older than the image's CUDA build (see nvidia-smi above)"
fi
