# Sourced by the tools/slurm/*.sbatch jobs. `run CMD...` runs CMD inside the job image, with the repo and the
# assets directory mounted. ASSETS (default ~/grounded_assets) holds the image (grounded-ml.sif; SIF overrides it)
# and the model weights (hf/). See docs/CLUSTER.md.
# ONLINE=1 allows downloads (fetch_weights.sbatch only). NEED_CUDA=1 stops the job early when torch cannot use the GPU.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
ASSETS="${ASSETS:-$HOME/grounded_assets}"
SIF="${SIF:-$ASSETS/grounded-ml.sif}"
die() { echo "error: $*" >&2; exit 1; }
[[ -f tools/segment_sam2.py ]] || die "submit from the repository root (no tools/segment_sam2.py in $PWD)"
[[ -f "$SIF" ]] || die "no job image at $SIF: run 'sbatch tools/slurm/build_image.sbatch' first (docs/CLUSTER.md, step 2)"

# Set here, not inherited, so a stale value in the submitting shell cannot break the job.
export HF_HOME="$ASSETS/hf" TORCH_HOME="$ASSETS/torch"
OFFLINE=$([[ "${ONLINE:-0}" == 1 ]] && echo 0 || echo 1)
export HF_HUB_OFFLINE=$OFFLINE TRANSFORMERS_OFFLINE=$OFFLINE PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$TORCH_HOME"

BINDS=(--bind "$PWD" --bind "$ASSETS")
run() { apptainer exec --nv "${BINDS[@]}" --pwd "$PWD" "$SIF" "$@"; }

if [[ "$OFFLINE" == 1 && "${NEED_WEIGHTS:-1}" == 1 ]]; then
    [[ -d "$HF_HOME/hub" ]] || die "no model weights in $HF_HOME: run 'sbatch tools/slurm/fetch_weights.sbatch' first (docs/CLUSTER.md, step 3)"
fi

echo "$(hostname) | job ${SLURM_JOB_ID:-local} | image $SIF | weights $HF_HOME ($(du -sh "$HF_HOME" 2>/dev/null | cut -f1)) | offline $OFFLINE"
nvidia-smi -L 2>/dev/null || echo "no NVIDIA GPU visible"
run python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
if [[ "${NEED_CUDA:-0}" == 1 ]]; then
    run python -c "import sys, torch; sys.exit(not torch.cuda.is_available())" \
        || die "DEVICE=cuda but torch sees no GPU on $(hostname): no GPU allocated, or the NVIDIA driver is older than the image's CUDA build (see nvidia-smi above)"
fi
