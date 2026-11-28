# Sourced by the tools/slurm/*.sbatch jobs. `run CMD...` runs CMD inside the job image, with the repo and the
# assets directory mounted. ASSETS (default ~/grounded_assets) holds the image (grounded-ml.sif; SIF overrides it)
# and the model weights (hf/). See docs/CLUSTER.md.
# ONLINE=1 allows downloads (fetch_weights.sbatch only). NEED_CUDA=1 stops the job early when torch cannot use the GPU.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
ASSETS="${ASSETS:-$HOME/grounded_assets}"
SIF="${SIF:-$ASSETS/grounded-ml.sif}"
die() { echo "error: $*" >&2; exit 1; }
[[ -f tools/segment_sam2.py ]] || die "submit from the repository root (no tools/segment_sam2.py in $PWD)"

# Job temp space (SAM 2 frame JPEGs, Python tempfiles; a few MB to a few hundred MB) in node-local RAM: the node's
# /tmp and /disk/scratch can be full, and Lustre is slow. /dev/shm counts against the job's --mem. Each job's
# folder is emptied at start and removed at exit (also on scancel / time limit).
JOB_SCRATCH="/dev/shm/grounded-$USER-${SLURM_JOB_ID:-local-$$}"
rm -rf "$JOB_SCRATCH"
mkdir -p "$JOB_SCRATCH/tmp" || die "cannot create $JOB_SCRATCH on $(hostname)"
trap 'rm -rf "$JOB_SCRATCH"' EXIT
trap 'exit 143' TERM INT           # Slurm sends TERM on scancel / time limit: exit so the EXIT trap cleans up
export APPTAINER_TMPDIR="$JOB_SCRATCH/tmp" APPTAINER_CACHEDIR="$JOB_SCRATCH/cache"
export APPTAINERENV_TMPDIR="$JOB_SCRATCH/tmp"    # TMPDIR inside the image: Python tempfiles, SAM 2 frames
echo "$(hostname) | job ${SLURM_JOB_ID:-local} | scratch $JOB_SCRATCH ($(df -h --output=avail "$JOB_SCRATCH" | tail -1 | tr -d ' ') free)"
[[ -f "$SIF" ]] || die "no job image at $SIF: build it (tools/slurm/build_image_local.sh, then rsync) first (docs/CLUSTER.md, step 2)"

# Set here, not inherited, so a stale value in the submitting shell cannot break the job.
export HF_HOME="$ASSETS/hf" TORCH_HOME="$ASSETS/torch"
OFFLINE=$([[ "${ONLINE:-0}" == 1 ]] && echo 0 || echo 1)
export HF_HUB_OFFLINE=$OFFLINE TRANSFORMERS_OFFLINE=$OFFLINE PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$TORCH_HOME"

BINDS=(--bind "$PWD" --bind "$ASSETS" --bind "$JOB_SCRATCH")
run() { apptainer exec --nv "${BINDS[@]}" --pwd "$PWD" "$SIF" "$@"; }

if [[ "$OFFLINE" == 1 && "${NEED_WEIGHTS:-1}" == 1 ]]; then
    [[ -d "$HF_HOME/hub" ]] || die "no model weights in $HF_HOME: run 'sbatch tools/slurm/fetch_weights.sbatch' first (docs/CLUSTER.md, step 3)"
    # Models load by memory-mapping their files, which is slow over a network filesystem: copy the weights to
    # the node's local scratch first (once per node; later jobs only copy what changed). STAGE=0 reads them in place.
    # Same as ../Tencent_Project, in a folder of our own so the two projects' weights never mix; kept between jobs.
    LOCAL="/disk/scratch/$USER/grounded-hf"
    if [[ "${STAGE:-1}" == 1 ]] && command -v rsync >/dev/null && mkdir -p "$LOCAL" 2>/dev/null; then
        need=$(du -sk "$HF_HOME" | cut -f1) free=$(df -k --output=avail "$LOCAL" | tail -1)
        if (( free > need + 10 * 1024 * 1024 )); then
            echo "staging weights $HF_HOME -> $LOCAL ($(( need / 1024 / 1024 )) GB) ..."
            t0=$SECONDS
            flock "$LOCAL.lock" rsync -a "$HF_HOME/" "$LOCAL/"           # one copy at a time per node
            echo "staged in $(( SECONDS - t0 )) s"
            export HF_HOME="$LOCAL"
            BINDS+=(--bind "$LOCAL")
        else
            echo "warning: $(( free / 1024 / 1024 )) GB free on $LOCAL, too little to stage; reading weights over the network" >&2
        fi
    fi
fi

# Depth Pro 2 checkpoints (plain files from Apple's CDN) live inside HF_HOME, so they are staged with the rest.
export DEPTHPRO2_DIR="$HF_HOME/depthpro2"

echo "image $SIF | weights $HF_HOME ($(du -sh "$HF_HOME" 2>/dev/null | cut -f1)) | offline $OFFLINE"
nvidia-smi -L 2>/dev/null || echo "no NVIDIA GPU visible"
run python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
if [[ "${NEED_CUDA:-0}" == 1 ]]; then
    run python -c "import sys, torch; sys.exit(not torch.cuda.is_available())" \
        || die "DEVICE=cuda but torch sees no GPU on $(hostname): no GPU allocated, or the NVIDIA driver is older than the image's CUDA build (see nvidia-smi above)"
fi
