# Running the model tools on a Slurm cluster

The optional model tools (`tools/segment_sam2.py`, and later the depth comparison) run offline on a GPU cluster.
The app, the tests and ordinary preparation do not need any of this. Every job runs inside one Apptainer image that
holds only the environment: Python 3.12, CUDA torch, OpenCV, SAM 2 and MoGe-2. The repository checkout (code, inputs,
`artifacts/`) and an assets directory are bind-mounted into the image, so a `git pull` takes effect without a
rebuild. Nothing needs a venv on the cluster, and `tools/slurm/submit.py` runs with any `python3`.

| Path | Holds |
|---|---|
| repo checkout (any clone) | code; bundled clips in `web/assets/`; outputs in `artifacts/cluster/` (git-ignored) |
| `~/grounded_assets/grounded-ml.sif` | the job image (`ASSETS=` moves the directory, `SIF=` the image) |
| `~/grounded_assets/hf/` | model weights, read offline by every job except `fetch_weights` |
| `/dev/shm/grounded-$USER-<job id>/` | per-job temp space in the compute node's RAM: SAM 2 frames, `TMPDIR` |
| `/disk/scratch/$USER/grounded-hf/` | node-local copy of the weights, refreshed by each model job |

The repo checkout and `ASSETS` must be on a filesystem that every compute node sees (the shared Lustre filesystem
is fine: jobs read a few large files there and write small outputs). Job temp space is the opposite: it must be on
the node. `/disk/scratch` and `/tmp` on the nodes can be full, so jobs use `/dev/shm` (RAM, counted against the job's
`--mem`; a few MB for the bundled clips). Every job empties its folder at start and deletes it at exit, including on
`scancel` or a time limit.

Jobs that load models first copy the weights to `/disk/scratch/$USER/grounded-hf` on their node (`rsync` under
`flock`, only what changed; kept between jobs), because memory-mapping them over Lustre is slow. `STAGE=0` reads them
in place; a node with too little free space on `/disk/scratch` falls back to reading in place.

`ASSETS` must be on a filesystem that every compute node sees. It is separate from other projects' assets, so
images and weights never collide. Weights and images are never committed or copied into `web/assets/` or the
handoff payload.

Every job header requests the `ICF-Research` partition (`PARTITION` in `submit.py` must match). To use another
one, `export SBATCH_PARTITION=<name>` before `sbatch`/`submit.py`, or pass `submit.py ... -- --partition=<name>`;
both override the header. `submit.py` prints the partition and reads its time limit from `sinfo`.

| Job (`tools/slurm/`) | Does |
|---|---|
| `build_image_local.sh` | builds `grounded-ml.sif` from `grounded-ml.def` on a workstation (the cluster's scratch is full) |
| `build_image.sbatch` | the same build on a compute node, when `/disk/scratch` has ~30 GB free |
| `fetch_weights.sbatch` | downloads SAM 2.1 large + small and MoGe-2 into `hf/` (the only online job) |
| `segment.sbatch` | `segment_sam2.py` on one clip → `artifacts/cluster/segment/<name>/mask.webm` + `mask.json` |
| `validate.sbatch` | `validate_sam2.py`: SAM 2 vs DAVIS manual masks, overlays, prepare runs → `artifacts/cluster/validate/` |

## 1. Code and inputs

```sh
git clone -b <branch> <repo-url> grounded && cd grounded
```

The validation clips (dog, camel, breakdance-flare, with their DAVIS manual masks) are bundled in
`web/assets/examples/media/`, so validation needs no download. Your own clips are not in git: `rsync` them into a
git-ignored folder of the checkout such as `scenes/inputs/`, and pass paths relative to the repo root.

## 2. Build the image (once, and after any `requirements*.txt` change)

The build unpacks ~20-30 GB, and Apptainer cannot build with `--fakeroot` on Lustre or NFS. The cluster's node-local
`/disk/scratch` was full when checked, so build on a workstation (Linux, x86-64) and copy the image over:

```sh
# once, on Ubuntu (https://apptainer.org/docs/admin/latest/installation.html)
sudo add-apt-repository -y ppa:apptainer/ppa && sudo apt update && sudo apt install -y apptainer

tools/slurm/build_image_local.sh                     # -> artifacts/image/grounded-ml.sif (~30 GB free needed)
rsync -av --progress artifacts/image/grounded-ml.sif <cluster>:grounded_assets/
```

The script builds in `artifacts/image/build-tmp` (emptied before and after), not `/tmp`, which is often a small
in-memory tmpfs. Ubuntu 24.04 and later restrict the unprivileged user namespaces that `--fakeroot` uses. If the build
fails for that reason, rerun with `SUDO=1` to build as root. When `/disk/scratch` on the nodes has ~30 GB free again,
`sbatch tools/slurm/build_image.sbatch` builds there instead.

The image installs the torch build from the `cu132` index. If `nvidia-smi` on a GPU node shows an older driver, change
the index in `grounded-ml.def` (e.g. `cu128`) and rebuild; jobs with `DEVICE=cuda` stop early with that hint if torch
cannot see the GPU. `/opt/req/pip-freeze.txt` inside the image records the exact versions.

## 3. Fetch the weights (once)

```sh
sbatch tools/slurm/fetch_weights.sbatch
cat grounded-weights-<jobid>.out        # ends with "all weights cached in ..."
```

About 2.4 GB: SAM 2.1 large (~0.9 GB) and small (~0.18 GB), plus MoGe-2 ViT-L (~1.3 GB). `SAM2_SIZES="tiny"` and `MOGE=0` adjust
the set. A rerun fetches only what is missing. After the download it resolves every file again with
`local_files_only=True`, so a missing weight fails here and not in a GPU job.

## 4. Submit

From the repo root on the head node:

```sh
python3 tools/slurm/submit.py all --dry-run   # partition, estimates and the exact sbatch lines
python3 tools/slurm/submit.py all             # segment dog / camel / breakdance-flare in parallel -> validate
squeue -u "$USER"
cat grounded-segment-<jobid>.out grounded-validate-<jobid>.out
```

`all` submits one GPU `segment` job per validation clip and one CPU `validate` job. The validate job waits for all
of them (`afterok`) and is cancelled if any fails. Validation prompts SAM 2 with the bounding box of the manual mask
on frame 0. It therefore measures tracking quality, not how well someone places a prompt.

Single jobs:

```sh
python3 tools/slurm/submit.py segment --clip dog --size small        # quick smoke run
python3 tools/slurm/submit.py segment --object scenes/inputs/me.webm --box 410 120 260 520 --point 540 300
python3 tools/slurm/submit.py validate --clip dog
```

Find prompt coordinates (source pixels) by opening a frame in any image viewer. `--prompt-frame N` prompts a later
frame. SAM 2 then tracks forward from it and back to frame 0. `--offload` keeps frames and tracking state in host
RAM for long clips (submit.py warns when the frames alone would exceed ~8 GB of GPU memory).

## Results

- `artifacts/cluster/segment/<name>/mask.webm`: grayscale VP8 mask matching the object's size, fps and frame count,
  ready for `tools/prepare.py --method mask --mask ...`. `mask.json` holds the model, the prompt, per-frame mask area
  and the review list: empty frames and frames where the area jumps by more than 35%.
- `artifacts/cluster/validate/summary.json`: per clip, IoU (mean/median/min/p90), contact-anchor drift in pixels,
  the prepared anchor-track difference between SAM 2 and manual masks, and reference heights.
- `artifacts/cluster/validate/<clip>/overlays/`: the worst-IoU, largest-drift and lowest-feet frames. The manual
  mask is green, SAM 2 magenta, and tinted pixels are disagreement. Look at the feet: the contact anchor comes from
  the bottom strip of the mask.

Copy results back with `rsync -a cluster:grounded/artifacts/cluster/ artifacts/cluster/`. Evidence worth keeping
goes into `docs/validation/` deliberately, not automatically.

## Estimates

`submit.py` sets `--time` to `SETUP_S + MARGIN × frames × rate`, with a `MIN_TIME_S` floor, clamped to the
partition limit. It sets `--mem` from the frame count, because SAM 2 holds every frame as a 1024² float tensor. The
rates in `RATES` are marked *assumed* until measured. After the first runs, replace them with the measured times
(`elapsedSeconds` in `mask.json` ÷ frames). Every job is safe to resubmit: `segment` runs with `--resume` and skips
a clip whose mask already matches its inputs and settings, and `validate` regenerates its outputs.

## Running locally instead

```sh
python -m pip install setuptools wheel torch==2.15.0 torchvision==0.29.2 --extra-index-url https://download.pytorch.org/whl/cpu
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -r requirements-segmentation.txt
python tools/segment_sam2.py --object web/assets/examples/media/dog-object.webm --box 66 234 539 440 \
    --checkpoint facebook/sam2.1-hiera-small --device cpu --output artifacts/sam2-local/dog/mask.webm
python tools/compare_masks.py compare --candidate artifacts/sam2-local/dog/mask.webm \
    --reference web/assets/examples/media/dog-mask.webm --object web/assets/examples/media/dog-object.webm \
    --output artifacts/sam2-local/dog/compare
```

SAM 2 prints a warning about its skipped CUDA extension, which only affects small-hole post-processing. On CPU,
expect seconds per frame; see `RATES` for the current numbers.
