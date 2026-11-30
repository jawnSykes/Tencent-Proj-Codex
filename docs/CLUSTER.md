# Running the model tools on a Slurm cluster

The optional model tools (`tools/segment_sam2.py`, and the MoGe-2 vs Depth Pro 2 calibration comparison
`tools/compare_depth_backends.py`) run offline on a GPU cluster. The app, the tests and ordinary preparation do not need
any of this. Every job runs inside one Apptainer image that holds only the environment: Python 3.12, CUDA torch,
OpenCV, SAM 2, MoGe-2 and Depth Pro 2. The repository checkout (code, inputs,
`artifacts/`) and an assets directory are bind-mounted into the image, so a `git pull` takes effect without a
rebuild. Nothing needs a venv on the cluster, and `tools/slurm/submit.py` runs with any `python3`.

| Path | Holds |
|---|---|
| repo checkout (any clone) | code; bundled clips in `web/assets/`; outputs in `artifacts/cluster/` (git-ignored) |
| `~/grounded_assets/grounded-ml.sif` | the job image (`ASSETS=` moves the directory, `SIF=` the image) |
| `~/grounded_assets/hf/` | model weights, read offline by every job except `fetch_weights`; Depth Pro 2 in `hf/depthpro2/` |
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
| `fetch_weights.sbatch` | downloads SAM 2.1 large + small, MoGe-2, Depth Pro 2 L and the scene-light models (DiffusionLight's SDXL set, Intrinsic, CLIP) into `hf/` and `torch/` (the only online job) |
| `segment.sbatch` | `segment_sam2.py` on one clip → `artifacts/cluster/segment/<name>/mask.webm` + `mask.json` |
| `validate.sbatch` | `validate_sam2.py`: SAM 2 vs DAVIS manual masks, overlays, prepare runs → `artifacts/cluster/validate/` |
| `depth.sbatch` | `compare_depth_backends.py` on one background: MoGe-2 vs Depth Pro 2 calibration → `artifacts/cluster/depth/<name>/` |
| `scene.sbatch` | one stage of `build_scene.py` (segment, calibrate or assemble) for your own foreground + background → `artifacts/cluster/scenes/<name>/` |
| `light.sbatch` | `diffusionlight_probe.py` in `diffusionlight.sif`: HDR environment map of a scene's background → `scenes/calibration/<name>/envmap.npy` |

## 1. Code and inputs

```sh
git clone -b <branch> <repo-url> grounded && cd grounded
```

The validation clips (dog, camel, breakdance-flare, with their DAVIS manual masks) are bundled in
`web/assets/examples/media/`, so validation needs no download. Your own clips are not in git: `rsync` them into a
git-ignored folder of the checkout such as `scenes/inputs/`, and pass paths relative to the repo root.

The depth comparison backgrounds (`BACKGROUNDS` in `tools/slurm/clips.py`) are not in git either. From the workstation,
with the source videos in `../Tencent_Project/videos/`:

```sh
V=../Tencent_Project/videos
ssh <cluster> 'mkdir -p grounded/scenes/inputs/homographies'
rsync -av --progress $V/bg/bg-autumn-park-table.mp4 $V/virat/VIRAT_S_000002.mp4 \
    $V/virat/VIRAT_S_040002_03_001525_001569.mp4 $V/virat/VIRAT_S_050201_05_000890_000944.mp4 <cluster>:grounded/scenes/inputs/
rsync -av $V/virat/homographies/*.txt <cluster>:grounded/scenes/inputs/homographies/
```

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

**Second image: DiffusionLight.** The scene-light probe pins its own older stack (Python 3.11, torch 2.0.1 + cu118,
diffusers 0.21), so it has its own image, built the same way:

```sh
DEF=tools/slurm/diffusionlight.def OUT=artifacts/image/diffusionlight.sif tools/slurm/build_image_local.sh
rsync -av --progress artifacts/image/diffusionlight.sif <cluster>:grounded_assets/
# or on a node: DEF=tools/slurm/diffusionlight.def SIF=~/grounded_assets/diffusionlight.sif sbatch tools/slurm/build_image.sbatch
```

It clones the upstream repository (commit recorded in `/opt/DiffusionLight/COMMIT`) and installs its
`environment.yml` and `requirements.txt` unchanged. The main image also gained `requirements-light.txt` (Intrinsic and
CLIP), so rebuild `grounded-ml.sif` too.

The image installs the torch build from the `cu132` index. If `nvidia-smi` on a GPU node shows an older driver, change
the index in `grounded-ml.def` (e.g. `cu128`) and rebuild; jobs with `DEVICE=cuda` stop early with that hint if torch
cannot see the GPU. `/opt/req/pip-freeze.txt` inside the image records the exact versions.

## 3. Fetch the weights (once)

```sh
sbatch tools/slurm/fetch_weights.sbatch
cat grounded-weights-<jobid>.out        # ends with "all weights cached in ..."
```

About 3.8 GB: SAM 2.1 large (~0.9 GB) and small (~0.18 GB), MoGe-2 ViT-L (~1.3 GB), and Depth Pro 2 L (1.3 GB) with its
FOV estimator (94 MB). `SAM2_SIZES="tiny"`, `MOGE=0` and `DEPTHPRO2_SIZES="l h"` (H+ is 3.5 GB; `""` skips Depth Pro 2)
adjust the set. A rerun fetches only what is missing. After the download it resolves every file again with
`local_files_only=True`, so a missing weight fails here and not in a GPU job.

Depth Pro 2 weights are plain HTTPS downloads from Apple's CDN, not the Hugging Face Hub. They land in
`hf/depthpro2/`, so the jobs stage them with the other weights. Each file is checked against the server's
`Content-Length`, and its SHA-256 goes into `hf/depthpro2/SHA256SUMS`; a rerun re-verifies them. Their licence (Apple
Machine Learning Research Model License) allows research, non-commercial use only. See `THIRD_PARTY.md`.

The scene-light models add about 20 GB: Stable Diffusion XL base (fp16 and fp32 safetensors), ControlNet depth SDXL,
the SDXL fp16 VAE fix and DPT hybrid MiDaS for DiffusionLight (`DIFFUSIONLIGHT=0` skips them), plus CLIP ViT-L/14 and
Intrinsic's weights (`LIGHT=0` skips them; Intrinsic's go to `torch/` and are **academic use only**). The fetch loads
Intrinsic and CLIP once the way the jobs do, so anything they pull on first use is cached.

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

### Depth backends (MoGe-2 vs Depth Pro 2)

```sh
python3 tools/slurm/submit.py depth --dry-run        # one GPU job per background in clips.py BACKGROUNDS
python3 tools/slurm/submit.py depth --bg autumn-park # start with one
python3 tools/slurm/submit.py depth                  # autumn park + three VIRAT clips, in parallel
python3 tools/slurm/submit.py depth --background scenes/inputs/own.mp4 [--homography H.txt]
cat grounded-depth-<jobid>.out
```

Each job runs both backends on the temporal-median frame, on `--frames` (10) single frames spread through the clip,
and, for Depth Pro 2, `infer_video` over `--video-frames` (32) consecutive frames with `--video-window` (16). Every
result goes through the same ground-plane fit as `calibrate_background.py`. `--depthpro2-size h` uses H+ (fetch it
first) and `--backends depthpro2` skips MoGe-2. If `infer_video` runs out of GPU memory, the single-frame results are
kept and the summary says so; rerun with `--video-window 8`.

### Your own scene (foreground + background → app scene)

```sh
rsync -av fg.mp4 bg.mp4 <cluster>:grounded/scenes/inputs/          # from the workstation
python3 tools/slurm/submit.py scene --object scenes/inputs/fg.mp4 --background scenes/inputs/bg.mp4 \
    --box 410 120 260 520 --height 0.6 --name my-dog [--title "My dog"] [--object-start 2 --object-duration 4] --dry-run
```

This submits three jobs of `scene.sbatch` and one of `light.sbatch`. **segment** normalises the object video (constant
frame rate, short side at most 1080, VP9) and runs SAM 2.1 from your prompt. **calibrate** runs Depth Pro 2 on the
background's temporal-median frame, then Intrinsic (diffuse shading, albedo removed) and CLIP (sunny vs overcast) on the
same frame, all cached in `scenes/calibration/<name>/`. Both run in parallel. **light** runs after calibrate:
DiffusionLight paints a chrome ball into the median frame and turns it into an HDR environment map (`envmap.npy`, with
`envmap-preview.png` to eyeball). `--light-algorithm normal` is the faster single-pass variant of the default
`iterative`. **assemble** runs after segment and light with `afterok`: it runs `prepare.py` on the SAM 2 mask (anchor
track, reference height), the relight preprocessing, and the calibration that pairs your subject with the background.
The light comes from the environment map (sun direction, and the sun's share of the light: none under an overcast sky,
which leaves only the contact shadow), the ground light map from Intrinsic's shading, with CLIP able to veto a painted
sun. The cluster jobs pass `--light-models require`, so a missing model fails the job instead of falling back to the
single-image estimate; `relight-report.json` → `light` records what was used. Prompt coordinates are in **source-video pixels**; `--prompt-frame` counts
from `--object-start`. `--height` is the subject's real height in metres. The background needs at least as many
seconds after `--start` as the object clip lasts. All arguments are in `artifacts/cluster/scenes/<name>/args.txt`; a
failed stage can be resubmitted by hand with `STAGE=<stage> ARGS=<that file> sbatch --gres=gpu:1 tools/slurm/scene.sbatch`.

`--box-from-mask MASK.webm` prompts SAM 2 with a mask video's bounding box on `--prompt-frame` instead of `--box`, which
is handy for clips that already have a reference mask. For example, the bundled camel and breakdancer against every
background:

```sh
M=web/assets/examples/media
for fg in camel:1.65 breakdance-flare:1.15; do
  for bg in autumn-park:bg-autumn-park-table.mp4 virat-000002:VIRAT_S_000002.mp4 \
            virat-040002:VIRAT_S_040002_03_001525_001569.mp4 virat-050201:VIRAT_S_050201_05_000890_000944.mp4; do
    python3 tools/slurm/submit.py scene --object $M/${fg%%:*}-object.webm --box-from-mask $M/${fg%%:*}-mask.webm \
        --height ${fg##*:} --background scenes/inputs/${bg##*:} --name ${fg%%:*}-${bg%%:*}
  done
done
```

Each scene is calibrated and segmented in its own jobs. A calibration cache records which background it came from
and recomputes for a different one, so reusing a `--name` for a new background is safe. Without `--name`, the id is
the object's file name made valid (`Dog Walk.v2.mp4` → `dog-walk-v2`).

Then, on your machine:

```sh
rsync -a <cluster>:grounded/artifacts/cluster/scenes/my-dog/bundle/my-dog/ artifacts/cluster/scenes/my-dog/bundle/my-dog/
python tools/build_scene.py install artifacts/cluster/scenes/my-dog/bundle/my-dog
npm start   # http://localhost:4173/?example=my-dog
```

Check `artifacts/cluster/scenes/<name>/segment/mask.json` (review list) before trusting the mask.

## Results

- `artifacts/cluster/segment/<name>/mask.webm`: grayscale VP8 mask matching the object's size, fps and frame count,
  ready for `tools/prepare.py --method mask --mask ...`. `mask.json` holds the model, the prompt, per-frame mask area
  and the review list: empty frames and frames where the area jumps by more than 35%.
- `artifacts/cluster/validate/summary.json`: per clip, IoU (mean/median/min/p90), contact-anchor drift in pixels,
  the prepared anchor-track difference between SAM 2 and manual masks, and reference heights.
- `artifacts/cluster/validate/<clip>/overlays/`: the worst-IoU, largest-drift and lowest-feet frames. The manual
  mask is green, SAM 2 magenta, and tinted pixels are disagreement. Look at the feet: the contact anchor comes from
  the bottom strip of the mask.

- `artifacts/cluster/depth/<name>/summary.md` and `report.json`: per backend, focal length, fov, camera height,
  pitch, roll, ground inliers and median ground error for the median frame, and mean ± std over the single frames and
  the video window (std is the stability measure for a static camera); seconds per frame and peak GPU memory. With a
  VIRAT homography, a similarity fit of the calibrated ground to the homography's ground gives a scale (1 = the same
  metres) and a relative residual. `median.jpg`, `<backend>-depth.jpg` and `<backend>-ground.jpg` (inliers in green)
  are for inspection.

Copy results back with `rsync -a cluster:grounded/artifacts/cluster/ artifacts/cluster/`. Evidence worth keeping
goes into `docs/validation/` deliberately, not automatically.

## Estimates

`submit.py` sets `--time` to `SETUP_S + MARGIN × frames × rate`, with a `MIN_TIME_S` floor, clamped to the
partition limit. It sets `--mem` from the frame count, because SAM 2 holds every frame as a 1024² float tensor. The
rates in `RATES` (and `DEPTH_RATES` for the depth job) are marked *assumed* until measured. After the first runs, replace them with the measured times
(`elapsedSeconds` in `mask.json` ÷ frames). Every job is safe to resubmit: `segment` runs with `--resume` and skips
a clip whose mask already matches its inputs and settings, and `validate` regenerates its outputs.

## Running locally instead

Depth comparison, on CPU (MoGe-2 ~20 s and Depth Pro 2 S ~10 s per 1080p frame on a desktop CPU; L and H are slower):

```sh
python -m pip install -r requirements-calibration.txt -r requirements-depthpro2.txt --extra-index-url https://download.pytorch.org/whl/cpu
python tools/slurm/precache_weights.py --sam2 --depthpro2 s     # research-only weights, into $HF_HOME/depthpro2
python tools/compare_depth_backends.py scenes/inputs/bg-autumn-park-table.mp4 --id autumn-park \
    --depthpro2-size s --frames 3 --video-frames 0 --device cpu
```

SAM 2:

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
