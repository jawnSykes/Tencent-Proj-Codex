# Brief: Depth Pro 2 for background calibration (next agent)

Written 2026-11-28, at the end of the SAM 2 work. Read `AGENTS.md`, `HANDOFF.md`, [CLUSTER.md](CLUSTER.md) and this file
first. Branch: `feat/static-bg-calib-and-masking`. Do not push, publish or submit cluster jobs unless the user asks;
the user runs the cluster commands and pastes the logs.

## Progress (2026-11-28)

Steps 1–3 are implemented on this branch: `requirements-depthpro2.txt` (timm 1.0.31, `depth_pro_2` @ aa389cb; it
installs beside torch 2.15.0 / Python 3.12 without changing torch), the image and `%test` import, the CDN download in
`precache_weights.py` and `fetch_weights.sbatch` (`DEPTHPRO2_SIZES`, default `l`), `--depth-backend depthpro2` with
`run_depthpro2` / `estimate_calibration` in `calibrate_background.py`, `tools/compare_depth_backends.py`,
`tools/slurm/depth.sbatch` and `submit.py depth`. Upstream caches CDN weights through `torch.hub`
(`$TORCH_HOME/hub/checkpoints`); here they live in `$HF_HOME/depthpro2/` so the jobs stage them, and the config is
pointed at those files. The cache file is `depthpro2-<size>.npz`, not `depthpro2.npz`. Step 4 (the gate) waits for
cluster results. The user accepted the research-only, non-commercial weights licence on 2026-11-28.

## Where things stand

- **MoGe-2 calibration** (`tools/calibrate_background.py`) turns a static-camera background video into a local scene:
  temporal median frame → MoGe-2 point map, normals and intrinsics (`run_moge`) → dominant up-normal → RANSAC ground
  plane → the app camera `{height, distance, targetZ, fov, roll, pitch}`, a still occluder depth layer and a start
  position. Output goes to the git-ignored `web/assets/local-scenes/<id>/`. Its `scene.json` `preparation.calibration`
  records plane height, pitch, roll, ground inliers and the median ground error.
  - Local scenes already exist for `autumn-park` and eight `virat-*` clips. Cached MoGe outputs (`median.png`,
    `moge.npz`) are in `scenes/calibration/<id>/`. These are your baselines, so do not delete them.
  - Autumn park reference result: camera height 1.30 m, pitch -5.9°, roll -0.14°, fov 40.3°.
  - The source videos live in `../Tencent_Project/videos/` (`bg/`, `virat/`) and are not in git. VIRAT homographies
    are a sanity check only.
- **SAM 2 is done and validated** (2026-11-28, [VALIDATION.md](VALIDATION.md)). SAM 2.1 large matched the DAVIS
  manual masks with IoU 0.95–0.96 on dog, camel and breakdance-flare. The user compared the scenes in the app and
  judged the SAM 2 version better. That makes SAM 2 the mask source for Phase 3 below.
- **The cluster setup works.** Partition `ICF-Research`; Apptainer image `~/grounded_assets/grounded-ml.sif`; weights
  in `~/grounded_assets/hf`. Facts that cost time to learn:
  - **Image builds.** Node-local `/disk/scratch` is full, so the image is **built on the user's workstation** with
    `tools/slurm/build_image_local.sh` and rsynced over. Ubuntu 26.04 there may need `SUDO=1` because AppArmor
    restricts user namespaces. Any dependency change means a local rebuild plus an rsync, done by the user.
  - **Job temp space.** Jobs keep temp files in `/dev/shm/grounded-$USER-<job id>`, emptied before and after each
    job. Never use `/tmp`, and never build on Lustre.
  - **Network.** Compute nodes have internet; `fetch_weights.sbatch` is the only job that downloads.
  - **Start from the working scripts.** Copy the patterns in `tools/slurm/` (which came from `../Tencent_Project/scripts/slurm/`)
    and do not re-generalize them. Earlier attempts to "make them portable" broke the build.

## Depth Pro 2 facts (checked 2026-11-28 from the repo; re-verify before relying on them)

- **Where it is.** Repo https://github.com/apple-aiml-research/ml-depth-pro-2 (not `apple/…`), latest commit
  `aa389cbb0b74341664ed663a0966c859905cd6c0`, with no tags. Paper arXiv 2611.26603. Hugging Face: `apple/DepthPro2`.
- **Licences.**
  - Code: Apple's own permissive licence, which requires keeping the notice.
  - **Weights: "Apple Machine Learning Research Model License", research-only and non-commercial.** Derivatives
    stay research-only. Redistribution must include the agreement and the attribution line.
  - Using it for this course/research project fits that licence. Weights must never enter the repo, `web/assets/`
    or the handoff. Add a row to `THIRD_PARTY.md` saying this, and confirm the licence with the user before adopting it.
- **Weights.** Direct CDN downloads; they are not fetched through `huggingface_hub` the way SAM 2 and MoGe are.
  `precache_weights.py` needs a plain HTTPS download path into `$ASSETS`, with size or hash checks.
  - S (97 MB): `https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-s-bgcc6f8bg3.pt`
  - B (386 MB): `https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-b-xb7m9egktw.pt`
  - L (1.3 GB): `https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-l-tegstu7fim.pt`
  - H+ (3.5 GB, the default): `https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-h-eivtm5w7m5.pt`
  - FOV estimator (94 MB, needed by all sizes): `https://ml-site.cdn-apple.com/models/depth-pro-2/depthpro2-fov-ew55zg4kq7.pt`
  - The README does not say where the CLI caches these. Find out from the code, and point it at `$ASSETS`.
- **Install.** The README uses `uv run depth-pro-2 …`. **Not yet checked:** `pyproject.toml` (Python and torch
  pins), whether `pip install git+…@aa389cb` works, and whether it accepts the image's torch 2.15.0 / Python 3.12.
  Check these first; a pin conflict decides how it enters the image.
- **API** (import `depth_pro_2`):
  ```python
  model, transform = create_model_and_transforms("depthpro2-h")   # precision=torch.float16/float32; bf16 autocast on GPU by default
  out = model.infer(transform(rgb_uint8_hwc), f_px=None)           # f_px None -> FOV estimator predicts focal length
  out["depth"]          # metres, (H, W); sky is infinite or kilometres: clip it
  out["focallength_px"] # pixels of the frames you passed; one value for both axes
  for p in model.infer_video(frames): p["depth"]   # 16-frame windows, 4 overlapping; one focal for the clip (median over the first window)
  ```
  It runs at full input resolution: do not resize, or scale `f_px` if you must. It outputs no normals, mask or
  confidence. Runtime and memory figures are not in the README; see `demo/README.md` and the paper.

## Task (Phase 2 of the plan): does Depth Pro 2 calibrate backgrounds better than MoGe-2?

1. **Environment.** Add Depth Pro 2 to the image: a pinned line in `requirements-calibration.txt` or its own
   optional file listed in `grounded-ml.def`, plus `%test` imports. Add the CDN download to `precache_weights.py` and
   `fetch_weights.sbatch` (a `DEPTHPRO2_SIZES` env, default `l`, with `h` optional). The user then rebuilds locally,
   rsyncs and reruns `fetch_weights`. Write the exact commands for them.
2. **Backend.** Add `--depth-backend {moge,depthpro2}` to `calibrate_background.py`. Write `run_depthpro2(rgb, …)`
   returning the same dict as `run_moge`:
   - `points`: unproject the depth with K = (f_px, f_px, W/2, H/2) in OpenCV camera coordinates;
   - `mask`: finite depth below a far cap such as 200 m, which drops the sky;
   - `intrinsics`: normalised like MoGe's;
   - `normal`: compute it from the point map (cross product of the image-space gradients). Without it, the
     `elif "normal" in moge` branch falls back to treating the whole lower image as ground candidates, which
     is weaker and would make the comparison unfair to Depth Pro 2.

   Everything downstream (plane, camera, depth layer, start position) then runs unchanged. Cache to
   `depthpro2.npz` next to `moge.npz`. Unit-test the unprojection and the dict shape with a stub, without weights.
3. **Comparison job.** Add `tools/slurm/depth.sbatch`, a GPU job modelled on `segment.sbatch`, and a `depth`
   subcommand in `submit.py`. It runs both backends on one background and writes `artifacts/cluster/depth/<id>/`.
   Report, per backend:
   - focal length / fov, camera height, pitch, roll, ground inlier count and median ground error;
   - **stability:** the same values from about 10 individual frames spread through the clip, plus Depth Pro 2
     `infer_video` on a window. A static camera should give near-constant numbers.

   Background videos are not in git; the user rsyncs them into `scenes/inputs/` on the cluster.
   Start with autumn park, then two or three VIRAT clips, using the VIRAT homography as a sanity check.
4. **Decision gate.** Adopt Depth Pro 2 as an alternative backend only if it is clearly more stable or more accurate.
   Otherwise record the result in `docs/VALIDATION.md` and stop. If it is adopted, fit one scale factor to the
   calibrated ground plane rather than trusting raw metres, and keep sky and far values clipped.

## Later phases (only after the gate)

- **Phase 3, background-actor occluder depth.**
  - SAM 2 masks of people and animals in the background clip (`segment_sam2.py`, already validated).
  - Per actor and frame, a robust depth: the Depth Pro 2 median over the eroded mask, or the depth at the mask's
    ground-contact point through the calibrated plane. Compare both.
  - Write the existing actor-depth stream format: lossless WebM, with the same near/far encoding as `build_examples.py`.
  - Keep the performer-style "occlusion off" default for uncertain scenes.
- **Phase 4 (optional), suggesting `--height`.** Mask pixel height × depth at contact ÷ focal_px on the foreground
  clip, taking the median over frames. It is only a suggestion; the user overrides it.

## Rules that still apply

- The app stays a 2.5D billboard compositor: no foreground depth in the renderer, shadows from the current alpha,
  static cameras only. Depth and contact are approximations; do not claim reconstruction.
- Code stays `UNLICENSED`. Keep `bun.lock` out of commits, and keep machine-specific paths out of source.
  `/disk/scratch` and `/dev/shm` in `tools/slurm/` are deliberate cluster conventions.
- Report measured numbers separately from assumptions. Update `HANDOFF.md`, `docs/USAGE.md`, `docs/CLUSTER.md`,
  `THIRD_PARTY.md` and `docs/VALIDATION.md` with what lands.
