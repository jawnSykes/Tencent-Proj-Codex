# Changelog

## Unreleased — own static backgrounds

- Added `tools/build_scene.py` and `submit.py scene` (`tools/slurm/scene.sbatch`): your own foreground + static background → SAM 2 mask, Depth Pro 2 calibration, prepare.py anchor track and relight preprocessing → a self-contained scene bundle, locally or as a Slurm job graph (segment ∥ calibrate → assemble).
- Added learned scene light for own-footage scenes (`tools/scene_light.py`, `tools/diffusionlight_probe.py`, `requirements-light.txt`, `tools/slurm/diffusionlight.def` + `light.sbatch`): a DiffusionLight HDR environment map gives the key direction and the sun's share of the light (overcast skies get ambient light and only a contact shadow), Intrinsic's diffuse shading drives the ground light map (dark asphalt is no longer read as shade), and CLIP can veto a painted sun. `submit.py scene` now runs calibrate → light → assemble with `--light-models require`; without the models the single-image heuristics remain. The heuristic key fit now falls back to the default light when its directional term is weak or it puts the sun on the horizon. Validation against the background set is pending the cluster run.
- Added `tools/relight_prep.py`: a subject geometry video (normals, front depth and thickness tiles), source and key light estimates, a ground light map, harmonisation defaults and the shadow direction locked to the key light, with range guards.
- Added optional `lighting` (relighting with partial de-light, ground-shade visibility, contact occlusion, light wrap and self-shadowing), `appearance.contrast` / `saturation`, `shadow.mode: volume` (a ray-marched shadow through the subject's guessed volume, still driven by the current mask), and a Lighting panel. Scenes without `lighting` render unchanged.
- Added optional `camera.roll` (degrees, ±45, default 0) to the camera model, applied identically in `core.js` and the shader; existing manifests render unchanged.
- Added optional `camera.pitch` (degrees below the horizon, -45 to 89) that overrides the look-at pitch, so cameras tilted up toward the horizon are representable; absent means the previous behaviour.
- Depth Pro 2 is now the default `calibrate_background.py` backend (owner decision after the cluster comparison, 2026-11-30); `--depth-backend moge` keeps MoGe-2.
- Added `tools/calibrate_background.py` and optional `requirements-calibration.txt`: calibrates a user-supplied static-camera background with MoGe-2 and a RANSAC ground plane (height, pitch, roll, fov, still occluder depth, clear start position) into a local scene.
- Added an optional, git-ignored local scene library (`web/assets/local-scenes/catalog.json`, kind `local`) merged into the gallery when present; excluded from `npm run build` and the handoff export.

## Unreleased — handoff cleanup

- Added human/agent handoff, architecture, validation, contributor and GitHub shipping documentation.
- Preserved the owner's choice to leave original code unlicensed; separated code, dataset and specification notices.
- Added CI, a static build and a checked source/docs/media export with per-file SHA-256 hashes.
- Removed host-specific browser discovery, retired tennis media and bytecode; separated ignored generated reports from curated/historical evidence.

## 2026-11-25 — shadows and stable replacement

- Replaced a fixed light ellipse with current-alpha cast and contact shadows; increased built-in opacity to 0.74.
- Added pose-change, lifted-contact and empty-mask rendering checks.
- Replaced the panning tennis clip with the enclosure background; kept `court-dog` URLs working under Enclosure visitor.
- Added residual camera-motion validation and refreshed previews.

## 2026-11-25 — real video library

- Added four real-footage compositions using DAVIS source frames and supplied masks, plus a five-pair gallery.
- Added visible original foreground pose animation, looping playback, scene URL persistence and credits.
- Strengthened the garden toy's wave and alternating steps.

## 2026-11-22 — initial implementation

- Implemented WebGL2 compositing, synchronized videos, calibrated ground placement, WASD motion, prepared masks/depth, diagnostics and exports.
- Added offline chroma/GrabCut/mask preparation, temporal refinement and anchor tracking.
- Added synthetic videos, unit/browser checks and measured software-renderer diagnostics. Course acceptance remained unverified.
