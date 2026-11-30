# Changelog

## Unreleased — own static backgrounds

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
