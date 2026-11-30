# Project handoff

Current implementation: **25 November 2026**. Start the bundled app with `npm start`; no external service or model is needed. Read this file before the historical plan.

## What is ready

- Five selectable, looping video pairs, including four prepared real-footage compositions and the procedural garden robot.
- Browser WebGL2 rendering at 1280×720, native video decode, WASD ground translation and perspective scale.
- Chroma key, supplied-mask and embedded-alpha paths; matching mask and object timestamps; background actor-depth and static polygon occlusion.
- Animated mask-projected shadows with darker contact and height-dependent softness. Empty alpha produces no shadow; lifted feet reduce contact. Built-in strength is 0.74.
- Scene calibration/settings, source-file bundles, synchronized seek/loop, matched baseline/alpha/depth views, PNG/manifest/timing export.
- Optional offline OpenCV preparation with chroma/GrabCut/external-mask input, backward flow refinement, cut resets, support-anchor tracks and metadata.
- Optional model tools, not needed by the app: SAM 2 mask generation (`tools/segment_sam2.py`) with a mask-vs-reference scorer (`tools/compare_masks.py`), Depth Pro 2 calibration of your own static backgrounds (`tools/calibrate_background.py`, the default since 2026-11-30; MoGe-2 remains available with `--depth-backend moge`, compared by `tools/compare_depth_backends.py`), and Slurm/Apptainer jobs for running them on a GPU cluster (`tools/slurm/`, [CLUSTER.md](docs/CLUSTER.md)).
- Tests, GitHub Actions CI, static build, explicit-allowlist handoff ZIP and checksum verification.

## Owner decisions and recent fixes

1. **Original code stays unlicensed.** This is a collaborator handoff, not an open-source license grant. Do not add MIT/Apache/etc. without a new owner instruction.
2. Real footage and derived previews retain **CC BY-NC 4.0**. Keep credits and upstream notices. No model weights or course footage are bundled.
3. Foreground animation must stay visible without WASD. Do not replace articulated motion with translation-only animation.
4. The old tennis camera panned too far for the static-camera model. The `court-dog` ID now opens **Enclosure visitor**, using the steadier registered elephant background. Preserve the old ID for existing URLs. Retired tennis media has been removed.
5. A fixed faint ellipse was insufficient. Shadows now derive from the current mask, key or alpha; keep the pose/contact regression checks.
6. The performer preset starts with uncertain depth occlusion disabled, placing it in front. This is deliberate, not a missing asset.

## Entry points

| Need | File |
| --- | --- |
| App state, input, UI and loading | `web/app.js` |
| GLSL compositor, shadow projection, uploads and GPU timing | `web/renderer.js` |
| Camera math, defaults, schema validation, movement and metrics | `web/core.js` |
| Decode, seek, frame metadata and synchronization | `web/media.js` |
| Example catalog and prepared scene manifests | `web/assets/examples/` |
| Procedural animation and WebM encoding | `web/demo.js`, `web/webm.js` |
| Foreground preparation | `tools/prepare.py` |
| SAM 2 masks, mask scoring, cluster jobs | `tools/segment_sam2.py`, `tools/compare_masks.py`, `tools/slurm/` |
| Own static backgrounds (Depth Pro 2 default; MoGe-2 optional) | `tools/calibrate_background.py` |
| Own foreground + background → scene (SAM 2, Depth Pro 2, prepare, relight prep); cluster `submit.py scene` | `tools/build_scene.py`, `tools/slurm/scene.sbatch` |
| MoGe-2 vs Depth Pro 2 calibration comparison | `tools/compare_depth_backends.py`, `tools/slurm/depth.sbatch`, `submit.py depth` |
| Optional source download / real-case rebuild | `tools/fetch_real_media.py`, `tools/build_examples.py` |
| Test and report map | `docs/VALIDATION.md` |
| Shipping/export policy | `distribution.json`, `tools/package_handoff.py` |

## Known limits

- Static calibrated camera model; no general camera-pose/depth inference. Even registered real clips retain some parallax. The replacement enclosure's sampled residual view shift is below 9 pixels at 720p, not zero.
- Single-view upright billboard. Body contact, disocclusion and shadows are approximations. Own-footage scenes get approximate relighting (monocular normals, SH-fitted key light, ground light map) and an optional volume shadow whose back side is guessed from the mask; this is not 3D relighting.
- Supplied annotations provide the real-demo masks. GrabCut is a baseline for simpler footage, not an automatic production matting system.
- Short loops can cut. Harmonisation is a statistics match; the key light estimate falls back to a default direction when the background lacks varied surfaces. A source shadow is not reconstructed automatically.
- The in-app baseline shares segmentation and placement; it is not an approved independent course comparison.
- Headless software rendering measured roughly 5–6 display FPS here. That is below the 30 FPS strong target on this software renderer. No course-GPU result or input-to-photon measurement exists.

## Next priorities

1. Obtain representative course inputs, the target GPU, minimum FPS, preprocessing rules and comparison baseline. These are acceptance dependencies, not implemented features.
2. Profile the complete interactive path on real hardware; address measured upload/decode/render bottlenecks while retaining 720p and detail.
3. Improve contact/geometry and camera handling using actual failing footage. Add a held-out visual regression when replacing scenes or changing masks/depth.
4. SAM 2 masks are validated on the cluster ([VALIDATION.md](docs/VALIDATION.md)): IoU 0.95–0.96 against the DAVIS manual masks, and the user preferred the SAM 2 scenes. Depth Pro 2 (Phase 2 of the [brief](docs/DEPTH_PRO_2_BRIEF.md)): after the cluster comparison the owner judged Depth Pro 2 better and made it the default calibration backend on 2026-11-30; MoGe-2 stays selectable. Occluder depth for background actors (Phase 3) follows the gate. Do not claim the GrabCut path handles everything.
5. Relighting and the volume shadow (`tools/relight_prep.py`, `web/renderer.js`) are validated on a synthetic sphere (VALIDATION.md); check them on real own-footage scenes from `submit.py scene` and tune the defaults (strength, de-light, thickness).

See [architecture](docs/ARCHITECTURE.md), [detailed usage](docs/USAGE.md), [validation](docs/VALIDATION.md), and the [agent starter brief](docs/AGENT_HANDOFF.md). The original [spec.pdf](spec.pdf) and archived notes in `docs/history/` supply background; `HANDOFF.md` and current code describe the shipped state.
