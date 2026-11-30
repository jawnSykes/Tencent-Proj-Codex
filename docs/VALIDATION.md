# Validation and evidence

Commands run from the repository root. Runtime needs Node 20+ and a WebGL2 browser; Python and Playwright are only needed for their respective checks. CI uses Node 22 and Python 3.12 on Ubuntu. Local visual checks used Chromium 156 with SwiftShader software WebGL.

## Check map

| Command | What it establishes |
| --- | --- |
| `npm test` | Geometry, movement, anchors/timestamps, manifest constraints, HTTP ranges/boundaries, bundled assets and static distribution behavior |
| `python3 -m unittest discover -s tests -p 'test_*.py'` | Chroma/GrabCut, backward flow, ghost rejection, support anchoring, real RGB/mask timing/pose change, depth alignment and replacement camera drift; also the SAM 2 tool with a stubbed predictor (mask timing, forward/backward tracking, review list, `--resume`, prepare.py acceptance), mask scoring (IoU, anchor drift), the Depth Pro 2 calibration path with a stubbed model (depth unprojection, point-map normals, sky masking, camera recovery from synthetic depth, local/offline checkpoints), the depth comparison's homography check, the Depth Pro 2 weight download (size and SHA-256 checks), and the cluster launcher's estimates/dry run. No model weights needed |
| `npm run test:browser` | GPU pixel math, WASD, seek/loop recovery, bundle/error handling, PNG export, benchmark reporting and responsive layout |
| `npm run test:library` | All five presets, fixed-position foreground animation, mask sync, URL reloads, credits and mobile gallery |
| `npm run test:shadows` | Pose-driven cast shape, dark contact, lifted-contact fading, empty-alpha behavior and no GL errors |
| `node tests/distribution-browser.mjs` | The built app boots and decodes real video under a GitHub Pages-style subpath |
| `npm run build` | Static site production with notices |
| `npm run handoff` / `npm run verify:handoff` | Allowlisted export, per-file hashes and exclusion of host/private/cache files |

`npm run test:all:browser` runs the four browser suites sequentially. Install with `npm ci` and `npx playwright install --with-deps chromium`. An explicit `CHROMIUM_PATH` may select an existing compatible browser. No machine-specific browser paths are embedded in source.

Tests write screenshots and fresh reports under ignored `artifacts/`, including `artifacts/reports/`. Clean clones do not need raw `scenes/`. The older optional prepared-garden browser check runs only when that local preparation exists.

## Handoff verification

[The local handoff report](validation/handoff-checks.json) records **13 Node checks, 11 Python checks, all four browser suites, the static build and source-archive verification passing**. The exported copy also passed Node tests before installing dev dependencies, a locked install, a static subpath browser check and local Git staging/ignore checks. Repackaging that extracted copy reproduced the same archive hash. The prepared GitHub workflow has not run remotely; no push or deployment was performed.

## Curated evidence

The following are dated snapshots from local checks, not reference truth for every future code or input change:

- [Shadow validation](validation/shadow-validation.json): visible shadow on the synthetic ground, changed cast pixels between poses, contact darkening of 50 intensity levels when planted versus 0 when raised, no shadow from empty alpha, no GL errors.
- [Replacement-camera validation](validation/camera-stability.json): forward/backward background flow, actor-depth exclusion and RANSAC similarity over sampled frames; maximum estimated view shift about 8.53 pixels at 1280×720. It is residual motion, not a zero-drift claim.
- [SAM 2 validation](validation/sam2-validation.json), 2026-11-28, cluster GPU: SAM 2.1 large prompted with the frame-0 box of the DAVIS manual mask, on dog (60 frames), camel (90) and breakdance-flare (71). Mean IoU 0.960 / 0.958 / 0.948 (worst frame 0.933). Contact-anchor drift median about 2 px. The maxima of 19.9 / 14.9 / 40.7 px are sideways shifts: on breakdance-flare frame 22 the bottom-strip anchor switches between a shoe and a hand at nearly the same height, which is a limit of the contact heuristic, not a mask error. After `prepare.py`, the anchor tracks differ by 1.5–3.4 px on average (max 15 px) and the reference heights by under 1%. No empty or area-jump frames. 41–53 s per clip including model load. The user compared the SAM 2 and manual-mask scenes in the app and judged SAM 2 better; that is a visual judgement, not a metric.
- **Depth Pro 2 vs MoGe-2 calibration: Depth Pro 2 adopted as default (2026-11-30).** Tooling landed on 2026-11-28 (`tools/compare_depth_backends.py`, `submit.py depth`), with no Depth Pro 2 result yet. Measured so far: the refactored fit reproduces the stored MoGe-2 calibrations exactly (autumn park 1.3002 m / -5.883°, VIRAT 040002 8.2026 m / 12.979°); MoGe-2 on two single frames of VIRAT 040002 (CPU) gave height 8.38 ± 0.05 m, pitch 13.02 ± 0.00°, fov 41.98 ± 0.09°, and its median-frame ground matched the rough VIRAT homography up to a 1.36 scale with a 5.7% relative residual. Decision gate: adopt Depth Pro 2 as an alternative backend only if it is clearly more stable or more accurate. First cluster result, autumn park (ICF-Research GPU, Depth Pro 2 L, 2026-11-28). Over 10 frames spread through the clip: MoGe-2 gave height 1.46 ± 0.03 m, pitch -6.09 ± 0.57°, roll -0.01 ± 0.34° and fov 39.70 ± 0.62°. Depth Pro 2 single frames gave 1.37 ± 0.03 m, -6.29 ± 0.57°, 0.41 ± 0.23° and 41.45 ± 2.18°, so its per-frame focal length is about three times noisier and the other values are as stable. On the median frame, MoGe-2 gave 1.30 m and Depth Pro 2 1.58 m: each backend's median-frame height differs from its own single-frame mean by 0.16–0.21 m, in opposite directions. Depth Pro 2's plane-to-points disagreement is lower (0.09–0.13 m vs 0.18–0.21 m), but that measures how flat each backend's own ground is, not accuracy. Its infer_video window (32 consecutive frames) was near-constant, but those frames barely change and the focal length is shared by design, so that row is not a stability result. No ground truth exists for this camera. Peak GPU memory was 9.9 GB for Depth Pro 2 L and 2.4 GB for MoGe-2; after warm-up both took about 0.1 s per frame. The per-frame numbers alone were not clearly better. Decision (owner, 2026-11-30): after the cluster comparison runs the owner judged Depth Pro 2's results better and adopted it as the default backend; MoGe-2 stays selectable with `--depth-backend moge`.
- [Example-library validation](validation/examples-validation.json): five cases advanced foreground frames without changing world position; masks remained synchronized; reload and mobile use passed.

The camera's rejected tennis input showed shifts of hundreds of pixels; it has been removed from the active gallery and source bundle. The compatibility ID `court-dog` now uses the steadier enclosure video.

Older reports in [history/results/](history/results/) correspond to the **22 November** diagnostic configuration. In particular, the original stationary-contact report predates the toy's stronger wave/alternating steps. They are preserved for traceability, not claimed as fresh results for updated footage.

## Performance scope

Browser reports include display frame-interval distributions, CPU draw/upload submission, optional asynchronous GPU queries, source dimensions/times, decoder frame/drop counters and configuration. They do not measure display scanout or input-to-photon latency. Display refresh can exceed source FPS without adding decoded detail.

Local software WebGL measured roughly **5–6 display FPS at 1280×720**, below the 30 FPS strong target on that renderer. It is not a hardware GPU measurement, and the course's actual minimum is unknown. No supplied course clips/GPU/rules/baseline exist here, so no course pass or ranking claim is justified.

## When updating results

Retain the example ID, timestamps, placement, settings, source provenance and device. Compare visual changes at matched states. Use an independently appropriate reference for quality claims; the in-app alpha baseline shares extraction/placement. Update committed evidence deliberately and keep generated CI/test output out of source control. See [HANDOFF.md](../HANDOFF.md) for remaining acceptance work.
