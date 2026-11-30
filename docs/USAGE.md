# Detailed usage

Commands below run from the repository root. See [README](../README.md) for quick start and [HANDOFF](../HANDOFF.md) for current status.

An interactive video compositor built from the requirements in [spec.pdf](../spec.pdf). It plays one background video and one object video while WASD translates the extracted object on a calibrated ground plane.

The repository includes a runnable browser application, four real-footage video pairs, an animated illustrated pair with known occluder geometry, an offline foreground-preparation tool, automated checks, and reproducible browser evaluations. No course clips were provided. Course quality/performance acceptance and the optional harder-scene and relighting work remain unverified or deferred; see [PROJECT_STATUS.md](../PROJECT_STATUS.md).

## Run

Requires Node.js 20 or newer and a current browser with WebGL2. Runtime has **no npm dependencies**, no API keys, and no model downloads.

```sh
npm start
```

Open **http://localhost:4173**. **Courtyard companion**, a real-video composition, loads automatically. Choose another pair from the thumbnail library above the viewer. Built-in examples loop by default, and their subjects animate while standing at a fixed WASD position. Click the image or a blank area and use:

| Control | Action |
| --- | --- |
| W / S | Move away from / toward the camera on the ground |
| A / D | Move sideways |
| R | Restore the scene's starting position |
| Space | Play / pause the two videos |
| Timeline | Seek both videos and auxiliary video streams |
| Run trajectory | Replay a fixed eight-second movement sequence |
| Benchmark | Collect eight seconds of timing samples |

Use `http://localhost:4173/?example=garden` for the encoded garden robot, or `?procedural` for its live generated-canvas diagnostic. The toy waves, steps, blinks, and moves its antenna. **Reset demo** switches to the procedural garden. **Make video pair** generates and downloads encoded synthetic source videos plus a manifest, then loads them. VP8 WebCodecs encoding uses explicit frame timestamps; browsers without it use MediaRecorder, whose output can be variable frame rate.

**Save frame** exports a PNG at the configured output resolution. **Save scene** exports calibration, extraction settings, placement, and referenced asset names. **Export report** saves timing scope, distributions, decoder counters, and hardware/browser details. No files are uploaded.

## Included video pairs

| Example | Destination video | Foreground animation |
| --- | --- | --- |
| Courtyard companion | Stone courtyard with a spinning performer | Walking retriever, head and leg motion |
| Enclosure visitor | Steadier elephant enclosure view, replacing the panning tennis clip | Walking retriever |
| Safari crossing | Elephant enclosure with dust, rocks and foliage | Walking camel, leg and neck motion |
| An unexpected stage | Detailed outdoor camel enclosure | Articulated breakdance: spin, balance and fabric motion |
| Garden robot | Illustrated garden and foreground post | Procedural wave, alternating steps, blink and antenna motion |

The real clips use **1080p DAVIS source frames**, prepared at **1280×720 output**, with separate animated RGB/mask videos, background videos and moving-actor depth layers. The dataset provides the manually annotated masks. Original frame order is encoded at 24 FPS, with 60–90 frames of source-object animation; loops are short and may have a visible endpoint cut. Pair selection is preserved in the URL for sharing/reloading.

The footage is credited under **CC BY-NC 4.0**. See the app's **Footage & credits** link and [THIRD_PARTY.md](../THIRD_PARTY.md). Destination frames undergo approximate background-feature registration and a common crop; camera parallax can remain. The moving-actor depth is an annotation-based approximation, not a complete scene depth estimate. The former Courtside visitor example is now Enclosure visitor, using the steadier enclosure background; its existing example URL remains valid. The performer preset places the subject in front and starts with approximate occlusion disabled. These are prepared compositing examples, not a claim of automatic arbitrary-video reconstruction.

## Use your own footage

1. Load a background video and an object video. Use browser-supported MP4/H.264 or WebM/VP8/VP9. The background's aspect ratio is preserved and output short side is at least 720.
2. For a green/blue-screen object, select **Chroma key**, pick the screen color, and tune tolerance and edge softness in **Alpha** view. For other footage, prepare a mask below. Embedded alpha is usable only when the browser's video decoder preserves it.
3. Enable **Ground grid** and match camera height, distance and vertical field of view to the background. The static camera points at the ground target. Object height and camera/depth values share scene units.
4. Set the source contact anchor (normalized X/Y) and object height. Prepared scenes include a contact-anchor track; manually changing an anchor clears that track.
5. Supply aligned, calibrated depth or foreground polygons for occlusion. Without either, an arbitrary background cannot occlude the object. The demo's post depth comes from its known synthetic geometry.
6. Inspect stationary playback, all movement directions, perspective scale changes, and occlusion transitions. Compare **Composite**, **Baseline**, **Alpha**, and **Depth** views.

The common playback interval ends at the shorter of the two main videos. The object continues animating during interaction. Built-in examples loop by default; custom manifests can disable looping. Arbitrary clip endpoints may have a visible cut. Masks follow object timestamps; depth follows background timestamps. Auxiliary video durations and mask dimensions are checked before a scene is activated. Original audio is muted.

## Offline preparation

Python 3.10+ is optional; it is needed only for preparing footage and running preparation tests. Install the pinned public dependencies:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Prepare a green-screen pair:

```sh
python tools/prepare.py \
  --background web/assets/demo/background.webm \
  --object web/assets/demo/object.webm \
  --method chroma --key-color '#0dcc2e' \
  --output scenes/garden
```

Prepare a non-keyed object with a first-frame bounding box in **source pixels**:

```sh
python tools/prepare.py \
  --background background.mp4 --object object.mp4 \
  --method grabcut --roi 120 40 300 500 \
  --output scenes/selected-object
```

The ROI must contain the object and leave known background outside it. OpenCV GrabCut is initialized from that selection; subsequent frames use optical-flow-warped mask seeds. This baseline works best with a separable object and moderate motion. It is not a replacement for a strong learned video segmentation model on difficult footage.

To generate a mask with SAM 2 (optional; `requirements-segmentation.txt`, GPU recommended, cluster flow in [CLUSTER.md](CLUSTER.md)), prompt one frame with a box and/or points in source pixels:

```sh
python tools/segment_sam2.py --object object.mp4 --box 120 40 300 500 [--point 260 300] --output scenes/masks/object-mask.webm
```

SAM 2's video predictor tracks the object through the clip and writes a grayscale VP8 WebM whose size, FPS and frame count match the object. Next to it, `object-mask.json` records the model, the prompt, per-frame mask area, and the frames to review (empty masks and sudden area jumps). The mask is model output: check those frames, and the feet especially, before relying on the contact anchor. `tools/compare_masks.py compare` scores a mask against a reference mask (IoU and contact-anchor drift, with PNG overlays).

To import masks produced by SAM 2 or another external segmentation tool, provide a grayscale video matching the object's dimensions, FPS, and frame count:

```sh
python tools/prepare.py \
  --background background.mp4 --object object.mp4 \
  --method mask --mask supplied-mask.webm \
  --depth aligned-depth.png --depth-near 1 --depth-far 30 \
  --output scenes/prepared
```

White is foreground; black is background; intermediate mask values are alpha. The tool applies backward optical-flow temporal refinement, rejects large disagreements to limit ghosting, resets at detected cuts, and writes a contact-anchor track and a fixed reference height. It does not infer the object's physical support point: inspect the bottom-support contact heuristic, especially with flying limbs, shadows, or partial occlusions. Use `--temporal 0` to preserve supplied alpha without refinement, and `--anchor-smoothing 0` to disable anchor smoothing.

Preparation keeps only a few frames in memory. It records source hashes, dependency versions, settings, frame counts, cut timestamps, missing masks, and elapsed time in `scene.json`. Existing nonempty output directories are rejected. Input videos are copied without transcoding; their codec must be browser-compatible.

Preparation currently requires constant-frame-rate input. Normalize variable-frame-rate footage first with an FFmpeg installation, for example:

```sh
ffmpeg -i input.mp4 -vf fps=30 -c:v libvpx-vp9 -b:v 5M -an normalized.webm
```

Use the same timing/resampling for an object and any existing mask. A file with unreliable timestamps is rejected rather than silently aligning masks to the wrong frames.

In the app, choose **Load scene bundle** and select `scene.json` **and every referenced media file together**. Each asset must have a distinct file name. Paths are resolved against those selected local files. Files in `scenes/` are not exposed by the development server.

## Scene format

`web/assets/demo/scene.json` is a complete example. Omitted fields use defaults in `web/core.js`. The important conventions are:

- `camera`: `height`, `distance`, `targetZ`, vertical `fov` in degrees. Position is `(0, height, distance)`, looking at `(0, 0, targetZ)`. Optional `roll` (degrees, default 0, range ±45) rotates the camera about its optical axis; positive roll raises the camera's right side, so level ground lines descend toward image right. Optional `pitch` (degrees below the horizon, range -45 to 89; negative looks up) replaces the look-at pitch, so cameras level with or tilted above the horizon can be described; `targetZ` then no longer affects the view. Both are set in the manifest only.
- `object.position`: `[x, z]` on ground `y=0`. `height` is physical foreground height; `referenceHeight` is its fraction of the full source frame. The source frame aspect ratio is preserved.
- `object.anchor`: `[u,v]` in the full source frame. `anchors`: sorted `[seconds,u,v]` samples; interpolation uses the object video's presented timestamp.
- `extraction`: `chroma`, `mask`, or `alpha`. `media` references `background`, `object`, and optionally `mask`, `depth`, `geometry` and `groundLight`.
- `occlusion`: `near`, `far` and `softness` in **camera-space axial-depth units**. A depth pixel `d` in `[0,1]` represents `near + d * (far - near)`. It is not ray distance or inverse depth. Use matching camera units; monocular predictions require calibration.
- `layers`: optional static occluders, each `{ "depth": 6.5, "polygon": [[0.6,0.2],[0.65,0.2],[0.65,0.8],[0.6,0.8]] }`. Vertices are normalized background coordinates; nearer polygons win overlaps. A supplied depth asset takes precedence over polygons.
- `output`: dimensions with a short side of at least 720. `playback.loop` controls explicit replay at the common endpoint.

Rendering uses camera rays to intersect the upright billboard and the ground plane. This preserves a world-space contact point and perspective scale. Occlusion compares calibrated scene depth against the billboard depth per pixel. Composition uses linear-light, premultiplied-alpha math, chroma despill, optional exposure correction, and an animated ground shadow projected from the current foreground silhouette.

Shadows follow the current mask, chroma key or embedded alpha every frame. The renderer projects that silhouette onto the ground, uses a darker contact term from the lower-body mask, and softens the cast shadow with distance from contact. Built-in presets start at strength 0.74; the **Shadow strength** slider can reduce or disable it. Scene fields `shadow.direction: [x,z]` specify ground offset per unit of height (Z must have magnitude at least 0.05), and `shadow.softness` controls the penumbra. This remains a billboard-based shadow approximation, rather than reconstruction of the subject's 3D geometry.

`shadow.mode` is `silhouette` (default; the projection above) or `volume`. **Volume** needs `media.geometry` (below). It marches rays from each ground point toward the key light through the subject's guessed volume: the live mask, between the front surface and front − thickness. Each step tests the segment's whole depth span, so thin limbs are not skipped. Four rays in a small cone, rotated per pixel, give a penumbra that widens with distance from the occluder. It uses the **current** frame's mask too, so pose changes, lifted feet and empty masks behave as in silhouette mode, and it handles side light, where the camera-view silhouette is the wrong shape. The subject's back is guessed from the mask's width, so the shape is an estimate, not a reconstruction. A scene without geometry falls back to silhouette.

`appearance` also takes `contrast` and `saturation` (default 1). The optional **`lighting`** block (written by `tools/build_scene.py`; absent or `enabled: false` leaves rendering unchanged) relights the subject:

- `key.direction` (unit vector toward the light: x right, y up, z toward the camera) and `key.color`; `ambient` colour. The scene's shading model is `albedo × (ambient + key × max(n·L, 0) × visibility)`, normalised so a subject in full sun keeps its harmonised exposure.
- `source.sh` `[a, bx, by, bz]`: the subject's original lighting (mean 1). `delight` (0–1) divides that much of it out before relighting.
- `groundMap {src, bounds: [x0, z0, x1, z1]}` + `media.groundLight`: a top-down key-light visibility map of the ground (white = lit). A body point at height *h* uses the map at `position + (−L.xz / L.y)·h`, the ground point its own light ray comes from. Walking into tree shade darkens the subject, and only the legs darken behind a low wall. Cast shadows are not added again where the ground is already in shade.
- `media.geometry` with `geometry {depthRange, thicknessRange}`: a luma video, the size and timing of the object video, of 2×2 half-resolution tiles: normal.x, normal.y, front depth and thickness (depth and thickness in source-frame-height units). `thickness.factor` scales the thickness at run time.
- `strength`, `wrap` (background light bleeding over the silhouette edge), `contactAO`, `selfShadow` (rays toward the key light through the same volume) and `steps` (ray-march segments, 4–48).

The **Lighting** panel edits these. Changing the key azimuth/elevation also sets `shadow.direction`, with the silhouette guards: elevation at least 14°, |z| at least 0.08.

**Baseline** is a public-component reference built from the same segmentation/key, placement, and depth, with basic sRGB alpha blending and no appearance/shadow improvements. It is clearly labeled as an in-app reference; it is not an independently selected or approved course baseline.

## Verify and reproduce

Core and server tests need only Node:

```sh
npm test
```

Preparation tests after installing Python dependencies:

```sh
python -m unittest discover -s tests -p 'test_*.py'
```

Browser tests and demo regeneration use the pinned Playwright development dependency:

```sh
npm ci
npx playwright install --with-deps chromium
npm run test:browser
# Optional: replace the included deterministic fixtures
npm run generate:demo
```

`CHROMIUM_PATH` can select a compatible existing browser. Browser tests intentionally use SwiftShader software WebGL for repeatability; their FPS is not a hardware-GPU result. The app itself requests the browser's high-performance GPU. Browser tests write screenshots, a rendered frame, and a JSON report under `artifacts/`. If `scenes/garden/` exists, the suite also loads that prepared mask bundle. Set `PREPARED_SCENE=scenes/garden-stable` to test another prepared directory.

To run a stationary-contact diagnostic after preparing the generated pair (the archived 22 November report used the earlier animation, so its numeric result is not a baseline for the updated stepping toy):

```sh
python tools/report_preparation.py scenes/garden/scene.json \
  --reference 0.5 0.91796875 --output artifacts/reports/preparation-report.json
```

The reference is the known fixed support point in the generated source, not an estimated contact label for arbitrary footage.

The suite checks projection/unprojection, perspective scale, frame-rate-independent and normalized movement, deterministic trajectories, timestamp/anchor interpolation, input validation, HTTP ranges and file boundaries, chroma/GrabCut extraction, backward-flow direction, ghost rejection, GPU depth ordering, mask transparency, linear-light blending, actual video decoding/synchronization, seeking, file-bundle loading, error recovery, PNG export, benchmark reporting, and mobile overflow. The Python checks also decode every real subject and verify matching RGB/mask dimensions, timestamps, and visible changes in pose.

Run the example-library browser checks separately:

```sh
npm run test:library
npm run test:shadows
```

The shadow check compares two poses at the same position, checks stronger ground darkening, and verifies that an empty mask casts no shadow. `tools/check_camera.py` measures residual background camera motion; `docs/validation/camera-stability.json` records the replacement clip.

The library checks cover all five selections, the default real pair, foreground animation without WASD, mask synchronization, looping settings, URL reloads, credits, and narrow-screen gallery use. Results are written to `artifacts/reports/examples-validation.json` and `artifacts/examples/`.

## Use your own static background

`tools/calibrate_background.py` turns a **static-camera** background video into a local scene paired with a bundled subject (dog, camel or performer):

```sh
python -m pip install -r requirements-depthpro2.txt    # optional: torch + Depth Pro 2 (the default backend)
HF_HOME=<weights dir> python tools/slurm/precache_weights.py --depthpro2 l   # research-only weights
# or: pip install -r requirements-calibration.txt and add --depth-backend moge (MoGe-2)
python tools/calibrate_background.py path/to/background.mp4 --id my-park --title "My park" --subject dog --start 20
npm start   # then open http://localhost:4173/?example=my-park
```

It takes a temporal median of sampled frames (removing passers-by), runs Depth Pro 2 (or MoGe-2 with `--depth-backend moge`) for a metric point map and intrinsics, selects the ground automatically (dominant upward normal in the lower image, or `--ground-polygon`), and fits a RANSAC plane. That gives the camera height, pitch (including cameras tilted above the horizon), roll and field of view. Geometry standing more than `--occluder-min-height` above the plane becomes a still depth layer; ground and sky never occlude. The start position is a ground point near the lower centre with no raised geometry directly above it. Output goes to the git-ignored `web/assets/local-scenes/` (excluded from builds and the handoff) and appears in the gallery as **LOCAL FOOTAGE**; intermediate median frames and depth-model output are cached under `scenes/calibration/` (`--force` recomputes).

Limits: monocular scale is approximate (subject size can be off by roughly 10–20%), the depth layer is still (moving people and cars are not occluders), the camera must not move, and the printed *median ground disagreement* compares the plane with the depth model's own points, not ground truth.

**Depth Pro 2 backend (default).** `--depth-backend depthpro2 [--depthpro2-size s|b|l|h]` (the default) uses Apple's Depth Pro 2 instead of MoGe-2 (`--depth-backend moge`) (`requirements-depthpro2.txt`). Its metric depth is unprojected with its estimated focal length, sky and anything beyond 200 m are masked, and normals come from the point map, so the same ground selection, plane fit and scene products follow. Its output is cached as `depthpro2-<size>.npz` beside `moge.npz`. Use a different `--id` to keep a MoGe-2 scene of the same clip. Depth Pro 2 weights are research-only and download from Apple's CDN (`tools/slurm/precache_weights.py --sam2 --depthpro2 l`; see THIRD_PARTY.md). Depth Pro 2 became the default on 2026-11-30 after the comparison in [VALIDATION.md](VALIDATION.md). `tools/compare_depth_backends.py` runs both backends on the median frame, single frames and a video window, and reports calibration stability ([CLUSTER.md](CLUSTER.md)).

## Use your own foreground and background

`tools/build_scene.py` builds a scene from **your** foreground video and **your** static-camera background: SAM 2 mask
from a box/point prompt, Depth Pro 2 background calibration, `prepare.py` anchor track and relight preprocessing.

```sh
python tools/build_scene.py all --id my-dog --object fg.mp4 --background bg.mp4 \
    --box 410 120 260 520 --height 0.6 --title "My dog" --checkpoint facebook/sam2.1-hiera-small --depthpro2-size s
python tools/build_scene.py install scenes/build/my-dog/bundle/my-dog
```

Prompt coordinates are source-video pixels on frame `--prompt-frame` (counted from `--object-start`). The stages
`segment`, `calibrate` and `assemble` can be run one at a time; on a GPU cluster `submit.py scene` runs them as Slurm
jobs ([CLUSTER.md](CLUSTER.md)). Work files go to `scenes/build/<id>/` (git-ignored); `install` copies the bundle into
the git-ignored `web/assets/local-scenes/`. Needs `requirements-segmentation.txt` and `requirements-depthpro2.txt`.

## Rebuild the real examples

The prepared videos are bundled, so running the app needs no dataset download or Python packages. To regenerate them from their credited original sources:

```sh
python -m pip install -r requirements-media.txt
python tools/fetch_real_media.py
python tools/build_examples.py
npm run capture:examples
```

The fetcher uses checked HTTP ZIP byte ranges to retrieve only the selected sequences and their masks, not the full multi-gigabyte dataset. Original frames stay under ignored `scenes/real-sources/`. `build_examples.py --force` rebuilds cached foreground videos; `--manifests-only` updates preset placement/settings from existing preparation metadata without re-encoding. Keep `DAVIS-README.md`, `DAVIS-SOURCES.md`, and the credits page with redistributed prepared assets. The gallery thumbnails are captured from actual app composites.

## Timing and remaining work

Reports distinguish display frame intervals, CPU submission time, optional GPU timer queries, video decoder frame/drop counters, and offline preparation cost. GPU work is asynchronous; CPU submission time alone is not end-to-end latency. Display FPS can exceed the source video frame rate and does not imply new video detail at each refresh. Browser scanout and input-to-photon latency are not measured.

There is no claim of meeting the unknown course minimum on its unspecified GPU. Camera-pose tracking, general scene-depth estimation, full 3D object reconstruction, and directional relighting/RGB-derived G-buffers are not implemented. These remain extensions after the required task has passed with actual course assets.

Third-party components and data provenance are listed in [THIRD_PARTY.md](../THIRD_PARTY.md).
