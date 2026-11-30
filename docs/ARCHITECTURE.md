# Architecture

Grounded separates a dependency-free interactive browser app from optional offline preparation. Prepared videos and manifests are bundled, so playback does not require Python, a model server, external APIs, or the original dataset.

## Runtime path

```mermaid
flowchart LR
  Manifest[Scene manifest] --> State[App state and calibration]
  RGB[Background and object video] --> Decode[Native video decoders]
  Aux[Mask and actor-depth video] --> Decode
  Decode --> Sync[Shared playback clock and frame metadata]
  Input[WASD input] --> State
  Sync --> GPU[WebGL2 compositor]
  State --> GPU
  GPU --> Canvas[720p or larger canvas]
  Canvas --> Export[PNG and diagnostics]
```

`web/app.js` owns scene state, controls, example selection, keyboard input, the animation loop, and diagnostics. It loads and validates candidate bundles before replacing the active pair. UI selection is reflected in the URL. `court-dog` is a compatibility ID for Enclosure visitor.

`web/media.js` wraps muted native video elements. The background is the playback clock; object/mask/depth streams are synchronized to it, with small rate corrections and larger seek corrections. `requestVideoFrameCallback` metadata helps associate rendered alpha/anchors with presented frames. Playback uses the shorter main-source duration; looping and seeks operate on the pair and auxiliary videos together.

`web/core.js` supplies defaults/schema checks, projection math, anchor interpolation, normalized time-based WASD movement, deterministic trajectories and bounded frame metrics. Movement speed is independent of display FPS; diagonal input is normalized. The near-camera bound avoids invalid projection, not a collision simulation.

## Geometry and compositing

The camera is at `(0, height, distance)`, looking at `(0, 0, targetZ)`. An optional `roll` rotates screen offsets about the image centre before rays are built (identically in `core.js` and the shader); optical depth is unchanged, so depth layers stay valid. Ground is `y=0`; the movable object position is `[x,z]`. Height, speed, depth and shadow settings share consistent scene units.

`web/renderer.js` draws a fullscreen quad. Each fragment forms a camera ray and intersects the object's upright billboard plane. World coordinates map into source UV using source aspect ratio, physical height, reference foreground height and the current contact anchor. This keeps the source animation intact while perspective scale changes with ground position.

Foreground opacity comes from chroma key, a synchronized mask video, or decoder-preserved embedded alpha. The compositor handles despill, exposure/warmth adjustment, linear-light alpha math, and calibrated depth visibility. The baseline view uses basic sRGB alpha blending with the same placement/extraction; it is a comparison tool, not an independent course baseline.

Textures are reused and uploaded when source frames change. Paused unchanged compositions avoid repeated draws. Reports distinguish browser frame intervals, CPU submission and optional GPU timer queries; asynchronous decoding and display scanout prevent treating CPU submit time as full latency.

## Animated shadows

The current foreground silhouette is projected onto the ground, rather than using a fixed ellipse. For a source point at height `h`, the ground offset is `shadow.direction * h`; the fragment shader inverts that mapping to sample the live alpha. The direction's Z component must be nonzero for the billboard projection.

Multiple nearby samples soften the cast shadow with increasing height. A tighter lower-mask term darkens contact; samples farther above the ground receive less weight. A lifted foot loses contact darkening, and empty alpha leaves no shadow. Background actor depth can occlude shadow fragments. The strength slider controls both components.

The silhouette shadow is a camera-view approximation. The optional volume shadow and relighting (below) are estimates from a single view; neither casts onto arbitrary surfaces.

## Relighting (optional)

Scenes built by `tools/build_scene.py` carry a `lighting` block, a subject geometry video and a ground light map. `tools/relight_prep.py` derives them offline. Depth Pro 2 on the object frames gives normals and front depth, and the mask's distance transform gives a thickness guess. Order-1 spherical-harmonic fits give the subject's source light and the background's key light; the key falls back to the bundled default direction when the background normals cannot fix it. Lit vs shaded ground pixels give the key/ambient colour and a top-down visibility map.

In the shader the subject is harmonised (exposure, warmth, contrast, saturation), its source light partly divided out, and it is relit with `ambient + key × n·L × visibility`. Visibility comes from the ground map, sampled where each body point's light ray meets the ground, and optionally from self-shadow rays through the subject's volume. Contact occlusion and an edge light wrap follow. The baseline and alpha views are unaffected.

Two shadow modes share the current-frame mask. The **silhouette** shadow projects the camera-view outline along `shadow.direction`; it is cheap but wrong for side light. The **volume** shadow marches four rays in a small cone from each ground point toward the key light, through the mask extruded between the front surface and front − thickness. It needs the geometry stream and costs up to 4 × `steps` mask + geometry lookups for ground pixels whose ray enters the subject's bounding box; most ground pixels exit after a box test. With an estimated light, the silhouette direction is clamped to the app's range (elevation at least 14°, |z| at least 0.08) and the preprocessing report warns when the light is more than 60° off the view axis.

All of this is a single-view approximation: monocular normals, one background frame and a guessed back side. It is not 3D relighting.

## Prepared media

`web/assets/examples/catalog.json` lists five presets. Scene manifests resolve media paths relative to their own location and share videos under `media/` to avoid duplication. Static polygon layers can substitute for supplied depth. The uncertain performer case starts with occlusion disabled deliberately.

Real examples use original DAVIS frames and **supplied manual masks**. `tools/build_examples.py` normalizes foreground translation around a support anchor while using a fixed scale to retain pose/height changes. It registers backgrounds approximately and supplies an actor-depth proxy. The retired tennis clip exceeded the registration model; it is not in the active library.

`tools/prepare.py` supports chroma, optical-flow-seeded GrabCut, and external masks. Backward flow warps prior alpha; confidence/agreement checks limit ghosting. Cuts reset temporal state. Preparation records source hashes, timings, cut locations and anchor tracks, and retains only a few decoded frames at once. It requires constant-frame-rate object input.

`web/demo.js` generates the illustrated diagnostic scene and toy animation. `web/webm.js` packages timestamped encoder output for deterministic demo clips. These assets and their known depth are distinct from RGB-estimated geometry.

## Build, tests and distribution

- `server.mjs` serves only `web/`, supports video byte ranges, and binds localhost by default.
- `npm run build` copies the static app plus notices into `dist/`. Relative runtime URLs support a repository subpath such as GitHub Pages.
- Browser test helpers use Playwright's installed Chromium by default, with an explicit `CHROMIUM_PATH` override. There is no host-path fallback.
- `distribution.json` defines source ZIP inclusions and private/cache exclusions. The standard-library Python exporter rejects symlinks/private-looking files in included trees; the verifier checks each payload hash.
- Tests write ignored `artifacts/`. Selected dated evidence is committed in `docs/validation/`; obsolete evidence is archived under `docs/history/`.

See [HANDOFF.md](../HANDOFF.md) for priorities and [USAGE.md](USAGE.md) for scene fields and preparation commands.
