# Project completion plan

Source: `spec.pdf`, “Interactive Video Compositing: Consistent, Real-Time Insertion of an Object into a Background Video.”

Execution update: see [PROJECT_STATUS.md](PROJECT_STATUS.md) for delivered work, measured validation, design decisions, and acceptance gates that remain open.

The workspace currently contains the specification and no implementation. This plan starts from a new project. Tool and model choices below are recommendations, not requirements imposed by the spec.

## 1. Deliverable and priorities

Build an interactive application that takes exactly one background video and one object video. The object video keeps playing while WASD translates the extracted object along the background scene’s ground plane.

| Priority | Requirement | Completion evidence |
| --- | --- | --- |
| Required, highest priority | Stable object boundaries, scale, ground contact, and occlusion during playback and movement | Repeatable stationary and moving-object evaluations, including difficult boundaries and occlusion transitions |
| Required | Output short side at least 720 pixels; retain object detail relative to a public compositing baseline | Recorded output dimensions and matched baseline comparisons |
| Required | Full interactive path meets the course’s minimum frame rate on its specified GPU | End-to-end measurements on that GPU; 30 FPS is the strong target, not the specified pass threshold |
| Required | Pass the simple scene tier | Demonstration and evaluation on course simple-tier clips |
| Extension | Handle harder scenes and moving cameras | Separate results after the required task passes |
| Bonus | User-controlled main light direction with matching shading and shadows | Demonstration across several light directions |
| Higher bonus | Estimate a G-buffer from RGB video and use it for relighting | RGB-derived geometry/material estimates; engine-provided G-buffers do not qualify |

Collision, physics, re-animation, and path planning are outside the project scope. Preserve the animation present in the object video.

## 2. Resolve evaluation dependencies first

Obtain the following from the course before fixing the performance budget and final evaluation protocol:

- The simple-tier input pair, harder-tier examples, clip lengths, and input resolutions/frame rates.
- The evaluation GPU, minimum acceptable frame rate, and exact timing boundary, including preprocessing rules and whether startup time is assessed.
- The public baseline to compare against, or agreement on a reproducible baseline assembled from public components.
- Availability and permitted use of camera poses, engine depth, normals, and masks for the main task.
- The expected submission format and any restrictions on manual initialization, pretrained models, or dependencies.

Planning assumption: prerecorded videos permit preparation before interaction, and the first milestone uses a static-camera simple scene. Validate both assumptions immediately. Keep preparation costs and interactive costs separately reported; move any required online processing into the measured path if the course requires it. A static-camera prototype does not establish completion if the supplied simple-tier clip has camera motion.

## 3. Proposed implementation

Start with a 2.5D compositor: an animated foreground cutout anchored in a calibrated 3D ground plane, rendered over the background video. This is a practical starting point for the simple tier and avoids making full 3D reconstruction a prerequisite.

Recommended stack: Python and PyTorch for preparation and model inference; a desktop OpenGL viewer with GPU compositing shaders and timestamped video playback. Validate video decoding and GPU texture upload in the first prototype. Keep prepared data independent of the viewer so the runtime can change if profiling warrants it.

### Preparation

1. **Ingest and synchronize videos.** Read dimensions, timestamps, frame rate, duration, and color information. Define playback speed and behavior when clips have different lengths. Preserve temporal alignment between each RGB frame and its mask/depth data.
2. **Extract the object.** Establish a public segmentation-and-alpha-compositing baseline. Use a video segmentation model such as SAM 2 with a documented initialization procedure; refine alpha near boundaries where needed. Retain thin structures, holes, and motion blur. Separate any source-scene shadow from the foreground where feasible so it is not pasted into the destination scene.
3. **Stabilize the extraction.** Track the intended ground-contact anchor and object framing across frames. Remove segmentation and crop jitter while preserving the object’s actual motion and appearance. Use optical-flow correspondence or model memory for temporal refinement, with resets at cuts and safeguards against ghosting.
4. **Calibrate the scene.** Represent the ground plane, camera intrinsics/extrinsics, initial object location, and reference scale. Use supplied camera poses where available. For a static camera, start with documented manual ground-plane calibration if allowed. Absolute metric scale is unnecessary if calibration and motion use consistent scene units.
5. **Prepare occlusion data.** Prefer supplied depth when permitted. Otherwise estimate background depth with a public video-consistent method or temporally align per-frame estimates to the ground-plane geometry. Validate relative depth against the object proxy; raw monocular depth cannot be assumed to share its scale. For a simple static scene, a calibrated ground plane plus obstacle/foreground layers may be sufficient.
6. **Package a scene.** Store source references, prepared alpha/depth, timestamps, calibration, contact anchors, model versions, and preparation settings in a reproducible manifest. Use streaming or bounded buffers for long clips instead of assuming all decoded frames fit in GPU memory.

### Interactive runtime

1. Decode and synchronize both videos against one playback clock.
2. Convert WASD input into time-based translation along two ground-plane axes. Normalize diagonal input and document how the axes relate to the view.
3. Project the world-space contact anchor and render the animated cutout as an upright billboard with perspective-dependent scale. Keep the anchor on the ground while its apparent size changes with distance.
4. Apply background occlusion using comparable scene and object-proxy depth. Refine transitions to avoid popping and edge halos. An upright billboard is an approximation; validate it against actual simple-tier placements early.
5. Blend with premultiplied alpha and consistent color handling. Add a restrained contact shadow and basic color/exposure matching to improve grounding. User-controlled directional relighting belongs to the later bonus phase.
6. Present frames and record timing for input handling, decoding, transfers, any online inference, compositing, synchronization, and presentation according to the course protocol.

The single-view object video limits convincing viewpoint changes, disocclusion, and large perspective shifts. Test these limits early. If the required scene exposes them, improve the object depth/geometry proxy before adding optional features.

## 4. Milestones and acceptance gates

### Milestone 1 — Runnable public baseline and performance probe

- Create dependency setup, scene configuration, preparation/viewer entry points, and a short README.
- Load one background/object pair, extract the object with public components, and composite it at an output short side of at least 720.
- Add playback, WASD translation, a timing overlay, and a repeatable input trajectory.
- Record baseline visual output, object crops, preparation cost, and interactive timings.

**Gate:** A new environment can run the application from documented commands; both videos keep playing while the object moves. The measurements expose whether video decoding or basic rendering already threatens the frame-rate target.

### Milestone 2 — Ground-plane placement and contact

- Implement calibration, the world-space anchor, perspective scale, and consistent movement speed.
- Stabilize the object crop/contact anchor through its animation.
- Add contact shadows and handle viewport boundaries and near-camera placements without invalid geometry.
- Exercise forward/backward, lateral, diagonal, stop/start, and return-to-origin movement.

**Gate:** The object maintains believable contact and scale across the intended movement area, including during stationary playback. Return-to-origin reproduces the same placement at the same video timestamp.

### Milestone 3 — Temporal edges and occlusion

- Improve mask/alpha quality and temporal consistency against the baseline.
- Integrate background depth or foreground layers, calibrate depth ordering, and stabilize occlusion transitions.
- Handle cuts and playback discontinuities explicitly; do not assume video endpoints form a seamless loop.
- Tune blending and color matching using full-resolution foreground crops.

**Gate:** On simple-tier clips, movement and playback show no persistent edge flicker, anchor drift, distracting halos, or incorrect occlusion at the chosen evaluation placements. Remaining artifacts are documented and compared with the baseline.

### Milestone 4 — Meet the runtime and resolution minimums

- Profile the complete course-defined interactive path on the evaluation GPU.
- Optimize the measured bottleneck: asynchronous/buffered decoding, texture transfers, GPU alpha/depth compositing, bounded caching, or lighter online models as appropriate.
- Keep final output at the required resolution. Lower-resolution intermediate estimates are acceptable only if object detail and consistency remain adequate.
- Report sustained FPS, frame-time percentiles, memory use, and any stalls across representative clip segments and WASD movement.

**Gate:** The simple-tier application meets both official minimums and retains detail relative to the baseline. Aim for 30 FPS (about 33.3 ms per frame) with room for frame-time variation. Passing average FPS alone is insufficient evidence of smooth interaction.

### Milestone 5 — Final evaluation and submission

- Freeze a reproducible version of models, scene data, configuration, and dependencies.
- Run the complete simple-tier acceptance matrix and matched baseline comparisons.
- Package a demo showing stationary playback, all WASD directions, changes in distance, and occlusion transitions.
- Submit runnable instructions, results, preparation/runtime costs, dependencies and model licenses, known limitations, and the final report.

**Gate:** Another person can reproduce the demo and measurements from the submission without undocumented setup.

### Milestone 6 — Harder tiers and lighting bonus

Start only after the required-task gates pass, with the required-task configuration preserved for regression checks.

- For harder scenes, prioritize moving-camera support using supplied poses, then depth consistency around moving occluders. Estimate camera motion only if needed and permitted.
- For the base lighting bonus, add an explicit main-light direction control and a method that changes both object shading and cast shadows consistently. A rotating shadow with unchanged object shading is insufficient.
- For the higher bonus, estimate temporally stable normals, depth, and material information from RGB object video, then use these estimates for relighting. Validate lighting agreement and runtime cost before integrating into the main viewer.
- Treat DiffusionRenderer, UniRelight, and FrameDiffuser as research references; reproducing them is not required.

## 5. Validation plan

| Area | Procedure | Evidence |
| --- | --- | --- |
| Edge stability | Play a stationary object and inspect motion-aligned boundaries over time | Close-up clips; flow-aligned alpha/boundary error where correspondence is reliable |
| Contact and drift | Track the projected contact anchor under stationary playback and replayed input | Anchor-error traces and annotated clips, allowing intended intrinsic motion |
| Scale | Move toward/away from the camera and revisit known positions | Agreement with calibrated projection and repeatable placement |
| Occlusion | Cross foreground obstacles at several depths | Correct depth ordering, transition clips, mask/depth error when reference data exists |
| Detail | Compare identical source frames, output resolution, scale, and placement with the public baseline | Enlarged crops of texture, thin structures, and motion-blurred edges |
| Responsiveness | Replay scripted movement while both videos run | Frame-time distribution, sustained FPS, stalls, and input-to-display latency where measurable |
| Robustness | Exercise different clip lengths, cuts, restarts, dropped frames, and long playback | Correct synchronization, bounded memory, and no accumulated placement drift |

Use course footage for acceptance. Add a small held-out synthetic sequence with known masks, depth, camera, and contact points to quantify errors if course clips lack ground truth. Any engine buffers used for this diagnostic must remain distinct from claims about RGB-estimated relighting. Fix evaluation clips and movement trajectories before tuning final results.

Add focused automated checks for ground-plane projection, frame-rate-independent movement, timestamp alignment, and depth ordering. Use visual review for perceptual quality; numeric proxies alone do not establish consistency.

## 6. Main risks and responses

| Risk | Early check | Response |
| --- | --- | --- |
| Preparation is restricted or online inference is required | Confirm course timing rules in milestone 1 | Benchmark the required online path immediately and choose models accordingly |
| Object extraction flickers or loses fine detail | Inspect baseline boundary crops before building extensions | Temporal segmentation/refinement and selective corrections if allowed |
| Contact anchor follows crop jitter or source-camera movement | Stationary playback with anchor overlay | Stabilize source framing and distinguish intended object motion from extraction drift |
| Depth changes scale or ordering between frames | Replay an occlusion crossing repeatedly | Ground-plane alignment, temporal depth stabilization, or validated scene layers |
| Billboard geometry fails required placements | Test near/far and lateral extremes in milestone 2 | Add a foreground depth/geometry proxy; assess whether extra reconstruction is necessary |
| Decode/transfer dominates runtime | End-to-end baseline profiling | Buffered decoding, GPU interop, bounded caches, and reduced copies |
| Bonus work consumes time needed for the required task | Review gates after each milestone | Keep bonuses behind the passing simple-tier milestone |

Execution order: establish the baseline and measurement protocol; solve geometry/contact; stabilize edges and occlusion; meet performance minimums; package and evaluate; then pursue extensions. Do not lock a calendar estimate until the course clips, hardware, and preparation rules are known.
