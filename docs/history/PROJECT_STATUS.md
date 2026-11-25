# Execution status

The required-task implementation is runnable and has passed local functional checks. The course acceptance gates remain open: no course video clips, evaluation GPU, minimum FPS, preparation rules, or approved comparison baseline were supplied.

## Shadow and background fixes

The ground shadow now projects the current foreground silhouette onto the ground and updates with the animated mask, chroma key, or embedded alpha. Contact darkening uses the current lower-body mask; empty masks leave no shadow. Built-in opacity increased from 0.28–0.32 to 0.74, with adjustable strength and height-dependent softness. This is a 2.5D shadow approximation, not full 3D relighting.

The panning tennis source was removed from the active gallery. Its dog now appears in the steadier elephant-enclosure background under **Enclosure visitor**; the `court-dog` URL remains supported. Camera validation excludes moving actors and measures background registration: maximum sampled view shift is below 9 pixels at 1280×720, with residual parallax remaining. Reports: `results/shadow-validation.json` and `results/camera-stability.json`. Targeted rendering checks verify changed cast-shadow pixels between poses, stronger darkening, fading contact when a foot lifts, and no shadow for an empty mask. The 11 Node and 8 Python checks pass, as does the five-pair library browser suite.

## Video-library update — 25 November 2026

Added a five-pair thumbnail library with four realistic DAVIS-footage compositions and the original illustrated garden. The app opens on a real pair. All examples loop, and foreground pose animation continues at a stationary WASD position. The original toy now has a larger articulated wave and alternating leg lifts.

Real pairs combine a walking retriever with a stone courtyard or tennis court, a walking camel with an elephant enclosure, and a spinning performer with a camel enclosure. Original source frames are 1920×1080; prepared output is 1280×720. Supplied annotated mask videos preserve animal, clothing and limb motion. Destinations include moving people/animals, dust, vegetation, textured ground and layered occlusion. Approximate background registration and actor-depth preparation improve placement, with residual parallax and loop cuts still possible.

Credits and dataset terms (CC BY-NC 4.0) are linked in the app. Sources, transformations and rebuild commands are documented in the README and THIRD_PARTY.md. The new library report is `results/examples-validation.json`; actual composite frames, previews and screenshots are in `artifacts/examples/`. Validation passed: 11 Node checks, 7 Python checks, and all five real-browser library cases, including pose animation without WASD movement, matching masks, selection/reload and mobile use.

The older performance/preparation reports below record the original 22 November diagnostic assets. They are historical results; the foreground animation and real footage added in this update have different inputs and workloads. No new course-GPU performance claim is made.

## Delivered

- Browser WebGL2 compositor with actual background and object video playback, native decoding, time-based WASD translation, perspective scale, and a world-space ground contact point.
- Configurable static-camera calibration, an upright animated billboard, linear-light compositing, chroma despill, exposure correction, and a ground contact shadow.
- Prepared mask videos and timestamped support-anchor tracks; calibrated depth images/videos and static polygon layers for occlusion.
- Chroma-key, optical-flow-guided GrabCut, and external-mask preparation with temporal refinement, cut resets, bounded frame memory, source hashes, settings and elapsed-time metadata.
- Synchronized seeking, explicit looping, recovery after a video ends, transactional bundle loading, auxiliary-stream validation, and bounded timing histories.
- Synthetic garden/object/depth videos: 1280×720 background and depth, 384×512 object, 240 frames each at 30 FPS over eight seconds. Assets are diagnostic illustrations, not course-quality footage or learned reconstruction.
- Composite/baseline/alpha/depth views, fixed movement replay, benchmark/report export, full-resolution PNG export, and scene manifests.
- Runnable setup instructions, dependency pins, component/license provenance, unit tests, browser integration checks and validation artifacts.

The runtime uses browser WebGL and native video decoding instead of the plan's initial Python desktop-viewer recommendation. This keeps the interactive application dependency-free on the available environment; Python/OpenCV handles optional preparation.

## Validation performed

| Check | Result |
| --- | --- |
| Core geometry, movement, timestamp/anchor handling, validation, HTTP ranges and file boundaries | 9 Node tests passed |
| Chroma and GrabCut extraction, backward-flow direction, ghost rejection, support anchoring | 5 Python tests passed |
| WebGL pixel tests | Depth ordering, disabled-depth behavior, zero alpha and linear-light blending passed; no GL errors |
| Real video integration | Background/object/depth decode, synchronization, seeking, loop recovery, file-bundle loading and invalid-bundle recovery passed |
| Prepared scene integration | A full 240-frame preparation run completed; mask and object timestamps agreed after seeking; bundle loaded successfully |
| Controls and export | WASD, reset, input-field isolation, PNG output, benchmark/report and narrow viewport checks passed |
| Output resolution | 1280×720; source detail is sampled from the original object texture |
| Fixed-contact synthetic anchor check | Horizontal peak-to-peak variation below 0.5 source pixel; vertical peak-to-peak variation zero at stored precision |
| Local performance diagnostic | Approximately 6 display FPS in headless Chromium with SwiftShader software WebGL at 1280×720; does not meet the 30 FPS strong target on this software renderer |
| Course GPU minimum and quality score | Not measured; pass status unknown |

See [results/browser-report.json](results/browser-report.json) for exact final timing distributions, device, decoder counters and configuration, and [results/preparation-report.json](results/preparation-report.json) for the synthetic anchor check. The software-renderer result establishes functioning measurement and exposes the local performance limit; it establishes no hardware GPU pass. No input-to-photon latency measurement was made.

Browser evidence and matched frame captures are in `artifacts/`: `video-pair.png`, `prepared-mask.png`, `composite-reference.png`, `baseline-reference.png`, `alpha-reference.png`, `composite.png`, and `mobile.png`. The successful prepared scene is available locally in `scenes/garden-stable/`; regenerate it using the README when distributing a clean checkout.

## Milestone assessment

| Planned milestone | Implementation status | Acceptance limitation |
| --- | --- | --- |
| 1. Runnable public-component baseline | Implemented and locally tested | Course assets and baseline approval unavailable |
| 2. Ground placement/contact | Implemented and tested on synthetic inputs | Must calibrate and inspect real target scenes |
| 3. Temporal edges/occlusion | Mask refinement, support tracking and supplied-depth/polygon paths implemented | No claim of robust arbitrary-footage matting or automatically estimated depth |
| 4. Runtime and resolution minimums | Resolution enforced; profiling, upload caching and paused redraw avoidance implemented | Course hardware/FPS unknown; software WebGL is below target |
| 5. Packaging/evaluation | Runnable app, demo pair, reproducible preparation, comparisons and local reports delivered | Final course evaluation/submission requires the missing criteria |
| 6. Harder tiers/lighting bonus | Deferred as planned until required-task acceptance | Moving-camera support, directional relighting and RGB-derived G-buffers are not implemented |

## Remaining boundaries

The camera is static and must be calibrated; monocular depth/poses are not estimated. Occlusion needs aligned supplied depth or manually defined layers. The object is a single-view billboard, so large viewpoint changes and true volumetric self-occlusion are unsupported. GrabCut is a basic public segmentation method; difficult footage may require externally supplied masks from a stronger model. Contact anchors remain an inspectable geometric heuristic. The contact shadow is not directional relighting.

The in-app baseline shares segmentation and placement with the enhanced compositor. It gives a matched basic-alpha reference, but is not an independent course baseline or a demonstrated state-of-the-art comparison. Perceptual edge/texture quality and consistency on held-out course scenes remain to be assessed.

The next acceptance work is to obtain a representative course pair and evaluation rules, calibrate that scene, run matched visual comparisons and the complete timed path on the specified GPU, and resolve any measured quality or performance gaps before attempting bonuses.
