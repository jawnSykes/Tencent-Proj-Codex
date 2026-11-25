# Grounded

Interactive video compositing: play a background and foreground video together, then move the extracted subject along a calibrated ground plane with **WASD**.

![A walking retriever composited into a stone courtyard](docs/images/preview.jpg)

*Prepared DAVIS footage; preview and real demo media are CC BY-NC 4.0. Original code is intentionally unlicensed. See [LICENSING.md](LICENSING.md).*

## Run

Requires **Node.js 20+** and a current browser with WebGL2. Chrome/Edge is recommended. No package installation, Python, API key, or model download is needed to run the bundled app.

```sh
npm start
```

Open **http://localhost:4173**. Pick a thumbnail above the viewer. The subject keeps animating while WASD changes its placement. **R** resets placement; **Space** pauses/resumes. The timeline seeks synchronized streams. Built-in examples loop.

| Example | Subject / background |
| --- | --- |
| Courtyard companion | Walking retriever / stone courtyard and breakdancer |
| Enclosure visitor | Walking retriever / steadier elephant enclosure |
| Safari crossing | Walking camel / elephant enclosure |
| An unexpected stage | Spinning performer / camel enclosure |
| Garden robot | Waving, stepping toy / illustrated garden |

The four real pairs use prepared 1080p source frames, masks, and approximate actor-depth layers; output is 1280×720. **Shadow strength** adjusts the animated silhouette shadow. Baseline/alpha/depth views, scene/PNG export, fixed movement replay, and timing reports are included.

## Develop and verify

```sh
npm ci
npm test
npx playwright install --with-deps chromium
npm run test:all:browser
```

Python preparation is optional. To run its checks, install [requirements.txt](requirements.txt) in a virtual environment, then run:

```sh
python3 -m unittest discover -s tests -p 'test_*.py'
```

Browser suites run sequentially and write to ignored `artifacts/`. They use SwiftShader for repeatability; their FPS is **not** a hardware-GPU result. The [validation guide](docs/VALIDATION.md) explains the evidence and limits.

## Share or continue the project

- [HANDOFF.md](HANDOFF.md): current state, decisions, next priorities, and entry points.
- [Agent handoff](docs/AGENT_HANDOFF.md) and [AGENTS.md](AGENTS.md): instructions for another coding agent.
- [Architecture](docs/ARCHITECTURE.md): rendering, synchronization, preparation and extension boundaries.
- [Detailed usage](docs/USAGE.md): custom footage, scene fields, preparation and asset regeneration.
- [GitHub shipping guide](docs/SHIPPING.md): clean export, checksums, repository setup and static build.
- [Contributing](CONTRIBUTING.md), [changelog](CHANGELOG.md), [licensing](LICENSING.md), and [third-party credits](THIRD_PARTY.md).

```sh
npm run build             # Static app in dist/; usable under a GitHub Pages subpath
npm run handoff           # Source/docs/media ZIP in releases/; Python 3, no pip packages needed
npm run verify:handoff    # Verify payload hashes and local/private-file exclusions
```

The source ZIP contains bundled media, notices, tests, CI and the project brief. It excludes local environments, raw datasets, browser caches, generated reports and host configuration. Original code remains **UNLICENSED** at the owner's request; real media retains **CC BY-NC 4.0**. No repository is pushed or site deployed by these commands.

## Scope

This is a **2.5D prototype**, not automatic compositing of arbitrary videos. Camera calibration, usable foreground alpha and aligned occlusion data are needed. A billboard cannot recover hidden views or true 3D contact; parallax, loop cuts and lighting mismatches remain. Shadows follow the current silhouette and foot contact, but do not relight the subject. The course clips, evaluation GPU, minimum FPS and approved comparison baseline have not been supplied, so course acceptance remains unverified.
