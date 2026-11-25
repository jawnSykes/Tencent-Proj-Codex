# Contributing

Read [HANDOFF.md](HANDOFF.md) and [LICENSING.md](LICENSING.md) first. Original code is intentionally unlicensed; access to this repository is not a blanket open-source license grant. Real demo media and previews have separate noncommercial terms.

## Setup

Use Node 20+; Node 22 is used in CI. Runtime has no package dependencies. `npm ci` installs the pinned Playwright development dependency. Optional preparation/checks use Python 3.10+; CI uses 3.12.

```sh
npm ci
npm start
```

For Python work, create a virtual environment and install `requirements.txt`. `requirements-media.txt` additionally supplies the optional FFmpeg encoder used to rebuild example videos.

## Change and validation scope

- Run `npm test` for JavaScript, manifest, server or distribution changes.
- Run Python tests for preparation, source-data or camera-validation changes.
- For rendering changes, run `npm run test:shadows`, inspect full-resolution frames, and run the relevant browser suite.
- Use `npm run test:all:browser` for a final app regression. It runs sequentially to avoid competing software renderers.
- Verify distribution changes with `npm run build`, `npm run handoff` and `npm run verify:handoff`.

Explain the concrete problem and resulting behavior in a PR, plus the checks run. For a visual change, record the example ID, timestamp, world position/settings and comparable before/after images. For performance, record the GPU/browser, resolution, warmup and timing scope; CPU submission time alone is not latency.

## Media and generated files

Bundled `web/assets/` media is intentional. Keep RGB/mask dimensions and timing aligned, update the catalog/manifests together, and preserve credits. Asset files are small enough for normal Git; Git LFS is not required by the current bundle.

Do not commit `node_modules/`, virtual environments, raw `scenes/`, downloaded browsers, `artifacts/`, `dist/`, `releases/`, or local credentials/configuration. Tests write ignored artifacts. Copy selected evidence into `docs/validation/` only when deliberately updating the baseline, with provenance and limitations.

Source preparation and asset regeneration are optional. Do not download or rebuild all videos during routine app work. Historical notes belong in `docs/history/`; keep the main README and HANDOFF current.
