# Working on Grounded

Read `HANDOFF.md`, then `docs/ARCHITECTURE.md` and `docs/VALIDATION.md`. `docs/AGENT_HANDOFF.md` contains a reusable next-agent brief. Run commands from the repository root.

## Scope and decisions

- This is an interactive **2.5D video compositor**, not a general video reconstruction system or a game engine. Browser WebGL2 renders prerecorded foreground RGB/alpha over background video.
- Original code is intentionally **unlicensed**. Keep `package.json` marked `private` and `UNLICENSED`; do not add an open-source license unless the owner explicitly changes that decision.
- Real demo footage and derived previews use DAVIS data under **CC BY-NC 4.0**. Preserve `LICENSING.md`, `THIRD_PARTY.md`, the app credits, and the upstream notices. Do not apply the footage license to original code.
- Do not publish, push, or deploy unless the current user request authorizes it. Local builds, tests and handoff exports are normal project work.

## Important invariants

- Output short side is at least 720. WASD changes ground position; source animation continues independently.
- Mask and object dimensions/timing must match. Background and actor-depth streams share a calibrated view. Looping is explicit in manifests.
- Shadows use the **current** foreground alpha: articulated pose changes affect the cast shadow, lifted feet reduce contact, and empty masks cast nothing. Do not restore a fixed ellipse as the primary shadow.
- The `court-dog` URL now selects **Enclosure visitor** with `elephant-background.webm`. The panning tennis clip was retired after severe camera drift. Do not reintroduce it without actual camera/ground tracking.
- Depth and contact are approximations. The performer preset intentionally disables uncertain occlusion. Do not claim general moving-camera support, full 3D shadows, relighting, or course acceptance.
- Headless SwiftShader FPS is a software-renderer diagnostic, not a course GPU result.

## Checks

```sh
npm ci
npm test
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -p 'test_*.py'
npx playwright install --with-deps chromium
npm run test:all:browser
npm run build
```

For rendering changes, use `npm run test:shadows` and inspect full-resolution captures. Browser suites run sequentially. `CHROMIUM_PATH` can select an installed browser; no machine-specific paths belong in the source. Use checks appropriate to the change, not repeated full runs without a new reason.

## Files and generated data

- Runtime: `web/`; server: `server.mjs`; offline preparation and release tools: `tools/`; tests: `tests/`.
- Bundled media in `web/assets/` is intentional and required for a fresh clone. Update catalog/manifests, credits and tests together when replacing media.
- `scenes/`, `.venv/`, `node_modules/`, `artifacts/`, `dist/`, and `releases/` are local/generated. Do not commit them or host configuration/credentials.
- Tests write to `artifacts/`. Curated evidence lives in `docs/validation/`; old results are explicitly archived in `docs/history/`.
- Do not rebuild or download all videos for ordinary app work. Prepared clips are bundled. See `docs/USAGE.md` for optional regeneration.
- `npm run handoff` exports only the allowlist in `distribution.json`; `npm run verify:handoff` checks all payload hashes and exclusions.
