# Starter brief for another agent

Give the following brief to an agent with access to this repository. It is self-contained enough to begin without the original conversation.

> Work on Grounded, an interactive browser video compositor. Read `AGENTS.md`, `HANDOFF.md`, `docs/ARCHITECTURE.md` and `docs/VALIDATION.md` first. Use the current code/HANDOFF as the source of truth; the original plan/status under `docs/history/` is historical.
>
> Run the bundled app with `npm start` and open `http://localhost:4173`. It has five looping video pairs, synchronized foreground/mask/depth playback, WASD ground-plane movement, calibrated perspective, dynamic alpha-projected shadows, diagnostic views and exports. Runtime is dependency-free. Optional preparation uses pinned OpenCV/NumPy; tests use Playwright.
>
> Preserve the owner's decisions: original code remains `UNLICENSED`, package stays private, and DAVIS media/previews retain CC BY-NC 4.0 notices. Do not publish/push/deploy unless the active user request authorizes it.
>
> Recent regressions matter: the tennis scene's large camera pan made the dog drift, so `court-dog` now opens Enclosure visitor using the steadier elephant background. Keep that compatibility ID and don't restore the panning source without real camera/ground tracking. Shadows must change with the current foreground pose, reduce foot contact when raised, and disappear for empty masks; a static ellipse is insufficient.
>
> The camera is calibrated/static and the foreground is a single-view upright billboard. Real masks are supplied annotations, not learned extraction. Occluder depth and shadows are approximate; the performer preset disables uncertain occlusion. Loop seams and lighting mismatches remain. Don't claim arbitrary footage support, full 3D reconstruction/relighting, or course acceptance.
>
> No course clips, GPU/FPS minimum or approved baseline have been supplied. The roughly 5–6 FPS headless result is SwiftShader, below the strong target on that software renderer; it is not a course hardware result. Next priorities are actual target inputs and end-to-end hardware profiling, followed by measured contact/camera/extraction improvements. Relighting bonuses remain later work.
>
> For setup use `npm ci`, optional Python `requirements.txt`, and `npx playwright install --with-deps chromium`. Check `npm test`, Python unittest discovery, and the relevant browser suite. `npm run test:all:browser` runs app/library/shadow checks sequentially. Inspect visual evidence at specified timestamps/positions. No local browser paths should be hard-coded. Don't rebuild all media unless the task needs it.
>
> Keep dependencies/caches and raw footage out of Git. `scenes/`, `artifacts/`, `.venv/`, `node_modules/`, `dist/`, `releases/` and host config directories are ignored/excluded. Tests write to `artifacts/`; curated evidence is in `docs/validation/`. `npm run build` creates a static site; `npm run handoff` plus `npm run verify:handoff` creates/verifies a source/docs/media archive. Preserve notices and update handoff docs when scope changes.

## Suggested first actions

1. Inspect the app and existing manifest for the requested example before editing.
2. Reproduce the specific failure, retaining the example ID, video timestamp, world position and settings.
3. Make the smallest coherent fix, validate the underlying behavior and inspect the resulting output.
4. Report what changed, the evidence, and material remaining limits. Separate measured results from assumptions.

For the Depth Pro 2 calibration work, use the task brief in [DEPTH_PRO_2_BRIEF.md](DEPTH_PRO_2_BRIEF.md).

Useful entry points: `web/app.js`, `web/renderer.js`, `web/core.js`, `web/media.js`, `tools/prepare.py`, and `tests/`.
