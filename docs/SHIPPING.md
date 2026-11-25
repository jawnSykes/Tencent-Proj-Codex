# Shipping through GitHub

The repository is prepared for source handoff; no remote repository has been created, pushed or deployed. Original code stays unlicensed, as requested. Real footage and derived previews have CC BY-NC 4.0 terms; read [LICENSING.md](../LICENSING.md) before choosing distribution/visibility. A private collaborator repository is a straightforward handoff option.

## Create the clean source bundle

From the project root, with Node 20+ and Python 3.10+ available:

```sh
npm run handoff
npm run verify:handoff
```

No npm install or pip packages are needed for these two commands. They produce:

- `releases/grounded-handoff.zip`: one `grounded/` source directory.
- `releases/grounded-handoff.sha256`: checksum of the ZIP.
- `releases/grounded-handoff.manifest.json`: per-file byte counts and SHA-256 hashes; also embedded as `HANDOFF_MANIFEST.json` inside the ZIP.

The allowlist includes runtime source, bundled videos, previews, notices, docs, tests, CI, dependency locks and `spec.pdf`. It excludes `.git`, host config/credentials, local environments, raw datasets, browser caches, generated reports, builds and release archives. Symbolic links and private-looking filenames inside included source trees cause an error. ZIP timestamps/permissions are normalized; payload hashes identify exactly what was shared.

The source package includes no installed dependencies. Recipients can run `npm start` immediately; tests and optional preparation have their own setup in [CONTRIBUTING.md](../CONTRIBUTING.md).

## Put the extracted project into a repository

Extract the ZIP and enter its `grounded/` folder. Create an empty repository in GitHub's UI, choosing visibility/collaborators intentionally and leaving its automatic README/license templates off. Then run the following locally, replacing `YOUR_GITHUB_REPOSITORY_URL` with that empty repository's URL:

```sh
git init -b main
git add .
git status --short
git commit -m "Initial Grounded handoff"
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

Inspect the staged file list before committing. The included `.gitignore` and explicit export keep machine state out. `package.json` deliberately stays private/UNLICENSED; do not select an MIT/Apache template unless the owner changes that decision. Keep the original DAVIS terms, source list and credits. The user-supplied `spec.pdf` has no separate license grant and is included for collaborator context.

The package's `HANDOFF_MANIFEST.json` records the export's original bytes. If changing files after extraction, regenerate a new source bundle when you need an updated integrity record.

## Static build / optional hosting

```sh
npm run build
```

`dist/` contains the static app, bundled media, `.nojekyll`, and license/credit notices. It needs no API server. Serve it over HTTP(S); opening `index.html` as a local file is insufficient because the app fetches manifests/modules. Relative URLs support a GitHub Pages repository subpath.

`dist/` is ignored by Git. The supplied CI checks the build but **does not publish it**. If the owner later wants Pages or another host, deploy only that reviewed static build with the notices retained. GitHub visibility/hosting capabilities and media terms still apply; creating a static build is not an authorization to publish.

## CI and handoff contents

`.github/workflows/ci.yml` installs pinned development dependencies, runs Node/Python checks, runs browser suites sequentially, builds the site and verifies a source archive. It uses read-only repository permissions and uploads validation evidence with notices. This workflow is prepared locally; its remote run has not happened until the project is actually pushed to GitHub.

All current media files are well below GitHub's normal per-file size limit, so Git LFS is unnecessary for this bundle. For agent continuation, share [HANDOFF.md](../HANDOFF.md) and [the starter brief](AGENT_HANDOFF.md) along with repository access, not just screenshots or an old plan.
