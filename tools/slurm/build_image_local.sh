#!/bin/bash
# Build the job image on a workstation and copy it to the cluster, when the cluster has no node-local disk with room
# for the build (/disk/scratch full; Apptainer cannot build with --fakeroot on Lustre/NFS). From the repo root:
#     tools/slurm/build_image_local.sh                  # -> artifacts/image/grounded-ml.sif
#     rsync -av --progress artifacts/image/grounded-ml.sif <cluster>:grounded_assets/
# Needs Apptainer (docs/CLUSTER.md, step 2) and ~30 GB free under artifacts/. The build space is
# artifacts/image/build-tmp, not /tmp, which is often a small in-memory tmpfs. It is emptied before and after.
# Env: DEF (tools/slurm/grounded-ml.def) OUT (artifacts/image/grounded-ml.sif) SUDO=1 builds as root when --fakeroot is not available.
set -euo pipefail
cd "$(dirname "$0")/../.."
DEF="${DEF:-tools/slurm/grounded-ml.def}"   # or tools/slurm/diffusionlight.def (with OUT=artifacts/image/diffusionlight.sif)
[[ -f "$DEF" ]] || { echo "error: cannot find $DEF" >&2; exit 1; }
command -v apptainer > /dev/null || { echo "error: apptainer is not installed (docs/CLUSTER.md, step 2)" >&2; exit 1; }

OUT="${OUT:-artifacts/image/grounded-ml.sif}"
BUILD="artifacts/image/build-tmp"
rm -rf "$BUILD"
mkdir -p "$BUILD/tmp" "$BUILD/cache" "$(dirname "$OUT")"
trap 'rm -rf "$BUILD"' EXIT
export APPTAINER_TMPDIR="$PWD/$BUILD/tmp" APPTAINER_CACHEDIR="$PWD/$BUILD/cache"
echo "building $OUT (build space $BUILD, $(df -h --output=avail "$BUILD" | tail -1 | tr -d ' ') free)"

if [[ "${SUDO:-0}" == 1 ]]; then
    sudo --preserve-env=APPTAINER_TMPDIR,APPTAINER_CACHEDIR apptainer build --force "$OUT.tmp" "$DEF"
    sudo chown "$(id -u):$(id -g)" "$OUT.tmp"
else
    apptainer build --fakeroot --force "$OUT.tmp" "$DEF" \
        || { echo "error: --fakeroot build failed; on Ubuntu 24.04+ AppArmor may block it: rerun with SUDO=1" >&2; exit 1; }
fi
mv "$OUT.tmp" "$OUT"                       # a failed build never replaces a working image
apptainer exec "$OUT" sh -c 'cat /opt/req/built-at.txt 2>/dev/null || cat /opt/DiffusionLight/built-at.txt'
ls -la "$OUT"
echo "copy to the cluster: rsync -av --progress $OUT <cluster>:grounded_assets/"
