#!/usr/bin/env python3
"""DiffusionLight light probe for a background's median frame -> an HDR environment map for tools/scene_light.py.

Runs inside the DiffusionLight image (tools/slurm/diffusionlight.def; light.sbatch), which holds the upstream repo
at /opt/DiffusionLight with its own pinned torch / diffusers. It uses only numpy and PIL from that environment and
the repo's three scripts, unchanged:

    inpaint.py       paints a chrome ball into the (letterboxed, 1024 x 1024) frame at EV 0, -2.5 and -5
    ball2envmap.py   unwraps each ball into a 256 x 512 equirectangular map
    exposure2hdr.py  merges the exposures into one HDR map (.exr)

Writes, next to the median frame: envmap.npy (float32 H x W x 3, linear, the repo's "Blender" orientation, read by
scene_light.envmap_directions), envmap.json (settings and provenance) and envmap-preview.png (ball + tone-mapped map).

    python tools/diffusionlight_probe.py scenes/calibration/<id>/median.png --work /dev/shm/dl
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 1024          # the repo's default --img_height / --img_width
EVS = "0,-2.5,-5"    # the repo's default exposure bracket


def letterbox(image: Image.Image, size: int = SIZE) -> Image.Image:
    """Fit the frame into a black size x size square, centred (the repo's README: pad, do not crop or stretch)."""
    w, h = image.size
    scale = size / max(w, h)
    resized = image.convert("RGB").resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    square = Image.new("RGB", (size, size))
    square.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return square


def commands(repo: Path, work: Path, algorithm: str) -> list[list[str]]:
    py = sys.executable
    return [
        [py, str(repo / "inpaint.py"), "--dataset", str(work / "input"), "--output_dir", str(work / "out"),
         "--cache_dir", str(work / "cache"), "--algorithm", algorithm, "--ev", EVS],   # --seed auto: name-hashed
        [py, str(repo / "ball2envmap.py"), "--ball_dir", str(work / "out" / "square"), "--envmap_dir", str(work / "envmap")],
        [py, str(repo / "exposure2hdr.py"), "--input_dir", str(work / "envmap"), "--output_dir", str(work / "hdr"),
         "--EV", EVS],
    ]


def tonemap(hdr: np.ndarray, gamma: float = 2.4) -> np.ndarray:
    scale = 0.9 / max(float(np.percentile(hdr, 99)), 1e-6)
    return np.uint8(np.clip((hdr * scale) ** (1 / gamma), 0, 1) * 255 + 0.5)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", type=Path, help="median frame (scenes/calibration/<id>/median.png)")
    ap.add_argument("--work", type=Path, required=True, help="scratch folder (emptied first)")
    ap.add_argument("--repo", type=Path, default=Path(os.environ.get("DIFFUSIONLIGHT_REPO", "/opt/DiffusionLight")))
    ap.add_argument("--algorithm", choices=["iterative", "normal"], default="iterative",
                    help="the repo's default 'iterative' (median of many balls) or single-pass 'normal'")
    ap.add_argument("--force", action="store_true", help="recompute even if envmap.npy is newer than the frame")
    a = ap.parse_args(argv)
    out_dir = a.reference.resolve().parent
    target = out_dir / "envmap.npy"
    if target.exists() and target.stat().st_mtime > a.reference.stat().st_mtime and not a.force:
        print(f"{target} is up to date (--force recomputes)")
        return 0
    if a.work.exists():
        shutil.rmtree(a.work)
    (a.work / "input").mkdir(parents=True)
    letterbox(Image.open(a.reference)).save(a.work / "input" / "frame.png")
    t0 = time.time()
    for cmd in commands(a.repo, a.work, a.algorithm):
        print("+ " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=a.repo)       # the repo imports its own relighting/ package from cwd
    import ezexr                                          # skylibs, in the DiffusionLight image
    hdr = np.asarray(ezexr.imread(str(a.work / "hdr" / "frame.exr")), np.float32)[..., :3]
    np.save(target, hdr)
    ball = sorted((a.work / "out" / "square").glob("frame_ev-00*.png"))
    preview = Image.fromarray(tonemap(hdr))
    if ball:
        b = Image.open(ball[0]).convert("RGB").resize((hdr.shape[0], hdr.shape[0]))
        canvas = Image.new("RGB", (b.width + preview.width, hdr.shape[0]))
        canvas.paste(b, (0, 0))
        canvas.paste(preview, (b.width, 0))
        preview = canvas
    preview.save(out_dir / "envmap-preview.png")
    commit = a.repo / "COMMIT"
    info = {"algorithm": a.algorithm, "seed": "auto", "ev": EVS, "size": SIZE, "shape": list(hdr.shape),
            "orientation": "DiffusionLight ball2envmap (Blender convention; scene_light.envmap_directions)",
            "repoCommit": commit.read_text().strip() if commit.exists() else None,
            "seconds": round(time.time() - t0, 1), "reference": a.reference.name}
    (out_dir / "envmap.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"envmap {hdr.shape} -> {target} ({info['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
