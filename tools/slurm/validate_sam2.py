#!/usr/bin/env python3
"""Score SAM 2 masks against the DAVIS manual masks of the bundled clips (validate.sbatch runs it in the image).

For each clip: tools/compare_masks.py (per-frame IoU, contact-anchor drift, PNG overlays), then a prepare.py
--method mask run on the SAM 2 mask, to show that the mask prepares into a scene. It also reports how far that
scene's anchor track is from the one prepare.py makes with the manual mask. Writes
artifacts/cluster/validate/<clip>/ and summary.json. No model is loaded.

    python tools/slurm/validate_sam2.py [--clips dog camel breakdance-flare]
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "slurm"))
import compare_masks  # noqa: E402
from clips import SEGMENT_DIR, VALIDATE_DIR, VALIDATION  # noqa: E402


def prepare_scene(clip, mask, out: Path):
    if out.exists():
        shutil.rmtree(out)   # prepare.py refuses non-empty output; this folder is regenerated each run
    cmd = [sys.executable, str(ROOT / "tools" / "prepare.py"), "--method", "mask", "--mask", str(mask),
           "--object", str(ROOT / clip["object"]), "--background", str(ROOT / clip["background"]),
           "--output", str(out), "--name", out.name, "--temporal", "0"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"prepare.py failed for {mask}:\n{result.stderr}")
    return json.loads((out / "scene.json").read_text())


def anchor_track_difference(a, b, size):
    """Max / mean distance in source pixels between two prepared anchor tracks (same frame timestamps)."""
    width, height = size
    d = [((x1 - x2) ** 2 * width ** 2 + (y1 - y2) ** 2 * height ** 2) ** .5
         for (_, x1, y1), (_, x2, y2) in zip(a["object"]["anchors"], b["object"]["anchors"])]
    return {"maxPx": round(max(d), 2), "meanPx": round(sum(d) / len(d), 2)}


def validate(name):
    clip = VALIDATION[name]
    mask = ROOT / SEGMENT_DIR / name / "mask.webm"
    if not mask.is_file():
        raise FileNotFoundError(f"no SAM 2 mask for {name} at {mask}: run the segment job first")
    out = ROOT / VALIDATE_DIR / name
    report = compare_masks.compare(mask, ROOT / clip["reference"], ROOT / clip["object"], out)
    sam2_scene = prepare_scene(clip, mask, out / "scene-sam2")
    manual_scene = prepare_scene(clip, ROOT / clip["reference"], out / "scene-manual")
    sidecar = mask.with_suffix(".json")
    meta = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    size = (report["video"]["width"], report["video"]["height"])
    return {
        "clip": name, "frames": report["video"]["frames"], "model": meta.get("model"), "prompt": meta.get("prompt"),
        "device": meta.get("device"), "segmentSeconds": meta.get("elapsedSeconds"),
        "iou": report["iou"], "anchorDriftPx": report["anchorDriftPx"], "anchorDyPx": report["anchorDyPx"],
        "candidateEmptyFrames": report["candidateEmptyFrames"], "reviewFrames": meta.get("review"),
        "preparedAnchorTrackDifference": anchor_track_difference(sam2_scene, manual_scene, size),
        "preparedReferenceHeight": {"sam2": sam2_scene["object"]["referenceHeight"],
                                    "manual": manual_scene["object"]["referenceHeight"]},
        "report": str((out / "report.json").relative_to(ROOT)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="*", default=list(VALIDATION), choices=list(VALIDATION))
    a = ap.parse_args()
    results, failures = [], {}
    for name in a.clips:
        try:
            results.append(validate(name))
            r = results[-1]
            print(f"{name}: IoU mean {r['iou']['mean']} min {r['iou']['min']} | anchor drift median "
                  f"{r['anchorDriftPx']['median']} px max {r['anchorDriftPx']['max']} px", flush=True)
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            failures[name] = str(error)
            print(f"{name}: FAILED {error}", file=sys.stderr, flush=True)
    summary = {"clips": results, "failures": failures,
               "notes": ["Reference = DAVIS manual masks of the bundled clips; prompts from the reference box measure "
                         "tracking, not prompt choice", "Anchor = prepare.py bottom-strip contact heuristic"]}
    path = ROOT / VALIDATE_DIR / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
