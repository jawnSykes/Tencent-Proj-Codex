#!/usr/bin/env python3
"""Compare a generated mask video (e.g. SAM 2) against a reference mask (e.g. DAVIS manual masks).

    python tools/compare_masks.py box --reference ref-mask.webm [--frame 0]
        prints "--box X Y W H" for the reference object's bounds, a prompt for segment_sam2.py
    python tools/compare_masks.py compare --candidate mask.webm --reference ref-mask.webm \\
        --object object.webm --output artifacts/compare/dog

`compare` writes report.json with per-frame IoU and contact-anchor drift, using the bottom-strip
contact heuristic from prepare.py, the same one that places the object on the ground. It also
writes PNG overlays (reference in green, candidate in magenta) of the worst-IoU frames, the
largest-drift frame and the frame with the lowest feet. Prompting from the reference box measures
tracking quality, not how well a person picks a prompt.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import contact_anchor, mask_bounds, probe, sha256  # noqa: E402


def read_masks(path: Path):
    """Yield float32 alpha in [0, 1] per frame."""
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    finally:
        cap.release()


def reference_box(path: Path, frame: int = 0):
    for index, alpha in enumerate(read_masks(path)):
        if index == frame:
            bounds = mask_bounds(alpha)
            if bounds is None:
                raise ValueError(f"Reference mask frame {frame} is empty.")
            left, top, right, bottom = bounds
            return left, top, right - left, bottom - top
    raise ValueError(f"Reference mask has no frame {frame}.")


def iou(a: np.ndarray, b: np.ndarray):
    """IoU of two binary masks; None when both are empty (nothing to compare)."""
    union = np.logical_or(a, b).sum()
    return None if union == 0 else float(np.logical_and(a, b).sum() / union)


def anchor_px(alpha: np.ndarray):
    bounds = mask_bounds(alpha)
    if bounds is None:
        return None
    x, y = contact_anchor(alpha, bounds)
    return float(x * alpha.shape[1]), float(y * alpha.shape[0])


def overlay(frame, candidate, reference):
    """Object frame dimmed, reference boundary green, candidate boundary magenta, disagreement tinted."""
    out = (frame.astype(np.float32) * .6).astype(np.uint8)
    only_c, only_r = candidate & ~reference, reference & ~candidate
    out[only_c] = (.5 * out[only_c] + .5 * np.array([255, 0, 255])).astype(np.uint8)
    out[only_r] = (.5 * out[only_r] + .5 * np.array([0, 255, 0])).astype(np.uint8)
    for mask, colour in ((reference, (0, 255, 0)), (candidate, (255, 0, 255))):
        contours, _ = cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, colour, 1)
    return out


def summarize(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    arr = np.asarray(values, np.float64)
    return {"mean": round(float(arr.mean()), 4), "median": round(float(np.median(arr)), 4),
            "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4), "p90": round(float(np.percentile(arr, 90)), 4)}


def compare(candidate: Path, reference: Path, object_video: Path | None = None, output: Path | None = None,
            worst=3, threshold=.5) -> dict:
    c_info, r_info = probe(candidate), probe(reference)
    if (c_info["width"], c_info["height"], c_info["frames"]) != (r_info["width"], r_info["height"], r_info["frames"]) \
            or abs(c_info["fps"] - r_info["fps"]) > .01:
        raise ValueError(f"Candidate {c_info} and reference {r_info} differ in size, frame count or frame rate.")
    diag = float(np.hypot(r_info["width"], r_info["height"]))
    frames = []
    for index, (c_alpha, r_alpha) in enumerate(zip(read_masks(candidate), read_masks(reference))):
        c_bin, r_bin = c_alpha > threshold, r_alpha > threshold
        c_anchor, r_anchor = anchor_px(c_alpha), anchor_px(r_alpha)
        drift = None if c_anchor is None or r_anchor is None else float(np.hypot(c_anchor[0] - r_anchor[0], c_anchor[1] - r_anchor[1]))
        frames.append({"frame": index, "iou": None if (v := iou(c_bin, r_bin)) is None else round(v, 4),
                       "candidateEmpty": c_anchor is None, "referenceEmpty": r_anchor is None,
                       "anchorDriftPx": None if drift is None else round(drift, 2),
                       "anchorDx": None if drift is None else round(c_anchor[0] - r_anchor[0], 2),
                       "anchorDy": None if drift is None else round(c_anchor[1] - r_anchor[1], 2),
                       "referenceAnchorY": None if r_anchor is None else round(r_anchor[1], 2)})
    if len(frames) != r_info["frames"]:
        raise ValueError(f"Decoded {len(frames)} of {r_info['frames']} frames.")
    scored = [f for f in frames if f["iou"] is not None]
    drifts = [f for f in frames if f["anchorDriftPx"] is not None]
    picks = {f"worst-iou-{rank + 1}": f["frame"] for rank, f in enumerate(sorted(scored, key=lambda f: f["iou"])[:worst])}
    if drifts:
        picks["max-anchor-drift"] = max(drifts, key=lambda f: f["anchorDriftPx"])["frame"]
    feet = [f for f in frames if f["referenceAnchorY"] is not None]
    if feet:
        picks["lowest-feet"] = max(feet, key=lambda f: f["referenceAnchorY"])["frame"]
    report = {
        "candidate": str(candidate), "candidateSha256": sha256(candidate),
        "reference": str(reference), "referenceSha256": sha256(reference),
        "video": r_info, "threshold": threshold,
        "iou": summarize([f["iou"] for f in frames]),
        "anchorDriftPx": summarize([f["anchorDriftPx"] for f in frames]),
        "anchorDriftFractionOfDiagonal": summarize([None if f["anchorDriftPx"] is None else f["anchorDriftPx"] / diag for f in frames]),
        "anchorDyPx": summarize([f["anchorDy"] for f in frames]),
        "candidateEmptyFrames": [f["frame"] for f in frames if f["candidateEmpty"] and not f["referenceEmpty"]],
        "extraFrames": [f["frame"] for f in frames if f["referenceEmpty"] and not f["candidateEmpty"]],
        "overlayFrames": picks, "frames": frames,
        "notes": ["IoU at alpha > threshold; anchor = prepare.py bottom-strip contact heuristic, in source pixels",
                  "anchorDy > 0: the candidate's contact point is lower in the image than the reference's"],
    }
    if output:
        output.mkdir(parents=True, exist_ok=True)
        if object_video:
            write_overlays(object_video, candidate, reference, picks, output / "overlays", threshold)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def write_overlays(object_video, candidate, reference, picks, directory: Path, threshold):
    directory.mkdir(parents=True, exist_ok=True)
    wanted = {}
    for name, index in picks.items():
        wanted.setdefault(index, []).append(name)
    cap = cv2.VideoCapture(str(object_video))
    try:
        for index, (c_alpha, r_alpha) in enumerate(zip(read_masks(candidate), read_masks(reference))):
            ok, frame = cap.read()
            if not ok:
                break
            if index in wanted:
                image = overlay(frame, c_alpha > threshold, r_alpha > threshold)
                for name in wanted[index]:
                    cv2.imwrite(str(directory / f"{name}-frame{index:04d}.png"), image)
    finally:
        cap.release()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("box", help="print a --box prompt from a reference mask frame")
    b.add_argument("--reference", type=Path, required=True)
    b.add_argument("--frame", type=int, default=0)
    c = sub.add_parser("compare", help="per-frame IoU and contact-anchor drift")
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument("--reference", type=Path, required=True)
    c.add_argument("--object", type=Path, help="object video, for the PNG overlays")
    c.add_argument("--output", type=Path, help="directory for report.json and overlays/")
    c.add_argument("--worst", type=int, default=3)
    c.add_argument("--threshold", type=float, default=.5)
    a = p.parse_args(argv)
    try:
        if a.command == "box":
            print("--box " + " ".join(str(v) for v in reference_box(a.reference, a.frame)))
            return
        report = compare(a.candidate, a.reference, a.object, a.output, a.worst, a.threshold)
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    print(json.dumps({k: report[k] for k in ("iou", "anchorDriftPx", "anchorDyPx", "candidateEmptyFrames", "overlayFrames")}, indent=2))


if __name__ == "__main__":
    main()
