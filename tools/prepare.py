#!/usr/bin/env python3
"""Prepare a browser-loadable scene with chroma, tracked GrabCut, or supplied masks.

All inference/refinement runs offline. Memory use is bounded by a few video frames.
This is a public-component baseline, not a claim of general video matting quality.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np


def probe(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot decode video: {path}")
    info = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    if not info["width"] or not info["height"] or not math.isfinite(info["fps"]) or info["fps"] <= 0 or info["frames"] <= 0:
        raise ValueError(f"Video metadata is invalid: {path}")
    info["duration"] = info["frames"] / info["fps"]
    return info


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def chroma_alpha(bgr, color_rgb, tolerance, softness):
    rgb = bgr[..., ::-1].astype(np.float32) / 255
    matrix = np.array([[-.168736, -.331264, .5], [.5, -.418688, -.081312]], np.float32)
    delta = rgb @ matrix.T - np.asarray(color_rgb, np.float32) @ matrix.T
    distance = np.linalg.norm(delta, axis=2)
    t = np.clip((distance - tolerance) / max(softness, .001), 0, 1)
    return t * t * (3 - 2 * t)


def warp_previous(current_gray, previous_gray, previous_alpha):
    """Backward flow: each current pixel samples the previous frame's alpha."""
    flow = cv2.calcOpticalFlowFarneback(current_gray, previous_gray, None, .5, 3, 19, 3, 5, 1.2, 0)
    y, x = np.indices(current_gray.shape, dtype=np.float32)
    maps = (x + flow[..., 0], y + flow[..., 1])
    warped = cv2.remap(previous_alpha, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    gray = cv2.remap(previous_gray, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    confidence = np.exp(-np.abs(gray.astype(np.float32) - current_gray) / 15)
    return warped, confidence


def refine_temporally(alpha, warped, confidence, weight):
    # Reject large mask disagreements rather than leaving a trail behind moving boundaries.
    agree = np.abs(alpha - warped) < .35
    blend = weight * confidence * agree
    return (alpha * (1 - blend) + warped * blend).astype(np.float32)


def mask_bounds(alpha):
    binary = np.uint8(alpha > .5)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= max(3, alpha.size * .0001)]
    if not keep:
        return None
    boxes = stats[keep]
    left = int(boxes[:, 0].min()); top = int(boxes[:, 1].min())
    right = int((boxes[:, 0] + boxes[:, 2]).max()); bottom = int((boxes[:, 1] + boxes[:, 3]).max())
    return left, top, right, bottom


def contact_anchor(alpha, bounds):
    """Use the bottom support strip, so arm/head animation cannot move the feet."""
    left, top, right, bottom = bounds
    strip_top = max(top, bottom - max(2, round((bottom - top) * .04)))
    weights = alpha[strip_top:bottom, left:right].copy()
    weights[weights < .5] = 0
    mass = weights.sum(axis=0)
    x = float(np.sum((np.arange(left, right) + .5) * mass) / max(float(mass.sum()), 1e-8))
    return np.array([x / alpha.shape[1], bottom / alpha.shape[0]], np.float64)


class GrabCutTracker:
    def __init__(self, roi):
        self.roi = roi
        self.background = np.zeros((1, 65), np.float64)
        self.foreground = np.zeros((1, 65), np.float64)

    def segment(self, frame, prior=None):
        mask = np.zeros(frame.shape[:2], np.uint8)
        if prior is None:
            self.background.fill(0); self.foreground.fill(0)
            cv2.grabCut(frame, mask, self.roi, self.background, self.foreground, 5, cv2.GC_INIT_WITH_RECT)
        else:
            binary = np.uint8(prior > .5)
            dilated = cv2.dilate(binary, np.ones((15, 15), np.uint8))
            eroded = cv2.erode(binary, np.ones((5, 5), np.uint8))
            mask[dilated > 0] = cv2.GC_PR_BGD
            mask[binary > 0] = cv2.GC_PR_FGD
            mask[eroded > 0] = cv2.GC_FGD
            if not np.any(eroded):
                return self.segment(frame)
            cv2.grabCut(frame, mask, None, self.background, self.foreground, 2, cv2.GC_INIT_WITH_MASK)
        alpha = np.float32((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD))
        return cv2.GaussianBlur(alpha, (3, 3), .6)


def prepare(args):
    started = time.perf_counter()
    for source in [args.background, args.object]:
        if not source.is_file():
            raise ValueError(f"Missing input: {source}")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory must be empty. Choose a new directory to preserve previous work.")
    bg_info, obj_info = probe(args.background), probe(args.object)
    if obj_info["fps"] > 240 or bg_info["fps"] > 240:
        raise ValueError("Unreliable or variable-frame-rate metadata. First transcode both sources to constant-frame-rate WebM/MP4 with FFmpeg (see README).")
    width, height = obj_info["width"], obj_info["height"]
    if args.method == "mask" and not args.mask:
        raise ValueError("--method mask requires --mask.")
    if args.mask:
        info = probe(args.mask)
        if (info["width"], info["height"]) != (width, height) or abs(info["fps"] - obj_info["fps"]) > .01 or info["frames"] != obj_info["frames"]:
            raise ValueError("Mask frame count, dimensions, and frame rate must match the object video.")
    roi = args.roi
    if args.method == "grabcut":
        if not roi:
            raise ValueError("GrabCut requires --roi X Y WIDTH HEIGHT in source pixels.")
        x, y, w, h = roi
        if min(x, y) < 0 or min(w, h) < 2 or x + w > width or y + h > height or w * h >= width * height:
            raise ValueError("ROI must be inside the object frame and leave some known background.")
    args.output.mkdir(parents=True, exist_ok=True)
    mask_path = args.output / "mask.webm"
    writer = cv2.VideoWriter(str(mask_path), cv2.VideoWriter_fourcc(*"VP80"), obj_info["fps"], (width, height))
    if not writer.isOpened():
        raise ValueError("This OpenCV build cannot encode VP8 WebM masks. Install the pinned wheel with FFmpeg support.")
    source = cv2.VideoCapture(str(args.object))
    masks = cv2.VideoCapture(str(args.mask)) if args.method == "mask" else None
    tracker = GrabCutTracker(tuple(roi)) if args.method == "grabcut" else None
    anchors, heights, cuts = [], [], []
    previous_gray = previous_alpha = smoothed_anchor = None
    index = 0; missing = 0
    try:
        while True:
            ok, frame = source.read()
            if not ok:
                break
            timestamp_ms = source.get(cv2.CAP_PROP_POS_MSEC)
            if not math.isfinite(timestamp_ms) or abs(timestamp_ms - index * 1000 / obj_info["fps"]) > max(5, 600 / obj_info["fps"]):
                raise ValueError(f"Object frame {index} does not have the expected constant-frame-rate timestamp. Normalize object and mask timing with FFmpeg first.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cut = previous_gray is not None and float(np.mean(cv2.absdiff(cv2.resize(gray, (64, 64)), cv2.resize(previous_gray, (64, 64))))) > 55
            if cut:
                cuts.append(index / obj_info["fps"]); previous_gray = previous_alpha = smoothed_anchor = None
            warped = confidence = None
            if previous_alpha is not None and (args.temporal > 0 or tracker):
                warped, confidence = warp_previous(gray, previous_gray, previous_alpha)
            if args.method == "chroma":
                color = [int(args.key_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
                alpha = chroma_alpha(frame, color, args.tolerance, args.softness)
            elif args.method == "grabcut":
                alpha = tracker.segment(frame, warped)
            else:
                ok, mask = masks.read()
                if not ok:
                    raise ValueError(f"Mask ended before object frame {index}.")
                alpha = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
            if warped is not None and args.temporal > 0:
                alpha = refine_temporally(alpha, warped, confidence, args.temporal)
            bounds = mask_bounds(alpha)
            if bounds:
                left, top, right, bottom = bounds
                target = contact_anchor(alpha, bounds)
                # Exponential filter in seconds, independent of source FPS.
                amount = 1 - math.exp(-1 / (obj_info["fps"] * args.anchor_smoothing)) if args.anchor_smoothing else 1
                smoothed_anchor = target if smoothed_anchor is None else smoothed_anchor + amount * (target - smoothed_anchor)
                heights.append((bottom - top) / height)
            else:
                missing += 1
            anchor = smoothed_anchor if smoothed_anchor is not None else np.array([.5, .95])
            anchors.append([round(index / obj_info["fps"], 6), round(float(anchor[0]), 6), round(float(anchor[1]), 6)])
            byte = np.uint8(np.clip(alpha * 255, 0, 255))
            writer.write(cv2.cvtColor(byte, cv2.COLOR_GRAY2BGR))
            previous_gray, previous_alpha = gray, alpha
            index += 1
    finally:
        source.release(); writer.release()
        if masks is not None:
            masks.release()
    if not heights or missing > index * .2:
        raise ValueError(f"Extraction failed on {missing}/{index} frames. Adjust the key/ROI or supply a better mask. Incomplete output is retained for diagnosis.")
    if index != obj_info["frames"]:
        raise ValueError(f"Decoded {index} of {obj_info['frames']} object frames. Transcode the input to a constant-frame-rate browser format before preparation.")
    for source_path, name in [(args.background, "background"), (args.object, "object")]:
        shutil.copy2(source_path, args.output / (name + source_path.suffix.lower()))
    short = args.short_side
    aspect = bg_info["width"] / bg_info["height"]
    output = {"width": round(short * max(aspect, 1)), "height": round(short * max(1 / aspect, 1))}
    scene = {
        "version": 1, "name": args.name, "output": output,
        "camera": {"height": args.camera_height, "distance": args.camera_distance, "targetZ": 0, "fov": args.fov},
        "object": {"height": args.height, "referenceHeight": round(float(np.median(heights)), 6),
                   "anchor": anchors[0][1:], "anchors": anchors, "position": [0, 0], "speed": 1.8},
        "extraction": "mask",
        "playback": {"duration": min(bg_info["duration"], obj_info["duration"]), "loop": False},
        "media": {"background": "background" + args.background.suffix.lower(), "object": "object" + args.object.suffix.lower(), "mask": "mask.webm"},
        "preparation": {
            "method": args.method, "implementation": "OpenCV public-component baseline", "opencv": cv2.__version__, "numpy": np.__version__,
            "temporalWeight": args.temporal, "anchorSmoothingSeconds": args.anchor_smoothing, "keyColor": args.key_color,
            "tolerance": args.tolerance, "softness": args.softness, "roi": roi, "cutsSeconds": cuts,
            "background": bg_info, "object": obj_info, "framesProcessed": index, "missingMaskFrames": missing,
            "inputHashes": {"background": sha256(args.background), "object": sha256(args.object)},
            "elapsedSeconds": round(time.perf_counter() - started, 3),
            "timingScope": "Offline preparation; excluded from browser runtime measurements.",
            "assumptions": ["Constant-frame-rate input; object timestamps checked", "Static calibrated destination camera", "Bottom-strip centroid is a contact-anchor heuristic; inspect and correct for the actual object"],
        },
    }
    if args.depth:
        if not args.depth.is_file():
            raise ValueError(f"Missing depth asset: {args.depth}")
        depth_name = "depth" + args.depth.suffix.lower()
        shutil.copy2(args.depth, args.output / depth_name)
        scene["media"]["depth"] = depth_name
        scene["occlusion"] = {"near": args.depth_near, "far": args.depth_far, "enabled": True, "softness": .06}
    (args.output / "scene.json").write_text(json.dumps(scene, indent=2) + "\n")
    print(json.dumps({"scene": str(args.output / "scene.json"), "frames": index, "elapsedSeconds": scene["preparation"]["elapsedSeconds"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", type=Path, required=True)
    parser.add_argument("--object", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", default="Prepared scene")
    parser.add_argument("--method", choices=["chroma", "grabcut", "mask"], default="chroma")
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--key-color", default="#0dcc2e")
    parser.add_argument("--tolerance", type=float, default=.22)
    parser.add_argument("--softness", type=float, default=.16)
    parser.add_argument("--temporal", type=float, default=.65)
    parser.add_argument("--anchor-smoothing", type=float, default=.08)
    parser.add_argument("--height", type=float, default=1.9)
    parser.add_argument("--camera-height", type=float, default=3)
    parser.add_argument("--camera-distance", type=float, default=8)
    parser.add_argument("--fov", type=float, default=45)
    parser.add_argument("--short-side", type=int, default=720)
    parser.add_argument("--depth", type=Path)
    parser.add_argument("--depth-near", type=float, default=1)
    parser.add_argument("--depth-far", type=float, default=30)
    args = parser.parse_args()
    try:
        if len(args.key_color) != 7 or args.key_color[0] != "#":
            raise ValueError("Key color must be #RRGGBB.")
        int(args.key_color[1:], 16)
        if not 0 <= args.temporal <= 1 or not 0 <= args.tolerance <= 1 or not 0 < args.softness <= 1 or not 0 <= args.anchor_smoothing <= 10:
            raise ValueError("Invalid temporal, key, or anchor-smoothing setting.")
        if args.short_side < 720 or args.height <= 0 or args.camera_height <= 0 or args.camera_distance <= 0 or not 10 <= args.fov <= 120:
            raise ValueError("Output short side must be at least 720 and camera/object settings must be valid.")
        if args.depth_near <= 0 or args.depth_far <= args.depth_near:
            raise ValueError("Depth range must be positive and increasing.")
        prepare(args)
    except (ValueError, OSError, cv2.error) as error:
        print(f"Preparation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
