#!/usr/bin/env python3
"""Make a foreground mask video for `tools/prepare.py --method mask` with SAM 2.

You prompt one frame with a box and/or points. SAM 2's video predictor then tracks the object
forward to the end of the clip and, if the prompt frame is not the first, backward to frame 0.
The result is a grayscale VP8 WebM with the object's exact size, frame rate and frame count,
so prepare.py accepts it unchanged. A JSON sidecar lists the frames to review: empty masks
and sudden jumps in mask area.

    python tools/segment_sam2.py --object clip.webm --box 410 120 260 520 --output mask.webm
    python tools/prepare.py --method mask --mask mask.webm --object clip.webm ...

Offline-only: SAM 2 weights (Apache-2.0, `facebook/sam2.1-hiera-*`) download from the Hugging
Face Hub on first use and are never bundled. Needs requirements-segmentation.txt; the GPU
cluster flow is in docs/CLUSTER.md. The masks come from a model and can be wrong: inspect the
review frames, the feet/lower-body frames above all, before trusting the contact anchor.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import probe, sha256  # noqa: E402

DEFAULT_CHECKPOINT = "facebook/sam2.1-hiera-large"
SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"  # matches requirements-segmentation.txt
OBJECT_ID = 1


# ---------------------------------------------------------------- inputs

def build_prompt(info: dict, points=(), negative=(), box=None) -> dict:
    """Validate prompts in source pixels; return SAM 2's arrays (box as x0, y0, x1, y1)."""
    width, height = info["width"], info["height"]
    coords = [(float(x), float(y)) for x, y in points] + [(float(x), float(y)) for x, y in negative]
    for x, y in coords:
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"Point ({x:g}, {y:g}) is outside the {width}x{height} object frame.")
    if box is not None:
        x, y, w, h = (float(v) for v in box)
        if w < 2 or h < 2 or x < 0 or y < 0 or x + w > width or y + h > height:
            raise ValueError("--box X Y WIDTH HEIGHT must lie inside the object frame.")
        box = [x, y, x + w, y + h]
    if not coords and box is None:
        raise ValueError("Give at least one prompt: --box, --point, or both.")
    if not points and box is None:
        raise ValueError("Negative points alone do not select an object; add --point or --box.")
    prompt = {"box": box, "points": None, "labels": None}
    if coords:
        prompt["points"] = np.asarray(coords, np.float32)
        prompt["labels"] = np.asarray([1] * len(points) + [0] * len(negative), np.int32)
    return prompt


def extract_frames(video: Path, info: dict, dest: Path, quality=95) -> int:
    """Write <index>.jpg frames, which is the input SAM 2's video loader reads. Checks CFR timing as prepare.py does."""
    cap = cv2.VideoCapture(str(video))
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not math.isfinite(timestamp_ms) or abs(timestamp_ms - index * 1000 / info["fps"]) > max(5, 600 / info["fps"]):
                raise ValueError(f"Object frame {index} does not have the expected constant-frame-rate timestamp. Normalize timing with FFmpeg first.")
            if not cv2.imwrite(str(dest / f"{index:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
                raise ValueError(f"Cannot write frame {index} to {dest}.")
            index += 1
    finally:
        cap.release()
    if index != info["frames"]:
        raise ValueError(f"Decoded {index} of {info['frames']} object frames. Transcode to a constant-frame-rate browser format first.")
    return index


# ---------------------------------------------------------------- SAM 2

def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"


def load_predictor(checkpoint: str, device: str):
    from sam2.sam2_video_predictor import SAM2VideoPredictor
    return SAM2VideoPredictor.from_pretrained(checkpoint, device=device)


def checkpoint_hash(checkpoint: str):
    """Best effort: sha256 of the cached checkpoint file, for the sidecar."""
    try:
        from huggingface_hub import hf_hub_download
        from sam2.build_sam import HF_MODEL_ID_TO_FILENAMES
        _, filename = HF_MODEL_ID_TO_FILENAMES[checkpoint]
        return sha256(hf_hub_download(checkpoint, filename))
    except Exception:  # an offline cache miss or an unknown id must not fail a finished run
        return None


def _to_numpy(value):
    return value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def track(predictor, frames_dir: Path, prompt: dict, prompt_frame: int, frames: int,
          offload=False, autocast=contextlib.nullcontext) -> list:
    """Run the video predictor; return one bool HxW mask per frame, in frame order."""
    masks = [None] * frames
    with autocast():
        state = predictor.init_state(video_path=str(frames_dir), offload_video_to_cpu=offload, offload_state_to_cpu=offload)
        predictor.add_new_points_or_box(state, frame_idx=prompt_frame, obj_id=OBJECT_ID,
                                        points=prompt["points"], labels=prompt["labels"], box=prompt["box"])
        passes = [False] + ([True] if prompt_frame > 0 else [])
        for reverse in passes:
            for index, obj_ids, logits in predictor.propagate_in_video(state, start_frame_idx=prompt_frame, reverse=reverse):
                row = list(obj_ids).index(OBJECT_ID)
                masks[index] = _to_numpy(logits[row]).reshape(logits.shape[-2:]) > 0  # logits: foreground where > 0
    missing = [i for i, mask in enumerate(masks) if mask is None]
    if missing:
        raise ValueError(f"SAM 2 returned no mask for {len(missing)} frame(s), first {missing[0]}.")
    return masks


# ---------------------------------------------------------------- outputs

def soften(mask: np.ndarray, feather: float) -> np.ndarray:
    """Binary mask -> uint8 alpha with a slight Gaussian feather on the edge (sigma in pixels)."""
    alpha = mask.astype(np.float32)
    if feather > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), feather)
    return np.uint8(np.clip(alpha * 255 + .5, 0, 255))


def write_mask(path: Path, masks: list, info: dict, feather: float):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), info["fps"], (info["width"], info["height"]))
    if not writer.isOpened():
        raise ValueError("This OpenCV build cannot encode VP8 WebM masks. Install the pinned wheel with FFmpeg support.")
    try:
        for mask in masks:
            if mask.shape != (info["height"], info["width"]):
                raise ValueError(f"Mask shape {mask.shape} does not match the {info['width']}x{info['height']} object.")
            writer.write(cv2.cvtColor(soften(mask, feather), cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    written = probe(path)
    if (written["width"], written["height"], written["frames"]) != (info["width"], info["height"], info["frames"]) or abs(written["fps"] - info["fps"]) > .01:
        raise ValueError(f"Written mask {written} does not match the object video {info}.")


def review(areas: list, jump=.35) -> dict:
    """Frames worth a look: empty masks, and area changes beyond `jump` (relative) from the previous frame."""
    empty = [i for i, a in enumerate(areas) if a == 0]
    jumps = [i for i in range(1, len(areas))
             if max(areas[i], areas[i - 1]) > 0 and abs(areas[i] - areas[i - 1]) / max(areas[i], areas[i - 1]) > jump]
    return {"emptyFrames": empty, "areaJumpFrames": jumps, "areaJumpThreshold": jump}


def segment(args, predictor=None) -> dict:
    """Whole tool; `predictor` is injectable for tests (anything with SAM 2's video-predictor methods)."""
    started = time.perf_counter()
    if not args.object.is_file():
        raise ValueError(f"Missing input: {args.object}")
    if args.output.suffix.lower() != ".webm":
        raise ValueError("--output must be a .webm file (prepare.py reads VP8 WebM masks).")
    info = probe(args.object)
    if info["fps"] > 240:
        raise ValueError("Unreliable or variable-frame-rate metadata. Transcode to constant-frame-rate WebM/MP4 first.")
    if not 0 <= args.prompt_frame < info["frames"]:
        raise ValueError(f"--prompt-frame must be in 0..{info['frames'] - 1}.")
    prompt = build_prompt(info, args.point or (), args.negative_point or (), args.box)
    device = resolve_device(args.device) if predictor is None else args.device
    sidecar = args.sidecar or args.output.with_suffix(".json")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    settings = {"model": args.checkpoint, "feather": args.feather, "objectSha256": sha256(args.object),
                "prompt": {"frame": args.prompt_frame, "box": prompt["box"],
                           "points": [list(map(float, p)) for p in (args.point or [])],
                           "negativePoints": [list(map(float, p)) for p in (args.negative_point or [])]}}
    if args.resume and sidecar.is_file() and args.output.is_file():
        previous = json.loads(sidecar.read_text())
        if all(previous.get(k) == v for k, v in settings.items()) and previous.get("maskSha256") == sha256(args.output):
            print(json.dumps({"mask": str(args.output), "skipped": "outputs match the inputs and settings (--resume)"}, indent=2))
            return previous

    work = Path(tempfile.mkdtemp(prefix="sam2-frames-", dir=args.work_dir))
    try:
        extract_frames(args.object, info, work)
        autocast = contextlib.nullcontext
        if predictor is None:
            predictor = load_predictor(args.checkpoint, device)
            if device == "cuda":
                import torch
                autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731  (as in the SAM 2 README)
        masks = track(predictor, work, prompt, args.prompt_frame, info["frames"], args.offload, autocast)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    write_mask(args.output, masks, info, args.feather)
    areas = [int(m.sum()) for m in masks]
    report = {
        "tool": "tools/segment_sam2.py", **settings, "sam2Commit": SAM2_COMMIT,
        "checkpointSha256": checkpoint_hash(args.checkpoint) if args.checkpoint else None,
        "device": device, "offload": args.offload, "object": info,
        "mask": str(args.output), "maskSha256": sha256(args.output),
        "maskArea": areas, "maskAreaFraction": [round(a / (info["width"] * info["height"]), 6) for a in areas],
        "review": review(areas, args.jump),
        "elapsedSeconds": round(time.perf_counter() - started, 3),
        "notes": ["Model output, not ground truth: inspect review frames and the feet before relying on the contact anchor."],
    }
    sidecar.write_text(json.dumps(report, indent=2) + "\n")
    summary = {"mask": str(args.output), "sidecar": str(sidecar), "frames": info["frames"],
               "emptyFrames": len(report["review"]["emptyFrames"]), "areaJumpFrames": len(report["review"]["areaJumpFrames"]),
               "elapsedSeconds": report["elapsedSeconds"]}
    print(json.dumps(summary, indent=2))
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--object", type=Path, required=True, help="foreground source video (constant frame rate)")
    p.add_argument("--output", type=Path, required=True, help="mask .webm to write")
    p.add_argument("--box", nargs=4, type=float, metavar=("X", "Y", "WIDTH", "HEIGHT"), help="box around the object, source pixels")
    p.add_argument("--point", nargs=2, type=float, action="append", metavar=("X", "Y"), help="point on the object (repeatable)")
    p.add_argument("--negative-point", nargs=2, type=float, action="append", metavar=("X", "Y"), help="point not on the object (repeatable)")
    p.add_argument("--prompt-frame", type=int, default=0, help="frame the prompts refer to (default 0)")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Hugging Face id, e.g. facebook/sam2.1-hiera-small for quick runs")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--offload", action="store_true", help="keep frames and tracking state in CPU RAM (long clips on small GPUs)")
    p.add_argument("--feather", type=float, default=1.0, help="edge feather sigma in pixels (0 = hard binary mask)")
    p.add_argument("--jump", type=float, default=.35, help="relative area change that flags a frame for review")
    p.add_argument("--sidecar", type=Path, help="report JSON (default: next to --output)")
    p.add_argument("--resume", action="store_true", help="skip the run when the mask and sidecar already match these inputs and settings")
    p.add_argument("--work-dir", type=Path, help="where to put the temporary JPEG frames (default: system temp)")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        segment(args)
    except ValueError as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()
