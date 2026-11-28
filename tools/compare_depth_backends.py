#!/usr/bin/env python3
"""Compare MoGe-2 and Depth Pro 2 as calibration backends for one static-camera background video.

For each backend, the same ground-plane fit as tools/calibrate_background.py runs on:
  * the temporal-median frame (what calibrate_background.py uses);
  * --frames individual frames spread through the clip (stability: a static camera should give near-constant numbers);
  * a window of --video-frames consecutive frames from the middle of the clip: MoGe-2 frame by frame, Depth Pro 2 with
    infer_video (one focal per clip, by design);
  * Depth Pro 2 only: infer_video on the spread single frames as one clip ("frames, clip"), the like-for-like
    stability test of its video mode across the whole clip.
Reported per result: focal length (px) and vertical fov, camera height, pitch, roll, ground inliers, median ground error.
With --homography (VIRAT img2world), a similarity fit between the calibrated ground and the homography's ground gives a
scale factor (1 = same metric scale) and a residual relative to the point spread (shape agreement). VIRAT homographies
are rough; treat this as a sanity check only.

Writes <out>/report.json, <out>/summary.md and per-backend previews of the median frame (depth, ground inliers).
Needs requirements-calibration.txt and requirements-depthpro2.txt; on the cluster, tools/slurm/depth.sbatch runs it.

    python tools/compare_depth_backends.py BACKGROUND.mp4 --id autumn-park [--homography H.txt] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_background as cb  # noqa: E402

ROOT = cb.ROOT
METRICS = ("focal_px", "fov", "height", "pitch", "roll", "ground_inliers", "ground_error")


# ---------------------------------------------------------------- frames

def read_frames(path: Path, indices) -> list:
    """RGB uint8 frames at these indices (sequential reads where they are consecutive)."""
    cap = cv2.VideoCapture(str(path))
    frames, position = [], None
    for index in indices:
        if position != index:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"cannot decode frame {index} of {path}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        position = index + 1
    cap.release()
    return frames


def spread_indices(total: int, count: int) -> list:
    """`count` frame indices spread through the clip, avoiding the first and last 5%."""
    lo, hi = int(0.05 * total), max(int(0.95 * total) - 1, int(0.05 * total))
    return sorted(set(np.linspace(lo, hi, num=max(1, count)).round().astype(int).tolist()))


def window_indices(total: int, count: int, stride: int) -> list:
    start = max(0, total // 2 - count * stride // 2)
    return [i for i in range(start, start + count * stride, stride) if i < total]


# ---------------------------------------------------------------- metrics

def summarise_fit(fit: dict, image_height: int) -> dict:
    camera = fit["camera"]
    return {"focal_px": float(fit["K"][1, 1] * image_height), "fov": camera["fov"], "height": camera["height"],
            "pitch": camera["pitch"], "roll": camera["roll"], "ground_inliers": int(fit["ground"].sum()),
            "ground_error": fit["ground_error"]}


def calibrate_geometry(geometry: dict, seed: int, ground_top: float) -> tuple[dict | None, dict]:
    """(fit or None, summary or {"error": ...}); a failed fit is a result, not a crash."""
    try:
        fit = cb.estimate_calibration(geometry, np.random.default_rng(seed), ground_top)
    except SystemExit as error:
        return None, {"error": str(error)}
    return fit, summarise_fit(fit, geometry["points"].shape[0])


def spread(results: list) -> dict:
    """mean / std / min / max of each metric over the successful results, plus the failure count."""
    good = [r for r in results if "error" not in r]
    out = {"count": len(good), "failed": len(results) - len(good)}
    for key in METRICS:
        values = np.array([r[key] for r in good], float)
        values = values[np.isfinite(values)]
        if len(values):
            out[key] = {"mean": float(values.mean()), "std": float(values.std()), "min": float(values.min()),
                        "max": float(values.max())}
    return out


def similarity_fit(source: np.ndarray, target: np.ndarray) -> dict:
    """Least-squares 2-D similarity target ~ s R source + t (Umeyama), reflection allowed because the homography's world
    axes may be mirrored. Returns scale, rms residual (target units) and the residual relative to the target spread."""
    best = None
    mu_s, mu_t = source.mean(0), target.mean(0)
    a, b = source - mu_s, target - mu_t
    var_s = (a ** 2).sum() / len(a)
    u, sv, vt = np.linalg.svd(b.T @ a / len(a))
    for D in (np.diag([1.0, 1.0]), np.diag([1.0, -1.0])):
        R = u @ D @ vt
        s = float(np.trace(np.diag(sv) @ D) / var_s)
        rms = float(np.sqrt((((s * a @ R.T) - b) ** 2).sum(1).mean()))
        if best is None or rms < best["rms"]:
            best = {"scale": s, "rms": rms, "reflected": bool(np.linalg.det(R) < 0)}
    best["relative_rms"] = best["rms"] / float(np.sqrt((b ** 2).sum(1).mean()))
    return best


def homography_check(fit: dict, homography: np.ndarray, rng: np.random.Generator, samples=3000) -> dict:
    """Calibrated ground (app x, z via unproject_ground, as the app places the subject) vs the homography's ground."""
    H, W = fit["ground"].shape
    size = cb.output_size(W, H)
    ys, xs = np.nonzero(fit["ground"])
    pick = rng.choice(len(ys), min(samples, len(ys)), replace=False)
    ours, world = [], []
    for y, x in zip(ys[pick], xs[pick]):
        g = cb.unproject_ground(((x + 0.5) / W, (y + 0.5) / H), fit["camera"], size)
        w = homography @ np.array([x + 0.5, y + 0.5, 1.0])
        if g is not None and abs(w[2]) > 1e-12:
            ours.append(g)
            world.append(w[:2] / w[2])
    if len(ours) < 10:
        return {"error": "too few ground pixels map through both"}
    result = similarity_fit(np.array(ours), np.array(world))
    result["points"] = len(ours)
    return result


# ---------------------------------------------------------------- previews

def save_previews(out: Path, name: str, rgb: np.ndarray, geometry: dict, fit: dict | None):
    z = geometry["points"][..., 2].astype(np.float64)
    valid = geometry["mask"].astype(bool) & np.isfinite(z) & (z > 0)
    inverse = np.zeros_like(z)
    inverse[valid] = 1.0 / z[valid]
    if valid.any():
        lo, hi = np.percentile(inverse[valid], [1, 99])
        inverse = np.clip((inverse - lo) / max(hi - lo, 1e-9), 0, 1)
    depth = cv2.applyColorMap((inverse * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    depth[~valid] = 0
    half = (rgb.shape[1] // 2, rgb.shape[0] // 2)
    cv2.imwrite(str(out / f"{name}-depth.jpg"), cv2.resize(depth, half, interpolation=cv2.INTER_AREA))
    if fit is not None:
        overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        overlay[fit["ground"]] = (0.5 * overlay[fit["ground"]] + (0, 127, 0)).astype(np.uint8)
        cv2.imwrite(str(out / f"{name}-ground.jpg"), cv2.resize(overlay, half, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- report

def format_summary(report: dict) -> str:
    lines = [f"# Depth backends on {report['id']}", "",
             f"{report['source']['name']}: {report['source']['width']}x{report['source']['height']}, "
             f"{report['source']['frames']} frames. Single frames: {report['frames']}. Device {report['device']}.", "",
             "| backend | input | n | focal px | fov deg | height m | pitch deg | roll deg | inliers | ground err m | s/frame |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]

    def cell(stats, key, digits):
        if key not in stats:
            return "-"
        s = stats[key]
        return f"{s['mean']:.{digits}f} ± {s['std']:.{digits}f}" if stats["count"] > 1 else f"{s['mean']:.{digits}f}"

    for name, backend in report["backends"].items():
        if "error" in backend:
            lines.append(f"| {name} | - | - | {backend['error']} |" + " |" * 8)
            continue
        median = backend["median"]
        rows = [("median", {"count": 1 if "error" not in median else 0, "failed": int("error" in median),
                            **{k: {"mean": median[k], "std": 0.0} for k in METRICS if k in median}},
                 backend.get("seconds_median"))]
        rows.append(("frames", backend["frames_spread"], backend.get("seconds_per_frame")))
        if "frames_clip_spread" in backend:
            rows.append(("frames, clip", backend["frames_clip_spread"], backend.get("seconds_per_frames_clip_frame")))
        if "video_spread" in backend:
            label = "window, clip" if backend.get("video_mode") == "infer_video" else "window"
            rows.append((label, backend["video_spread"], backend.get("seconds_per_video_frame")))
        for label, stats, seconds in rows:
            n = f"{stats['count']}" + (f" ({stats['failed']} failed)" if stats.get("failed") else "")
            lines.append(f"| {name} | {label} | {n} | {cell(stats, 'focal_px', 0)} | {cell(stats, 'fov', 2)} | "
                         f"{cell(stats, 'height', 2)} | {cell(stats, 'pitch', 2)} | {cell(stats, 'roll', 2)} | "
                         f"{cell(stats, 'ground_inliers', 0)} | {cell(stats, 'ground_error', 3)} | "
                         f"{'-' if seconds is None else f'{seconds:.2f}'} |")
    errors = sorted({r["error"] for b in report["backends"].values() if "error" not in b
                     for r in [b["median"], *b.get("frames", []), *b.get("frames_clip", []), *b.get("video", [])]
                     if "error" in r})
    if errors:
        lines += ["", "Failed fits: " + "; ".join(errors)]
    for name, backend in report["backends"].items():
        if "video_error" in backend:
            lines += ["", f"{name} infer_video failed: {backend['video_error']}"]
    checks = [(name, b["homography"]) for name, b in report["backends"].items() if "homography" in b]
    if checks:
        lines += ["", "Homography sanity check (median frame; VIRAT homographies are rough):", "",
                  "| backend | scale (1 = same metres) | relative residual | points |", "| --- | --- | --- | --- |"]
        for name, h in checks:
            if "error" in h:
                lines.append(f"| {name} | {h['error']} | | |")
            else:
                lines.append(f"| {name} | {h['scale']:.3f} | {h['relative_rms']:.3f} | {h['points']} |")
    peaks = [f"{name} {b['gpu_peak_gb']} GB" for name, b in report["backends"].items() if b.get("gpu_peak_gb")]
    if peaks:
        lines += ["", "Peak GPU memory: " + ", ".join(peaks)]
    lines += ["", "± is the standard deviation over the inputs: lower is more stable for a static camera. \"frames\" are "
              f"spread through the clip; \"window\" is {len(report.get('video_frames', []))} consecutive frames (about "
              "a second), which barely change. A \"clip\" row is Depth Pro 2 infer_video: one focal for all its frames."]
    return "\n".join(lines) + "\n"


def gpu_peak_gb(device: str):
    if device != "cuda":
        return None
    import torch

    peak = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    return round(peak, 2)


def clip_rows(infer_video, frames: list, indices: list, window: int, args, name: str) -> dict:
    """Depth Pro 2 infer_video over these frames -> {"results", "seconds"} or {"error"} (e.g. CUDA out of memory)."""
    t = time.time()
    try:
        predictions = infer_video(frames, window=window)
    except RuntimeError as error:
        print(f"{name}: infer_video failed ({error}); try a smaller --video-window")
        return {"error": str(error).splitlines()[0]}
    seconds = (time.time() - t) / max(1, len(frames))
    results = []
    for index, geometry in zip(indices, predictions):
        _, summary = calibrate_geometry(geometry, args.seed, args.ground_top)
        results.append({"frame": index, **summary})
    return {"results": results, "seconds": seconds}


def run_backend(name: str, loader, args, median: np.ndarray, frames: list, video: list, out: Path,
                homography) -> dict:
    started = time.time()
    try:
        infer, infer_video = loader()
    except (ImportError, SystemExit, FileNotFoundError, RuntimeError) as error:
        print(f"{name}: cannot load ({error})")
        return {"error": f"cannot load: {error}"}
    result = {"load_seconds": round(time.time() - started, 1)}
    print(f"{name}: loaded in {result['load_seconds']} s")

    t = time.time()
    geometry = infer(median)
    result["seconds_median"] = time.time() - t
    fit, result["median"] = calibrate_geometry(geometry, args.seed, args.ground_top)
    save_previews(out, name, median, geometry, fit)
    if homography is not None and fit is not None:
        result["homography"] = homography_check(fit, homography, np.random.default_rng(args.seed))
    del geometry, fit

    t, per_frame = time.time(), []
    for index, frame in zip(args.frame_indices, frames):
        _, summary = calibrate_geometry(infer(frame), args.seed, args.ground_top)
        per_frame.append({"frame": index, **summary})
    result["seconds_per_frame"] = (time.time() - t) / max(1, len(frames))
    result["frames"] = per_frame
    result["frames_spread"] = spread(per_frame)

    if infer_video is not None and len(frames) > 1:
        rows = clip_rows(infer_video, frames, args.frame_indices, len(frames), args, name)
        if "error" in rows:
            result["frames_clip_error"] = rows["error"]
        else:
            result["frames_clip"], result["seconds_per_frames_clip_frame"] = rows["results"], rows["seconds"]
            result["frames_clip_spread"] = spread(rows["results"])

    if video:
        if infer_video is None:   # per-frame baseline on the same consecutive frames
            t, per_frame = time.time(), []
            for index, frame in zip(args.video_indices, video):
                _, summary = calibrate_geometry(infer(frame), args.seed, args.ground_top)
                per_frame.append({"frame": index, **summary})
            rows = {"results": per_frame, "seconds": (time.time() - t) / max(1, len(video))}
            result["video_mode"] = "per-frame"
        else:
            rows = clip_rows(infer_video, video, args.video_indices, args.video_window, args, name)
            result["video_mode"] = "infer_video"
        if "error" in rows:
            result["video_error"] = rows["error"]
        else:
            result["video"], result["seconds_per_video_frame"] = rows["results"], rows["seconds"]
            result["video_spread"] = spread(rows["results"])
    result["gpu_peak_gb"] = gpu_peak_gb(args.resolved_device)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("background", help="static-camera background video")
    ap.add_argument("--id", help="name for the output folder and the cached median (default: from the file name)")
    ap.add_argument("--out", help="output folder (default artifacts/cluster/depth/<id>)")
    ap.add_argument("--backends", nargs="+", choices=["moge", "depthpro2"], default=["moge", "depthpro2"])
    ap.add_argument("--model", default=cb.DEFAULT_MODEL, help="MoGe-2 model")
    ap.add_argument("--depthpro2-size", choices=cb.DEPTHPRO2_SIZES, default=cb.DEFAULT_DEPTHPRO2)
    ap.add_argument("--frames", type=int, default=10, help="individual frames spread through the clip")
    ap.add_argument("--video-frames", type=int, default=32,
                    help="consecutive frames: MoGe-2 per frame, Depth Pro 2 infer_video (0: skip)")
    ap.add_argument("--video-window", type=int, default=16, help="infer_video window (upstream default 16)")
    ap.add_argument("--video-stride", type=int, default=1, help="frame step inside the video window")
    ap.add_argument("--samples", type=int, default=31, help="frames in the temporal median")
    ap.add_argument("--ground-top", type=float, default=0.45)
    ap.add_argument("--homography", help="VIRAT img2world homography (3 rows of 3 comma-separated values)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    source = Path(args.background).resolve()
    info = cb.video_info(source)
    scene_id = args.id or cb.slug(source.stem)
    out = Path(args.out) if args.out else ROOT / "artifacts" / "cluster" / "depth" / scene_id
    out.mkdir(parents=True, exist_ok=True)
    args.resolved_device = cb.pick_device(args.device)
    homography = np.loadtxt(args.homography, delimiter=",") if args.homography else None

    median_path = cb.CACHE / scene_id / "median.png"
    if median_path.exists():
        median = cv2.cvtColor(cv2.imread(str(median_path)), cv2.COLOR_BGR2RGB)
        print(f"median frame from {median_path.relative_to(ROOT)}")
    else:
        median = cb.median_frame(source, args.samples)
    if median.shape[:2] != (info["height"], info["width"]):
        raise SystemExit(f"cached median {median.shape[1]}x{median.shape[0]} does not match the video; delete {median_path}")
    cv2.imwrite(str(out / "median.jpg"), cv2.resize(cv2.cvtColor(median, cv2.COLOR_RGB2BGR),
                                                    (info["width"] // 2, info["height"] // 2), interpolation=cv2.INTER_AREA))
    args.frame_indices = spread_indices(info["frames"], args.frames)
    frames = read_frames(source, args.frame_indices)
    args.video_indices = window_indices(info["frames"], args.video_frames, args.video_stride) if args.video_frames else []
    video = read_frames(source, args.video_indices)

    loaders = {"moge": lambda: (cb.load_moge(args.model, args.device), None),
               "depthpro2": lambda: cb.load_depthpro2(args.depthpro2_size, args.device)}
    names = {"moge": "moge2", "depthpro2": f"depthpro2-{args.depthpro2_size}"}
    report = {"id": scene_id, "source": {"name": source.name, **{k: info[k] for k in ("width", "height", "fps", "frames")}},
              "device": args.resolved_device, "host": platform.node(), "frames": args.frame_indices,
              "video_frames": args.video_indices, "video_window": args.video_window,
              "models": {"moge": args.model, "depthpro2": f"depthpro2-{args.depthpro2_size}"},
              "homography": Path(args.homography).name if args.homography else None, "backends": {}}
    started = time.time()
    for backend in args.backends:
        report["backends"][names[backend]] = run_backend(names[backend], loaders[backend], args, median, frames,
                                                         video, out, homography)
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")   # partial results survive a crash
    report["seconds"] = round(time.time() - started, 1)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = format_summary(report)
    (out / "summary.md").write_text(summary)
    print(summary)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
