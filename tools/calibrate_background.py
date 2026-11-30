#!/usr/bin/env python3
"""Calibrate a user-supplied static-camera background video into a local scene.

Pipeline: temporal median of sampled frames (removes passers-by) -> MoGe-2 point map,
normals and intrinsics -> automatic ground selection (dominant upward normal in the
lower image, or --ground-polygon) -> RANSAC plane -> the app's camera
{height, distance, targetZ, fov, roll, pitch} -> a still depth layer of geometry standing
above the ground -> a looping 720p WebM segment, poster and scene.json paired with a
bundled subject -> web/assets/local-scenes/catalog.json.

The output folder is git-ignored and excluded from builds and handoffs: user footage
is not redistributed. Depth/scale come from a monocular estimate and are approximate.

Needs numpy, opencv, imageio-ffmpeg, and (for estimation) torch + MoGe-2;
see requirements-calibration.txt.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
LOCAL = WEB / "assets" / "local-scenes"
CACHE = ROOT / "scenes" / "calibration"
SUBJECTS = {  # bundled subject -> example manifest it is copied from
    "dog": "court-dog",
    "camel": "enclosure-camel",
    "performer": "enclosure-performer",
}
DEFAULT_MODEL = "Ruicheng/moge-2-vitl-normal"


# ---------------------------------------------------------------- frames and MoGe

def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    info = dict(width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                fps=float(cap.get(cv2.CAP_PROP_FPS)) or 30.0, frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    if info["frames"] <= 0 or info["width"] <= 0:
        raise SystemExit(f"{path} has no readable frames")
    info["duration"] = info["frames"] / info["fps"]
    return info


def median_frame(path: Path, samples: int) -> np.ndarray:
    """Per-pixel temporal median of evenly spaced frames (RGB uint8)."""
    info = video_info(path)
    cap = cv2.VideoCapture(str(path))
    frames = []
    for index in np.linspace(0, info["frames"] - 1, num=min(samples, info["frames"])).round().astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise SystemExit(f"no frames could be decoded from {path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def pick_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load_moge(model_name: str, device: str):
    """A callable rgb -> run_moge's dict, with the model loaded once (comparison runs reuse it per frame)."""
    import torch
    from moge.model.v2 import MoGeModel

    device = pick_device(device)
    model = MoGeModel.from_pretrained(model_name).to(device).eval()

    def infer(rgb: np.ndarray) -> dict:
        image = torch.tensor(rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)
        started = time.time()
        with torch.no_grad():
            output = model.infer(image, use_fp16=device == "cuda")
        print(f"MoGe-2 inference {time.time() - started:.1f}s on {device}")
        return {key: value.detach().cpu().numpy() for key, value in output.items()}

    return infer


def run_moge(rgb: np.ndarray, model_name: str, device: str) -> dict:
    """MoGe-2 output as numpy: points (H,W,3, OpenCV camera, metres), mask, intrinsics (normalised), normal."""
    return load_moge(model_name, device)(rgb)


# ---------------------------------------------------------------- Depth Pro 2

DEPTHPRO2_SIZES = ("s", "b", "l", "h")
DEFAULT_DEPTHPRO2 = "l"
DEPTHPRO2_FAR = 200.0   # metres; Depth Pro 2 returns inf (or kilometres) for sky, which must not reach the plane fit


def depthpro2_weights_dir() -> Path:
    """Where fetch_weights / precache_weights.py put the Depth Pro 2 checkpoints: $DEPTHPRO2_DIR, else $HF_HOME/depthpro2
    (inside HF_HOME so the cluster jobs stage them to node-local disk with the other weights)."""
    import os

    if os.environ.get("DEPTHPRO2_DIR"):
        return Path(os.environ["DEPTHPRO2_DIR"]).expanduser()
    return Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "depthpro2"


def points_from_depth(depth: np.ndarray, f_px: float) -> np.ndarray:
    """Unproject optical-axis depth (H, W) with K = (f, f, W/2, H/2) to OpenCV camera points (x right, y down, z
    forward). Pixel centres sit at integer + 0.5, so the principal point W/2, H/2 is the image centre, as the app assumes."""
    h, w = depth.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    z = depth.astype(np.float64)
    return np.stack([(xs + 0.5 - w / 2) * z / f_px, (ys + 0.5 - h / 2) * z / f_px, z], axis=-1)


def normals_from_points(points: np.ndarray, valid: np.ndarray, step: int | None = None) -> np.ndarray:
    """Unit surface normals from a point map: cross product of central differences `step` pixels apart, oriented
    towards the camera (n . X < 0), so an upward ground normal has y < 0 like MoGe's. Pixels whose neighbours are
    invalid get a zero normal and never count as ground candidates."""
    h, w = points.shape[:2]
    k = step or max(1, round(min(h, w) / 360))
    ok = valid.copy()
    du = np.zeros_like(points)
    dv = np.zeros_like(points)
    du[:, k:-k] = points[:, 2 * k:] - points[:, :-2 * k]
    dv[k:-k] = points[2 * k:] - points[:-2 * k]
    for shift, axis in ((k, 1), (-k, 1), (k, 0), (-k, 0)):
        ok &= np.roll(valid, shift, axis=axis)
    ok[:, :k] = ok[:, -k:] = ok[:k] = ok[-k:] = False
    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    ok &= norm[..., 0] > 0
    n = np.where(ok[..., None], n / np.maximum(norm, 1e-12), 0.0)
    n *= np.where((n * points).sum(-1, keepdims=True) > 0, -1.0, 1.0)
    return n


def depthpro2_geometry(depth: np.ndarray, f_px: float, far: float = DEPTHPRO2_FAR) -> dict:
    """Depth Pro 2 depth + focal length -> the dict run_moge returns (points, mask, intrinsics, normal), plus the raw
    depth and focal. Sky and anything beyond `far` metres are masked out."""
    h, w = depth.shape
    depth = np.asarray(depth, np.float64)
    mask = np.isfinite(depth) & (depth > 0) & (depth < far)
    points = points_from_depth(np.where(mask, depth, 0.0), f_px)
    intrinsics = np.array([[f_px / w, 0, 0.5], [0, f_px / h, 0.5], [0, 0, 1]])
    return {"points": points.astype(np.float32), "mask": mask, "intrinsics": intrinsics,
            "normal": normals_from_points(points, mask).astype(np.float32), "depth": np.where(mask, depth, np.inf).astype(np.float32),
            "focallength_px": np.float64(f_px)}


def depthpro2_config(size: str, weights: Path | None = None):
    """The upstream preset with its checkpoint URLs replaced by local files where they exist. Offline jobs have no
    other source; online, a missing file downloads to $TORCH_HOME/hub/checkpoints as upstream does."""
    import dataclasses
    import os

    from depth_pro_2 import PRESETS

    config = PRESETS[f"depthpro2-{size}"]
    weights = weights or depthpro2_weights_dir()
    changes = {}
    for field in ("checkpoint_uri", "fov_checkpoint_uri"):
        local = weights / getattr(config, field).rsplit("/", 1)[-1]
        if local.is_file():
            changes[field] = str(local)
        elif os.environ.get("HF_HUB_OFFLINE") == "1":
            raise SystemExit(f"Depth Pro 2 weight {local} is missing and downloads are off: run fetch_weights "
                             "(DEPTHPRO2_SIZES) or tools/slurm/precache_weights.py --depthpro2 " + size)
    return dataclasses.replace(config, **changes)


def load_depthpro2(size: str, device: str, far: float = DEPTHPRO2_FAR):
    """(infer(rgb) -> geometry dict, infer_video(list of rgb, window) -> list of geometry dicts), model loaded once.
    Frames are passed at full resolution: Depth Pro 2 works at the input size and its focal is in input pixels."""
    from depth_pro_2 import create_model_and_transforms

    device = pick_device(device)
    model, transform = create_model_and_transforms(depthpro2_config(size), device=device)

    def to_numpy(prediction) -> dict:
        if prediction["depth"] is None:
            raise SystemExit("Depth Pro 2 returned no metric depth: its FOV estimator weights are missing")
        return depthpro2_geometry(prediction["depth"].float().cpu().numpy(), float(prediction["focallength_px"]), far)

    def infer(rgb: np.ndarray) -> dict:
        started = time.time()
        prediction = model.infer(transform(np.ascontiguousarray(rgb)))
        if device == "cuda":
            import torch

            torch.cuda.synchronize()
        print(f"Depth Pro 2 ({size}) inference {time.time() - started:.1f}s on {device}")
        return to_numpy(prediction)

    def infer_video(frames: list, window: int = 16) -> list:
        started = time.time()
        overlap = min(4, window // 4)   # upstream default is window 16, overlap 4
        out = [to_numpy(p) for p in model.infer_video((transform(np.ascontiguousarray(f)) for f in frames),
                                                       window=window, overlap=overlap)]
        print(f"Depth Pro 2 ({size}) video, {len(frames)} frames, window {window}: {time.time() - started:.1f}s on {device}")
        return out

    return infer, infer_video


def run_depthpro2(rgb: np.ndarray, size: str, device: str, far: float = DEPTHPRO2_FAR) -> dict:
    """Depth Pro 2 output in run_moge's form: points (H,W,3, OpenCV camera, metres), mask, intrinsics, normal."""
    return load_depthpro2(size, device, far)[0](rgb)


# ---------------------------------------------------------------- ground plane

def dominant_up_normal(normals: np.ndarray, rng: np.random.Generator, tolerance_deg=12.0, trials=300) -> np.ndarray:
    """Most common normal among upward-facing candidates (camera y points down)."""
    up = normals[normals[:, 1] < -0.3]
    if len(up) < 100:
        raise SystemExit("too few upward-facing surfaces; pass --ground-polygon")
    cos_tol = math.cos(math.radians(tolerance_deg))
    probe = up[rng.choice(len(up), min(len(up), 20000), replace=False)]
    best, best_count = None, -1
    for candidate in probe[rng.choice(len(probe), min(trials, len(probe)), replace=False)]:
        count = int((probe @ candidate > cos_tol).sum())
        if count > best_count:
            best, best_count = candidate, count
    mean = probe[probe @ best > cos_tol].mean(axis=0)
    return mean / np.linalg.norm(mean)


def fit_plane(points: np.ndarray, rng: np.random.Generator, rel_threshold=0.02, iterations=800, max_points=20000):
    """RANSAC plane n.X + d = 0 with a depth-relative inlier threshold, refined by least squares.
    Returns (n_up, d, inlier_mask) oriented so the camera (origin) is above: height(X) = n.X + d, d > 0."""
    if len(points) < 50:
        raise SystemExit("too few ground points for a plane fit")
    sample = points[rng.choice(len(points), min(max_points, len(points)), replace=False)] if len(points) > max_points else points
    scale = np.maximum(sample[:, 2], 1e-3)
    best, best_count = None, -1
    for _ in range(iterations):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        d = -n @ a
        count = int((np.abs(sample @ n + d) / scale < rel_threshold).sum())
        if count > best_count:
            best, best_count = (n, d), count
    n, d = best
    inliers = np.abs(points @ n + d) / np.maximum(points[:, 2], 1e-3) < rel_threshold
    centroid = points[inliers].mean(axis=0)
    n = np.linalg.svd(points[inliers] - centroid, full_matrices=False)[2][-1]
    d = -n @ centroid
    if d < 0:
        n, d = -n, -d
    inliers = np.abs(points @ n + d) / np.maximum(points[:, 2], 1e-3) < rel_threshold
    return n, float(d), inliers


# ---------------------------------------------------------------- app camera (mirrors web/core.js)

@dataclass
class GroundFrame:
    n_up: np.ndarray    # camera coords (x right, y down, z forward)
    d: float            # camera height above the plane
    forward: np.ndarray  # optical axis projected onto the plane
    right: np.ndarray    # horizontal, image-right

    @classmethod
    def from_plane(cls, n_up, d):
        n_up = np.asarray(n_up, float) / np.linalg.norm(n_up)
        z = np.array([0.0, 0.0, 1.0])
        forward = z - (z @ n_up) * n_up
        if np.linalg.norm(forward) < 1e-6:
            raise SystemExit("camera looks straight down; the app camera needs a ground target ahead")
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, n_up)
        return cls(n_up, float(d), forward, right / np.linalg.norm(right))

    def to_app(self, points: np.ndarray, distance: float) -> np.ndarray:
        """Camera-frame points -> app world [x, y, z] (camera at (0, height, distance), ground y = 0)."""
        points = np.atleast_2d(points)
        return np.stack([points @ self.right, points @ self.n_up + self.d, distance - points @ self.forward], axis=1)


def app_camera(frame: GroundFrame, K_normalised: np.ndarray) -> dict:
    """The app's {height, distance, targetZ, fov, roll, pitch} for this camera and ground plane.

    pitch is written explicitly, so cameras level with or above the horizon work; distance only places the
    camera along app z (the look-at target is kept for older readers and shallow pitches are clamped)."""
    pitch = math.asin(max(-1.0, min(1.0, float(-frame.n_up[2]))))   # optical axis below the horizon
    if not math.radians(-45) <= pitch <= math.radians(89):
        raise SystemExit(f"camera pitch {math.degrees(pitch):.1f} deg is outside the app's -45..89 deg range")
    up = math.sin(pitch) * frame.forward + math.cos(pitch) * frame.n_up   # unrolled camera up
    roll = math.degrees(math.atan2(up[0], frame.right[0]))                 # camera x = cos r * right + sin r * up
    fov = math.degrees(2 * math.atan(1 / (2 * float(K_normalised[1, 1]))))
    distance = frame.d / math.tan(max(pitch, math.radians(5)))
    return dict(height=frame.d, distance=distance, targetZ=0.0, fov=fov, roll=roll, pitch=math.degrees(pitch))


def _pitch_basis(camera: dict):
    """(sin, cos) of the pitch, mirroring web/core.js cameraBasis()."""
    if camera.get("pitch") is not None:
        pitch = math.radians(camera["pitch"])
        return math.sin(pitch), math.cos(pitch)
    h, dz = camera["height"], camera["distance"] - camera["targetZ"]
    length = math.hypot(h, dz)
    return h / length, dz / length


def project(point, camera: dict, output: dict):
    """Python port of web/core.js project(); returns (x, y, depth) or None."""
    h = camera["height"]
    sin, cos = _pitch_basis(camera)
    roll = math.radians(camera.get("roll", 0.0))
    rs, rc = math.sin(roll), math.cos(roll)
    rel = [point[0], point[1] - h, point[2] - camera["distance"]]
    depth = -sin * rel[1] - cos * rel[2]
    if depth <= 0.05:
        return None
    focal = output["height"] / (2 * math.tan(math.radians(camera["fov"]) / 2))
    ux, uy = rel[0] / depth, (cos * rel[1] - sin * rel[2]) / depth
    return (output["width"] / 2 + focal * (rc * ux + rs * uy), output["height"] / 2 - focal * (rc * uy - rs * ux), depth)


def unproject_ground(uv, camera: dict, output: dict):
    """Python port of web/core.js unprojectGround(); uv normalised; returns [x, z] or None."""
    h = camera["height"]
    sin, cos = _pitch_basis(camera)
    roll = math.radians(camera.get("roll", 0.0))
    rs, rc = math.sin(roll), math.cos(roll)
    focal = output["height"] / (2 * math.tan(math.radians(camera["fov"]) / 2))
    sx = (uv[0] * output["width"] - output["width"] / 2) / focal
    sy = (output["height"] / 2 - uv[1] * output["height"]) / focal
    dx, dy = rc * sx - rs * sy, rs * sx + rc * sy
    ray = [dx, dy * cos - sin, -dy * sin - cos]
    if ray[1] >= -1e-5:
        return None
    t = -h / ray[1]
    return [ray[0] * t, camera["distance"] + ray[2] * t]


# ---------------------------------------------------------------- scene products

def output_size(width: int, height: int) -> dict:
    """Short side 720, background aspect preserved (the app rejects other aspects)."""
    ratio = width / height
    return dict(width=round(720 * max(ratio, 1)), height=round(720 * max(1 / ratio, 1)))


def occluder_mask(points, valid, frame: GroundFrame, min_height: float) -> np.ndarray:
    """Pixels of geometry standing more than min_height above the ground plane."""
    height = points @ frame.n_up + frame.d
    occluder = valid & (height > min_height) & (points[..., 2] > 0.05)
    return cv2.morphologyEx(occluder.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)


def depth_layer(points, valid, frame: GroundFrame, min_height: float, size: dict):
    """8-bit depth image for the app (value 0..1 -> near..far, optical z-depth). Only geometry standing
    more than min_height above the plane is written; ground and sky read as far and never hide the subject."""
    occluder = occluder_mask(points, valid, frame, min_height)
    z = points[..., 2]
    scene_far = float(np.percentile(z[valid & (z > 0)], 99.5)) if (valid & (z > 0)).any() else 50.0
    if occluder.sum() < 50:
        return None, dict(near=1.0, far=max(2.0, 1.05 * scene_far)), 0.0
    near = max(0.05, 0.9 * float(z[occluder].min()))
    far = max(near + 1.0, 1.05 * scene_far)
    image = np.ones(z.shape, np.float32)
    image[occluder] = np.clip((z[occluder] - near) / (far - near), 0, 1)
    image = cv2.resize(image, (size["width"], size["height"]), interpolation=cv2.INTER_NEAREST)
    return (image * 255).round().astype(np.uint8), dict(near=round(near, 3), far=round(far, 3)), float(occluder.mean())


def start_position(points, ground_pixels, frame: GroundFrame, camera: dict, image_size, target=(0.5, 0.8),
                   occluder=None, clearance=(0.10, 0.12, 0.03)):
    """Ground inlier nearest a comfortable on-screen spot, in app ground coords [x, z].

    With an occluder mask, prefer ground pixels with no raised geometry in a window around them
    (clearance = width, height above, margin below, as image fractions), so the subject does not start
    behind or touching a bench."""
    w, h = image_size
    if occluder is not None:
        kw, up, down = max(1, int(clearance[0] * w)) | 1, max(1, int(clearance[1] * h)), int(clearance[2] * h)
        kernel = np.ones((up + down, kw), np.uint8)
        blocked = cv2.dilate(occluder.astype(np.uint8), kernel, anchor=(kw // 2, up - 1)).astype(bool)
        if (ground_pixels & ~blocked).any():
            ground_pixels = ground_pixels & ~blocked
    ys, xs = np.nonzero(ground_pixels)
    pick = int(np.argmin((xs / w - target[0]) ** 2 + (ys / h - target[1]) ** 2))
    x, _, z = frame.to_app(points[ys[pick], xs[pick]], camera["distance"])[0]
    return [round(float(x), 3), round(float(min(z, camera["distance"] - 1.5)), 3)]


def encode_segment(source: Path, start: float, duration: float, size: dict, out: Path):
    import imageio_ffmpeg

    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
               "-i", str(source), "-an", "-vf", f"scale={size['width']}:{size['height']}:flags=area",
               "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "32", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4",
               "-g", "12", "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(command, check=True)


def slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not value:
        raise SystemExit("cannot derive a scene id; pass --id")
    return value[:48]


def upsert_catalog(entry: dict):
    path = LOCAL / "catalog.json"
    catalog = json.loads(path.read_text()) if path.exists() else {"version": 1, "examples": []}
    catalog["examples"] = [item for item in catalog["examples"] if item["id"] != entry["id"]] + [entry]
    path.write_text(json.dumps(catalog, indent=2) + "\n")


def backend_label(args) -> str:
    return "MoGe-2" if args.depth_backend == "moge" else f"Depth Pro 2 ({args.depthpro2_size.upper()})"


def backend_model(args) -> str:
    return args.model if args.depth_backend == "moge" else f"depthpro2-{args.depthpro2_size}"


def backend_cache_name(args) -> str:
    return "moge.npz" if args.depth_backend == "moge" else f"depthpro2-{args.depthpro2_size}.npz"


def estimate_calibration(geometry: dict, rng: np.random.Generator, ground_top: float = 0.45, polygon=None) -> dict:
    """Ground plane and app camera from one backend's geometry dict (run_moge / depthpro2_geometry form).

    Returns points, valid, K, ground (inlier pixels), method, frame, camera, d (plane height) and ground_error (median
    metres between the app's ground unprojection and the backend's own ground points). Raises SystemExit when no
    plane or camera can be fitted, as calibrate() always has."""
    points = geometry["points"].astype(np.float64)
    H, W = points.shape[:2]
    valid = geometry["mask"].astype(bool) & np.isfinite(points).all(-1)
    points[~valid] = 0.0
    K = geometry["intrinsics"].astype(np.float64)
    if abs(K[0, 2] - 0.5) > 0.02 or abs(K[1, 2] - 0.5) > 0.02:
        print(f"warning: principal point {K[0, 2]:.3f}, {K[1, 2]:.3f} is off-centre; the app assumes the image centre")

    rows = np.arange(H)[:, None] >= int(ground_top * H)
    if polygon is not None:
        region = np.zeros((H, W), np.uint8)
        cv2.fillPoly(region, [np.asarray(polygon).round().astype(np.int32)], 1)
        candidates = valid & region.astype(bool)
        method = "polygon"
    elif "normal" in geometry:
        normals = geometry["normal"].astype(np.float64)
        lower = valid & rows
        up = dominant_up_normal(normals[lower], rng)
        candidates = lower & (normals @ up > math.cos(math.radians(20)))
        method = "dominant upward normal in the lower image"
    else:
        candidates = valid & rows
        method = "lower image"
    n_up, d, inliers = fit_plane(points[candidates], rng)
    ground = np.zeros((H, W), bool)
    ground[candidates] = inliers
    frame = GroundFrame.from_plane(n_up, d)
    camera = app_camera(frame, K)
    if abs(camera["roll"]) > 45:
        raise SystemExit(f"roll {camera['roll']:.1f} deg is beyond the app's +-45 deg range")

    size = output_size(W, H)
    ys, xs = np.nonzero(ground)
    pick = rng.choice(len(ys), min(2000, len(ys)), replace=False)
    errors = []
    for y, x in zip(ys[pick], xs[pick]):
        g = unproject_ground(((x + 0.5) / W, (y + 0.5) / H), camera, size)
        if g is not None:
            p = frame.to_app(points[y, x], camera["distance"])[0]
            errors.append(math.hypot(g[0] - p[0], g[1] - p[2]))
    return dict(points=points, valid=valid, K=K, ground=ground, method=method, frame=frame, camera=camera, d=d,
                ground_error=float(np.median(errors)) if errors else float("nan"))


# ---------------------------------------------------------------- main

def background_geometry(args, source: Path, scene_id: str):
    """Temporal-median reference frame and the depth backend's geometry, cached in scenes/calibration/<id>/.

    The cache records which background (name, size, start) and settings it came from; a different one recomputes,
    so reusing an id for a new background cannot pick up a stale calibration."""
    cache = CACHE / scene_id
    cache.mkdir(parents=True, exist_ok=True)
    reference_path = cache / "median.png"
    geometry_path = cache / backend_cache_name(args)
    stamp_path = cache / "source.json"
    stamp = {"background": source.name, "bytes": source.stat().st_size, "samples": args.samples}
    stale = stamp_path.exists() and json.loads(stamp_path.read_text()) != stamp
    if stale:
        print(f"calibration cache {cache.name} was made from another background or settings; recomputing")
    if reference_path.exists() and geometry_path.exists() and not args.force and not stale:
        reference = cv2.cvtColor(cv2.imread(str(reference_path)), cv2.COLOR_BGR2RGB)
        geometry = dict(np.load(geometry_path))
        print(f"using cached median frame and {geometry_path.name} in {cache.relative_to(ROOT)}")
    else:
        reference = median_frame(source, args.samples)
        cv2.imwrite(str(reference_path), cv2.cvtColor(reference, cv2.COLOR_RGB2BGR))
        if args.depth_backend == "moge":
            geometry = run_moge(reference, args.model, args.device)
        else:
            geometry = run_depthpro2(reference, args.depthpro2_size, args.device)
        np.savez_compressed(geometry_path, **geometry)
        stamp_path.write_text(json.dumps(stamp) + "\n")
    return reference, geometry


def load_subject(args):
    """(manifest, {media key: source file}, motion label, licence text) for a bundled subject or --subject-scene."""
    if getattr(args, "subject_scene", None):
        folder = Path(args.subject_scene).resolve()
        manifest = json.loads((folder / "scene.json").read_text())
        files = {key: folder / manifest["media"][key] for key in ("object", "mask") if key in manifest["media"]}
        for key in ("geometry",):          # relight preprocessing output (tools/relight_prep.py), when present
            if key in manifest["media"]:
                files[key] = folder / manifest["media"][key]
        missing = [str(f) for f in files.values() if not f.is_file()]
        if missing or "object" not in files:
            raise SystemExit(f"--subject-scene {folder}: missing media {missing or ['object']}")
        return manifest, files, manifest.get("name") or "Your subject", "Your footage, not redistributed."
    manifest = json.loads((WEB / "assets" / "examples" / SUBJECTS[args.subject] / "scene.json").read_text())
    files = {key: "../../examples/" + value.split("../", 1)[1] for key, value in manifest["media"].items()
             if key in ("object", "mask")}
    motion = {"dog": "Walking dog", "camel": "Walking camel", "performer": "Spinning performer"}[args.subject]
    return manifest, files, motion, manifest["preparation"]["license"]


def calibrate(args):
    """Write the scene folder; returns {scene, folder, fit (estimate_calibration), reference, geometry, size}."""
    source = Path(args.background).resolve()
    info = video_info(source)
    scene_id = args.id or slug(source.stem)
    title = args.title or source.stem.replace("_", " ").replace("-", " ").strip()
    subject_manifest, subject_files, motion, subject_license = load_subject(args)
    duration = float(subject_manifest["playback"]["duration"])
    if args.start + duration > info["duration"] + 1e-3:
        raise SystemExit(f"--start {args.start} leaves less than the subject loop ({duration:.2f}s) in a {info['duration']:.1f}s clip")
    rng = np.random.default_rng(args.seed)
    reference, geometry = background_geometry(args, source, scene_id)

    H, W = reference.shape[:2]
    polygon = None
    if args.ground_polygon:
        spec = json.loads(Path(args.ground_polygon).read_text())
        polygon = np.asarray(spec["polygon"], float)
        if "image_size" in spec:
            polygon *= np.array([W, H]) / np.asarray(spec["image_size"], float)
    fit = estimate_calibration(geometry, rng, args.ground_top, polygon)
    points, valid, ground, frame, camera, d = (fit[k] for k in ("points", "valid", "ground", "frame", "camera", "d"))
    method, ground_error = fit["method"], fit["ground_error"]
    size = output_size(W, H)

    depth, occ_range, occ_fraction = depth_layer(points, valid, frame, args.occluder_min_height, size)
    position = start_position(points, ground, frame, camera, (W, H),
                              occluder=occluder_mask(points, valid, frame, args.occluder_min_height))
    if not -1000 <= position[0] <= 1000:
        raise SystemExit("start position is outside the app's range")

    root = Path(args.output_root).resolve() if getattr(args, "output_root", None) else LOCAL
    out = root / scene_id
    out.mkdir(parents=True, exist_ok=True)
    encode_segment(source, args.start, duration, size, out / "background.webm")
    poster = cv2.resize(cv2.cvtColor(reference, cv2.COLOR_RGB2BGR), (size["width"] // 2, size["height"] // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "poster.jpg"), poster, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if depth is not None:
        cv2.imwrite(str(out / "depth.png"), depth)
    elif (out / "depth.png").exists():
        (out / "depth.png").unlink()

    if getattr(args, "subject_scene", None):      # own subject: copy its media so the scene folder is self-contained
        subject_media = {}
        for key, path in subject_files.items():
            name = f"{key}{path.suffix.lower()}"
            shutil.copy2(path, out / name)
            subject_media[key] = name
    else:
        subject_media = dict(subject_files)
    scene = {key: subject_manifest[key] for key in ("version", "object", "extraction", "shadow", "appearance", "playback", "lighting")
             if key in subject_manifest}
    if getattr(args, "subject_scene", None):
        scene["playback"] = {"duration": duration, "loop": True}
    scene["name"] = title
    scene["output"] = size
    scene["camera"] = {key: round(camera[key], 4) for key in ("height", "distance", "targetZ", "fov", "roll", "pitch")}
    scene["object"] = {**subject_manifest["object"], "position": position}
    scene["occlusion"] = {"enabled": depth is not None, **occ_range, "softness": 0.12}
    scene["media"] = {"background": "background.webm", **subject_media, **({"depth": "depth.png"} if depth is not None else {})}
    scene["preparation"] = {
        "method": f"tools/calibrate_background.py: temporal-median reference, {backend_label(args)} point map and intrinsics, "
                  "RANSAC ground plane",
        "background": {"source": source.name, "start": args.start, "duration": duration, "sourceFps": round(info["fps"], 3),
                       "medianSamples": args.samples},
        "calibration": {"model": backend_model(args), "depthBackend": args.depth_backend, "groundSelection": method, "groundInlierPixels": int(ground.sum()),
                        "planeHeight": round(d, 4), "pitch": round(camera["pitch"], 3), "roll": round(camera["roll"], 3),
                        "fov": round(camera["fov"], 3), "medianGroundErrorMetres": round(ground_error, 4),
                        "occluderMinHeight": args.occluder_min_height, "occluderFraction": round(occ_fraction, 4)},
        "foreground": subject_manifest["preparation"].get("foreground", subject_manifest["preparation"]),
        "license": "Background: local footage, not redistributed. Subject: " + subject_license,
        "credits": "../../examples/credits.html",
        "limits": "Monocular metric scale and depth are approximate; static camera assumed; depth is a still layer.",
    }
    (out / "scene.json").write_text(json.dumps(scene, indent=2) + "\n")
    entry = {"id": scene_id, "title": title,
             "description": f"Your background ({source.name}), calibrated with {backend_label(args)}. {subject_manifest['name']} subject.",
             "motion": motion, "kind": "local", "manifest": f"assets/local-scenes/{scene_id}/scene.json",
             "poster": f"assets/local-scenes/{scene_id}/poster.jpg"}
    if root == LOCAL:
        upsert_catalog(entry)
    else:   # a bundle built elsewhere (e.g. on the cluster): tools/build_scene.py install adds it to the local catalog
        (out / "catalog-entry.json").write_text(json.dumps(entry, indent=2) + "\n")

    print(f"{scene_id}: ground {method}, {int(ground.sum())} inlier px; camera height {camera['height']:.2f} m, "
          f"pitch {camera['pitch']:.1f} deg, roll {camera['roll']:+.2f} deg, fov {camera['fov']:.1f} deg; "
          f"median ground disagreement {ground_error:.3f} m; occluders {100 * occ_fraction:.1f}% of pixels")
    print(f"open http://localhost:4173/?example={scene_id}")
    return dict(scene=scene, folder=out, fit=fit, reference=reference, geometry=geometry, size=size,
                cache=CACHE / scene_id)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("background", help="static-camera background video")
    parser.add_argument("--id", help="scene id (default: from the file name)")
    parser.add_argument("--title", help="gallery title")
    parser.add_argument("--subject", choices=sorted(SUBJECTS), default="dog", help="bundled subject (ignored with --subject-scene)")
    parser.add_argument("--subject-scene", help="your own prepared subject: a tools/prepare.py output folder (scene.json + media)")
    parser.add_argument("--output-root", help="write the scene folder here plus catalog-entry.json instead of web/assets/local-scenes/")
    parser.add_argument("--start", type=float, default=0.0, help="seconds into the clip for the looping segment")
    parser.add_argument("--samples", type=int, default=31, help="frames in the temporal median")
    parser.add_argument("--ground-polygon", help='JSON {"polygon": [[x, y], ...], "image_size": [w, h]} restricting the ground')
    parser.add_argument("--ground-top", type=float, default=0.45, help="ground search starts this far down the image (0..1)")
    parser.add_argument("--occluder-min-height", type=float, default=0.15, help="metres above the plane that count as occluders")
    parser.add_argument("--depth-backend", choices=["moge", "depthpro2"], default="depthpro2",
                        help="monocular geometry model (default Depth Pro 2, research-only weights, see THIRD_PARTY.md; moge for MoGe-2)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="MoGe-2 model (with --depth-backend moge)")
    parser.add_argument("--depthpro2-size", choices=DEPTHPRO2_SIZES, default=DEFAULT_DEPTHPRO2,
                        help="Depth Pro 2 model size (with --depth-backend depthpro2)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--force", action="store_true", help="recompute the median frame and the depth-model output")
    return parser


def main(argv=None):
    calibrate(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
