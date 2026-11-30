#!/usr/bin/env python3
"""Relight preprocessing for an own-footage scene (run by tools/build_scene.py assemble).

Subject (prepare_subject, before calibration):
  * Depth Pro 2 on the object frames -> per-frame surface normals and front-surface depth, in the billboard frame
    (x right, y up, z towards the camera), plus a thickness guess from the mask's distance transform. Written as one
    luma-only video, geometry.webm, with the object's size, fps and frame count, as a 2x2 grid of half-resolution tiles:
        top-left normal.x   top-right normal.y   bottom-left depth   bottom-right thickness
    Depth and thickness are in source-frame-height units (the shader scales them by the object's world height), so a
    wrong Depth Pro 2 metric scale does not matter. Luma only, so 4:2:0 chroma subsampling cannot corrupt them.
  * Order-1 spherical-harmonic fit of the subject's luminance against its normals: the source lighting, which the
    shader partly divides out ("de-light").

Scene (prepare_scene, after calibration):
  * Key light direction (order-1 SH fit of the background median frame against Depth Pro 2 normals, in app world
    coordinates), key and ambient colour (lit vs shaded ground), a top-down ground light map (key-light visibility on
    the ground, so the subject darkens when it walks into shade), harmonisation defaults (exposure, warmth, contrast,
    saturation), and the silhouette shadow direction locked to the key light (with the app's range guards).
  * relight-report.json and relight-preview.jpg for a quick check.

Everything here is a single-view approximation: normals come from monocular depth, the subject's back is guessed,
and the light is fitted to one frame of the background.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

import scene_light

# Silhouette-shadow guards (web/core.js validateScene): |direction| <= 4 per axis, |direction z| >= 0.05.
MIN_ELEVATION_DEG = 14.0
MIN_DIRECTIONAL_RATIO = 0.25    # |SH band 1| / DC below this: no usable key direction
MIN_FIT_ELEVATION_DEG = 5.0     # fitted key below this elevation: treat the fit as unreliable
MIN_SHADOW_Z = 0.08
SIDE_LIGHT_WARN_DEG = 60.0
# Fallback key light when the fit is unreliable: the bundled scenes' tuned shadow direction [0.85, -0.5].
DEFAULT_KEY = np.array([-0.85, 1.0, 0.5]) / np.linalg.norm([-0.85, 1.0, 0.5])
LUMA = np.array([0.2126, 0.7152, 0.0722])


def linear(rgb_uint8: np.ndarray) -> np.ndarray:
    c = rgb_uint8.astype(np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ---------------------------------------------------------------- subject geometry

def camera_to_billboard(n_cam: np.ndarray) -> np.ndarray:
    """OpenCV camera normals (x right, y down, z forward) -> billboard frame (x right, y up, z towards the camera)."""
    return n_cam * np.array([1.0, -1.0, -1.0], dtype=n_cam.dtype)


def silhouette_normals(alpha: np.ndarray, radius: float) -> np.ndarray:
    """Normals of a soft 'inflated' silhouette: outward in the image plane at the edge, facing the camera inside."""
    blurred = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), max(1.0, radius / 3))
    gy, gx = np.gradient(blurred)
    n = np.stack([-gx * radius, gy * radius, np.ones_like(blurred) * 0.5], axis=-1)   # image y down -> billboard y up
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def thickness_map(mask: np.ndarray, factor: float = 1.0) -> np.ndarray:
    """Front-to-back thickness in pixels: a round cross-section whose radius is the local half-width of the mask."""
    m = (mask > 0.5).astype(np.uint8)
    if not m.any():
        return np.zeros(mask.shape, np.float32)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    r = max(1, int(np.percentile(dist[m > 0], 95)))
    radius = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    t = 2 * np.sqrt(np.clip(dist * (2 * radius - dist), 0, None))
    return (factor * np.minimum(t, 2 * radius) * m).astype(np.float32)


def frame_geometry(depth: np.ndarray, focal_px: float, alpha: np.ndarray, thickness_factor: float = 1.0) -> dict:
    """One frame: billboard normals (H, W, 3), front depth and thickness in frame-height units, all 0 outside the mask.

    Depth offsets are converted to pixels at the subject's median depth (pixel size = depth / focal), then to frame
    heights. The depth is shifted so the middle of the volume (front - thickness / 2) sits on the billboard plane."""
    import calibrate_background as cb

    h, w = alpha.shape
    inside = alpha > 0.5
    out = {"normal": np.zeros((h, w, 3), np.float32), "depth": np.zeros((h, w), np.float32),
           "thickness": np.zeros((h, w), np.float32)}
    valid = inside & np.isfinite(depth) & (depth > 0)
    if valid.sum() < 50:
        return out
    k = max(1, round(min(h, w) / 360))
    core = cv2.erode(valid.astype(np.uint8), np.ones((2 * k + 3, 2 * k + 3), np.uint8)).astype(bool)
    points = cb.points_from_depth(np.where(valid, depth, 0.0), focal_px)
    n_dp2 = camera_to_billboard(cb.normals_from_points(points, core, k)).astype(np.float32)
    radius = max(2.0, float(np.percentile(cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)[inside], 90)))
    n_sil = silhouette_normals(alpha, radius)
    edge = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)
    weight = (np.clip(edge / max(2.0, radius * 0.25), 0, 1) * (np.linalg.norm(n_dp2, axis=-1) > 0))[..., None]
    n = weight * n_dp2 + (1 - weight) * n_sil
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    out["normal"] = np.where(inside[..., None], n, 0).astype(np.float32)

    d_ref = float(np.median(depth[core])) if core.sum() >= 50 else float(np.median(depth[valid]))
    front = (d_ref - np.where(valid, depth, d_ref)) * focal_px / d_ref / h     # towards the camera is positive
    thick = thickness_map(alpha, thickness_factor) / h
    # Edge pixels pick up the background's depth; a subject's depth relief cannot exceed its own thickness.
    limit = max(float(thick.max()), 1e-3)
    front = cv2.GaussianBlur(np.clip(front, -limit, limit).astype(np.float32), (0, 0), k)
    shift = float(np.median((front - thick / 2)[inside]))
    out["depth"] = np.where(inside, front - shift, 0).astype(np.float32)
    out["thickness"] = np.where(inside, thick, 0).astype(np.float32)
    return out


def pack_tiles(g: dict, depth_range: float, thickness_range: float) -> np.ndarray:
    """Full-size uint8 luma frame: 2x2 grid of half-resolution tiles (normal.x, normal.y / depth, thickness)."""
    h, w = g["depth"].shape
    th, tw = h // 2, w // 2
    half = lambda x: cv2.resize(x, (tw, th), interpolation=cv2.INTER_AREA)  # noqa: E731
    tiles = [half(g["normal"][..., 0]) * 0.5 + 0.5, half(g["normal"][..., 1]) * 0.5 + 0.5,
             0.5 + half(g["depth"]) / (2 * depth_range), half(g["thickness"]) / thickness_range]
    frame = np.zeros((h, w), np.float32)
    frame[:th, :tw], frame[:th, tw:2 * tw], frame[th:2 * th, :tw], frame[th:2 * th, tw:2 * tw] = tiles
    frame[:th, :tw][half(g["thickness"]) <= 0] = 0.5          # neutral normal outside the subject
    frame[:th, tw:2 * tw][half(g["thickness"]) <= 0] = 0.5
    return np.uint8(np.clip(frame * 255 + 0.5, 0, 255))


def unpack_tiles(frame: np.ndarray, depth_range: float, thickness_range: float) -> dict:
    """Inverse of pack_tiles at half resolution (tests and diagnostics)."""
    h, w = frame.shape
    th, tw = h // 2, w // 2
    f = frame.astype(np.float32) / 255
    nx, ny = f[:th, :tw] * 2 - 1, f[:th, tw:2 * tw] * 2 - 1
    return {"nx": nx, "ny": ny, "nz": np.sqrt(np.clip(1 - nx ** 2 - ny ** 2, 0, 1)),
            "depth": (f[th:2 * th, :tw] - 0.5) * 2 * depth_range, "thickness": f[th:2 * th, tw:2 * tw] * thickness_range}


def fit_sh1(normals: np.ndarray, values: np.ndarray, iterations: int = 4) -> np.ndarray:
    """Robust least squares value ~ c0 + c . n (order-1 SH, Lambertian approximation). Returns [c0, cx, cy, cz]."""
    A = np.concatenate([np.ones((len(normals), 1)), normals], axis=1)
    weights = np.ones(len(values))
    coef = np.zeros(4)
    for _ in range(iterations):
        sw = np.sqrt(weights)[:, None]
        coef = np.linalg.lstsq(A * sw, values * sw[:, 0], rcond=None)[0]
        residual = np.abs(A @ coef - values)
        scale = 1.4826 * np.median(residual) + 1e-6
        weights = np.minimum(1.0, 1.5 * scale / np.maximum(residual, 1e-9))   # Huber
    return coef


def source_light(normals: np.ndarray, luminance: np.ndarray) -> dict:
    """Normalised source shading a + b . n with mean 1 over the samples (the shader divides it out partially)."""
    if len(luminance) < 100:
        return {"sh": [1.0, 0.0, 0.0, 0.0], "samples": int(len(luminance))}
    c = fit_sh1(normals, luminance)
    mean = float(np.mean(c[0] + normals @ c[1:]))
    if mean <= 1e-6:
        return {"sh": [1.0, 0.0, 0.0, 0.0], "samples": int(len(luminance))}
    sh = c / mean
    strength = float(np.linalg.norm(sh[1:]))
    if strength > 0.8:                     # never let the de-light divide by (nearly) zero
        sh[1:] *= 0.8 / strength
        sh[0] = 1.0 - float(np.mean(normals @ sh[1:]))
    return {"sh": [round(float(v), 4) for v in sh], "samples": int(len(luminance))}


def prepare_subject(subject: Path, a, infer=None) -> dict:
    """Write geometry.webm next to the prepared subject and add media.geometry + lighting to its scene.json.

    `infer(rgb) -> (depth (H, W) metres, focal px)`; default: Depth Pro 2 (a.depthpro2_size on a.device)."""
    import imageio_ffmpeg

    subject = Path(subject)
    scene_path = subject / "scene.json"
    scene = json.loads(scene_path.read_text())
    obj, mask = subject / scene["media"]["object"], subject / scene["media"]["mask"]
    if infer is None:
        import calibrate_background as cb
        model = cb.load_depthpro2(a.depthpro2_size, a.device)[0]

        def infer(rgb):
            g = model(rgb)
            return g["depth"], float(g["focallength_px"])
    stride = max(1, int(getattr(a, "geometry_stride", 1)))
    factor = float(getattr(a, "thickness_factor", 1.0))

    frames, rng = [], np.random.default_rng(0)
    samples_n, samples_y, fg_rgb = [], [], []
    cap_o, cap_m = cv2.VideoCapture(str(obj)), cv2.VideoCapture(str(mask))
    fps = cap_o.get(cv2.CAP_PROP_FPS)
    previous, index, last = None, 0, None
    try:
        while True:
            ok_o, bgr = cap_o.read()
            ok_m, m = cap_m.read()
            if not ok_o:
                break
            if not ok_m:
                raise ValueError(f"mask ended before object frame {index}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            alpha = m[..., 0].astype(np.float32) / 255
            if index % stride == 0 or last is None:
                depth, focal = infer(rgb)
                last = frame_geometry(np.asarray(depth, np.float64), focal, alpha, factor)
            g = {key: value.copy() for key, value in last.items()}
            inside = alpha > 0.5
            if index % stride:                       # held frame: keep geometry only where the subject still is
                for key in g:
                    g[key][~inside] = 0
            if previous is not None:                 # light temporal smoothing where the subject overlaps itself
                both = (inside & (previous["thickness"] > 0))[..., None]
                n = np.where(both, 0.6 * g["normal"] + 0.4 * previous["normal"], g["normal"])
                g["normal"] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6) * inside[..., None]
                g["depth"] = np.where(both[..., 0], 0.6 * g["depth"] + 0.4 * previous["depth"], g["depth"])
            previous = g
            frames.append(g)
            ys, xs = np.nonzero(inside & (g["thickness"] > 0))
            if len(ys):
                pick = rng.choice(len(ys), min(400, len(ys)), replace=False)
                lin = linear(rgb[ys[pick], xs[pick]])
                samples_n.append(g["normal"][ys[pick], xs[pick]])
                samples_y.append(lin @ LUMA)
                fg_rgb.append(lin)
            index += 1
    finally:
        cap_o.release()
        cap_m.release()
    if not frames:
        raise ValueError(f"no frames in {obj}")

    depth_range = max(0.02, float(np.percentile(np.concatenate([np.abs(f["depth"][f["thickness"] > 0]) for f in frames] or [[0]]), 99.5)) * 1.1)
    thickness_range = max(0.02, float(max(f["thickness"].max() for f in frames)) * 1.05)
    h, w = frames[0]["depth"].shape
    out = subject / "geometry.webm"
    writer = imageio_ffmpeg.write_frames(str(out), (w, h), pix_fmt_in="gray", pix_fmt_out="yuv420p", fps=fps,
                                         codec="libvpx-vp9", macro_block_size=2, quality=None,
                                         output_params=["-crf", "12", "-b:v", "0", "-row-mt", "1", "-g", "12",
                                                        "-deadline", "good", "-cpu-used", "4"])
    writer.send(None)
    for g in frames:
        writer.send(np.ascontiguousarray(pack_tiles(g, depth_range, thickness_range)))
    writer.close()
    check = cv2.VideoCapture(str(out))
    written = int(check.get(cv2.CAP_PROP_FRAME_COUNT)), int(check.get(cv2.CAP_PROP_FRAME_WIDTH)), int(check.get(cv2.CAP_PROP_FRAME_HEIGHT))
    check.release()
    if written != (len(frames), w, h):
        raise ValueError(f"geometry.webm has {written} (frames, w, h); the object has {(len(frames), w, h)}")

    normals = np.concatenate(samples_n) if samples_n else np.zeros((0, 3))
    lum = np.concatenate(samples_y) if samples_y else np.zeros(0)
    fg = np.concatenate(fg_rgb) if fg_rgb else np.zeros((0, 3))
    scene["media"]["geometry"] = "geometry.webm"
    scene["lighting"] = {
        "geometry": {"depthRange": round(depth_range, 5), "thicknessRange": round(thickness_range, 5),
                     "bakedThicknessFactor": factor, "layout": "2x2 luma tiles: normal.x, normal.y / depth, thickness"},
        "source": source_light(normals, lum),
        "thickness": {"factor": 1.0},     # runtime scale on top of the baked thickness
    }
    scene.setdefault("preparation", {})["relight"] = {
        "tool": "tools/relight_prep.py", "depthModel": f"depthpro2-{getattr(a, 'depthpro2_size', 'l')}",
        "geometryStride": stride, "frames": len(frames),
        "foreground": color_stats(fg),
    }
    scene_path.write_text(json.dumps(scene, indent=2) + "\n")
    return scene


# ---------------------------------------------------------------- scene light

def color_stats(lin_rgb: np.ndarray) -> dict:
    """Mean linear colour, log-luminance spread and mean saturation of an (N, 3) sample."""
    if len(lin_rgb) == 0:
        return {"mean": [0.18, 0.18, 0.18], "logLumStd": 1.0, "saturation": 0.2}
    lum = np.maximum(lin_rgb @ LUMA, 1e-4)
    sat = (lin_rgb.max(1) - lin_rgb.min(1)) / np.maximum(lin_rgb.max(1), 1e-4)
    return {"mean": [round(float(v), 5) for v in lin_rgb.mean(0)], "logLumStd": round(float(np.log(lum).std()), 4),
            "saturation": round(float(sat.mean()), 4)}


def harmonise(fg: dict, bg: dict, amount: float = 0.35) -> dict:
    """Appearance defaults moving the subject `amount` of the way (in log space) towards the background's statistics."""
    fy, by = max(float(np.dot(fg["mean"], LUMA)), 1e-4), max(float(np.dot(bg["mean"], LUMA)), 1e-4)
    exposure = float(np.clip((by / fy) ** amount, 0.75, 1.33))
    q = ((bg["mean"][0] / max(bg["mean"][2], 1e-4)) / (fg["mean"][0] / max(fg["mean"][2], 1e-4))) ** (amount / 2)
    warmth = float(np.clip((q - 1) / (0.15 * (q + 1)), -0.5, 0.5))   # shader: r * (1 + .15 w), b * (1 - .15 w)
    contrast = float(np.clip((bg["logLumStd"] / max(fg["logLumStd"], 1e-3)) ** amount, 0.85, 1.15))
    saturation = float(np.clip((bg["saturation"] / max(fg["saturation"], 1e-3)) ** amount, 0.8, 1.2))
    return {"exposure": round(exposure, 3), "warmth": round(warmth, 3), "contrast": round(contrast, 3),
            "saturation": round(saturation, 3)}


def camera_to_app(v: np.ndarray, frame) -> np.ndarray:
    """Directions in OpenCV camera coordinates -> app world (x right, y up, z towards the camera)."""
    return np.stack([v @ frame.right, v @ frame.n_up, -(v @ frame.forward)], axis=-1)


def key_direction(normals_app: np.ndarray, luminance: np.ndarray) -> tuple[np.ndarray, dict]:
    """Key light direction (unit, app world, pointing towards the light) from an SH fit, or the default with reason."""
    info = {"samples": int(len(luminance))}
    if len(luminance) < 500:
        return DEFAULT_KEY.copy(), {**info, "estimated": False, "reason": "too few background samples"}
    horizontal = normals_app[:, [0, 2]]
    spread = np.linalg.eigvalsh(np.cov(horizontal.T)) if len(horizontal) > 2 else np.zeros(2)
    info["normalSpread"] = [round(float(v), 4) for v in spread]
    if spread.min() < 0.01:
        return DEFAULT_KEY.copy(), {**info, "estimated": False,
                                    "reason": "background normals are too uniform (mostly ground) to fix the light azimuth"}
    c = fit_sh1(normals_app, luminance)
    info["sh"] = [round(float(v), 5) for v in c]
    ratio = float(np.linalg.norm(c[1:]) / max(c[0], 1e-6))
    info["directionalRatio"] = round(ratio, 4)
    if ratio < MIN_DIRECTIONAL_RATIO or c[2] <= 0:
        return DEFAULT_KEY.copy(), {**info, "estimated": False, "reason": "no clear directional term (diffuse light?)"}
    key = c[1:] / np.linalg.norm(c[1:])
    if math.degrees(math.asin(np.clip(key[1], -1, 1))) < MIN_FIT_ELEVATION_DEG:
        # A fit that puts the sun on the horizon is almost always skewed by trees, walls or sky in the background.
        return DEFAULT_KEY.copy(), {**info, "estimated": False, "fitDirection": [round(float(v), 4) for v in key],
                                    "reason": "the fit puts the key light on the horizon (unreliable)"}
    return key, {**info, "estimated": True}


def guard_shadow(key: np.ndarray) -> tuple[list, dict]:
    """Silhouette shadow direction -L.xz / L.y with the app's guards; returns (direction, notes)."""
    L = np.asarray(key, float) / np.linalg.norm(key)
    notes = {}
    elevation = math.degrees(math.asin(np.clip(L[1], -1, 1)))
    if elevation < MIN_ELEVATION_DEG:
        horizontal = L[[0, 2]] / max(np.linalg.norm(L[[0, 2]]), 1e-6)
        e = math.radians(MIN_ELEVATION_DEG)
        L = np.array([horizontal[0] * math.cos(e), math.sin(e), horizontal[1] * math.cos(e)])
        notes["elevationClampedFrom"] = round(elevation, 2)
    direction = -L[[0, 2]] / L[1]
    azimuth = math.degrees(math.atan2(abs(L[0]), abs(L[2]) + 1e-9))   # 0 = along the view axis, 90 = side-on
    if azimuth > SIDE_LIGHT_WARN_DEG:
        notes["warning"] = (f"key light is {azimuth:.0f} deg off the view axis: the silhouette shadow is the camera-view "
                            "outline, not the light-view profile; prefer shadow.mode 'volume'")
    if abs(direction[1]) < MIN_SHADOW_Z:
        notes["zNudgedFrom"] = round(float(direction[1]), 4)
        direction[1] = math.copysign(MIN_SHADOW_Z, direction[1] if direction[1] else -1.0)
    direction = np.clip(direction, -4, 4)
    return [round(float(v), 4) for v in direction], notes


def ground_light(reference: np.ndarray, fit: dict, distance: float, cells: int = 64,
                 shading: np.ndarray | None = None, sun_share: float | None = None) -> dict:
    """Top-down key-light visibility on the ground (0 = shade, 1 = lit), key/ambient colour, and the world bounds.

    shading (Intrinsic's diffuse shading, albedo removed; scene_light.py) replaces the frame's luminance as the
    light measure, so dark asphalt or a black car is not read as shade. sun_share (DiffusionLight; scene_light.py)
    fixes the shade level: lit ground = 1, ground in shade = 1 - sun_share, and no sun (overcast) = a flat map."""
    ground = fit["ground"]
    ys, xs = np.nonzero(ground)
    if len(ys) < 200:
        return {"map": np.ones((4, 4), np.float32), "bounds": [-50, -50, 50, 50], "diffuse": True,
                "lit": [1, 1, 1], "shade": [1, 1, 1]}
    lin = linear(reference[ys, xs])
    world = fit["frame"].to_app(fit["points"][ys, xs], distance)
    x, z = world[:, 0], world[:, 2]
    x0, x1 = np.percentile(x, [1, 99])
    z0, z1 = np.percentile(z, [1, 99])
    size = max(x1 - x0, z1 - z0, 1e-3) / cells
    nx, nz = max(4, int(math.ceil((x1 - x0) / size))), max(4, int(math.ceil((z1 - z0) / size)))
    ix = np.clip(((x - x0) / size).astype(int), 0, nx - 1)
    iz = np.clip(((z - z0) / size).astype(int), 0, nz - 1)
    lum = shading[ys, xs].astype(np.float64) if shading is not None else lin @ LUMA
    total = np.zeros((nz, nx), np.float32)
    count = np.zeros((nz, nx), np.float32)
    np.add.at(total, (iz, ix), lum)
    np.add.at(count, (iz, ix), 1)
    blur = lambda img: cv2.GaussianBlur(img, (0, 0), 1.2)  # noqa: E731   (normalised convolution fills gaps)
    cell_lum = blur(total) / np.maximum(blur(count), 1e-6)
    filled = blur(count) > 1e-3
    shade_y, lit_y = np.percentile(lum, [10, 90])
    shade = lin[lum <= shade_y].mean(0)
    if sun_share is not None:                 # measured light: lit = 1, shade = ambient share, overcast = flat
        diffuse = sun_share < MIN_SUN_SHARE
        a = 1.0 - sun_share
        vis = np.ones_like(cell_lum) if diffuse else np.clip((cell_lum / max(lit_y, 1e-6) - a) / max(1 - a, 1e-3), 0, 1)
        vis[~filled] = 1.0
        lit = lin[lum >= lit_y].mean(0)
        return {"map": vis.astype(np.float32), "diffuse": bool(diffuse), "lit": lit.tolist(), "shade": shade.tolist(),
                "bounds": [round(float(v), 3) for v in (x0, z0, x0 + nx * size, z0 + nz * size)]}
    # Sunlit pixels with a clipped channel (bright yellow leaves clip in red) would bias the lit colour.
    unclipped = reference[ys, xs].max(axis=1) < 250
    lit_set = (lum >= lit_y) & unclipped
    lit = lin[lit_set].mean(0) if lit_set.sum() >= 50 else lin[lum >= lit_y].mean(0)
    diffuse = bool(lit_y < 1.25 * max(shade_y, 1e-4))
    vis = np.ones_like(cell_lum) if diffuse else np.clip((cell_lum - shade_y) / max(lit_y - shade_y, 1e-6), 0, 1)
    vis[~filled] = 1.0 if diffuse else float(np.median(vis[filled])) if filled.any() else 1.0
    return {"map": vis.astype(np.float32), "bounds": [round(float(v), 3) for v in (x0, z0, x0 + nx * size, z0 + nz * size)],
            "diffuse": diffuse, "lit": lit.tolist(), "shade": shade.tolist()}


MAX_KEY_RATIO = 6.0     # sunlit : shaded irradiance for a surface facing the sun; outdoor scenes are roughly 3-10
MIN_SUN_SHARE = 0.1     # sun share of the light on level ground below this: overcast (no key light, no cast shadow)


def key_and_ambient_from_share(share: float, key: np.ndarray) -> tuple[list, list]:
    """Neutral key and ambient from the sun's share of the irradiance on level ground (DiffusionLight):
    ambient + key * L.y = 1 with key * L.y = share; key : ambient capped at MAX_KEY_RATIO as in key_and_ambient."""
    if share < MIN_SUN_SHARE:
        return [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    ly = max(float(key[1]), math.sin(math.radians(MIN_ELEVATION_DEG)))
    share = min(share, MAX_KEY_RATIO * ly / (1 + MAX_KEY_RATIO * ly))
    return [round(share / ly, 4)] * 3, [round(1 - share, 4)] * 3


def key_and_ambient(lit, shade, key: np.ndarray, diffuse: bool) -> tuple[list, list]:
    """Neutral key and ambient intensities from the shaded / lit ground luminance ratio, normalised so a fully lit,
    upward-facing surface is white: ambient + key * L.y = 1.

    Ground model: colour = albedo * (ambient + visibility * key * L.y). The key : ambient ratio is capped at
    MAX_KEY_RATIO, because albedo differences between lit and shaded patches otherwise read as an implausibly hard
    light. The colours are neutral on purpose: on real ground (yellow leaves in sun, brown litter in shade) the
    per-channel ratio measures albedo, not skylight vs sunlight, and gave a cyan sun. Colour comes from
    harmonisation instead; ground_tint() reports the measured ratio."""
    lit, shade = np.asarray(lit, float), np.asarray(shade, float)
    if diffuse:
        return [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    ly = max(float(key[1]), math.sin(math.radians(MIN_ELEVATION_DEG)))
    # Brightness: the shaded / lit luminance ratio r, floored so key : ambient = (1 - r) / (r L.y) <= MAX_KEY_RATIO.
    r = float(shade @ LUMA) / max(float(lit @ LUMA), 1e-4)
    r = float(np.clip(r, 1 / (1 + MAX_KEY_RATIO * ly), 0.95))
    ambient, key_color = r, (1 - r) / ly
    return [round(key_color, 4)] * 3, [round(ambient, 4)] * 3


def ground_tint(lit, shade) -> list:
    """Per-channel shaded / lit ratio relative to its luminance (diagnostic only; see key_and_ambient)."""
    lit, shade = np.asarray(lit, float), np.asarray(shade, float)
    ratio = shade / np.maximum(lit, 1e-4)
    return [round(float(v), 4) for v in ratio / max(float(ratio @ LUMA), 1e-4)]


def prepare_scene(result: dict, a=None) -> dict:
    """Add the scene-level lighting to a calibrated scene folder (calibrate_background.calibrate's return value)."""
    folder, scene, fit, reference = Path(result["folder"]), result["scene"], result["fit"], result["reference"]
    geometry = result["geometry"]
    distance = scene["camera"]["distance"]
    valid = fit["valid"] & (np.linalg.norm(geometry["normal"], axis=-1) > 0.5)
    ys, xs = np.nonzero(valid)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ys), min(40000, len(ys)), replace=False) if len(ys) else np.zeros(0, int)
    n_app = camera_to_app(geometry["normal"][ys[pick], xs[pick]].astype(np.float64), fit["frame"])
    lum = linear(reference[ys[pick], xs[pick]]) @ LUMA
    mode = getattr(a, "light_models", "auto") if a is not None else "auto"
    learned = scene_light.load_cache(result.get("cache")) if mode != "off" else {}
    if mode == "require" and "envmap" not in learned:
        raise SystemExit(f"no DiffusionLight map in {result.get('cache')}: run the light stage "
                         "(tools/slurm/light.sbatch, submitted by submit.py scene) before assemble")
    sun_share, light_info = None, {"source": "heuristic"}
    if "envmap" in learned:
        env = scene_light.envmap_light(learned["envmap"], fit["frame"])
        sun_share, clip_info = scene_light.combine_share(env["share"], learned.get("sky"))
        light_info = {"source": "diffusionlight", **env, **clip_info, "sunShare": sun_share,
                      "sky": learned.get("sky"), "probe": learned.get("envmapInfo")}
    if sun_share is not None and env["direction"] is not None:
        key = np.array(env["direction"], float)
        key_info = {"estimated": True, "source": "diffusionlight"}
        if key[1] < math.sin(math.radians(MIN_FIT_ELEVATION_DEG)):
            key_info = {"estimated": False, "fitDirection": env["direction"],
                        "reason": "DiffusionLight's sun is on the horizon (unreliable)"}
            key = DEFAULT_KEY.copy()
    else:
        key, key_info = key_direction(n_app, lum)
        if sun_share is not None:
            key_info["reason"] = key_info.get("reason", "") + "; DiffusionLight found no sun"
    shadow_direction, guard_notes = guard_shadow(key)
    gl = ground_light(reference, fit, distance, shading=learned.get("shading"), sun_share=sun_share)
    if sun_share is not None:
        key_color, ambient = key_and_ambient_from_share(sun_share, key)
    else:
        key_color, ambient = key_and_ambient(gl["lit"], gl["shade"], key, gl["diffuse"])

    cv2.imwrite(str(folder / "ground-light.png"), np.uint8(np.clip(gl["map"] * 255 + 0.5, 0, 255)))
    pixels = reference.reshape(-1, 3)          # whole frame: closer to the illuminant (gray world) than the ground's albedo
    bg_stats = color_stats(linear(pixels[rng.choice(len(pixels), min(40000, len(pixels)), replace=False)]))
    fg_stats = scene.get("preparation", {}).get("foreground", {}).get("relight", {}).get("foreground") \
        or (scene.get("preparation", {}).get("relight") or {}).get("foreground")
    lighting = scene.get("lighting", {})
    lighting.update({
        "enabled": True, "strength": 0.8, "delight": 0.5, "wrap": 0.35, "contactAO": 0.5, "selfShadow": True,
        "key": {"direction": [round(float(v), 4) for v in key], "color": key_color},
        "ambient": ambient,
        "groundMap": {"src": "ground-light.png", "bounds": gl["bounds"]},
    })
    scene["lighting"] = lighting
    scene["media"]["groundLight"] = "ground-light.png"
    scene["shadow"] = {**scene.get("shadow", {}), "direction": shadow_direction, "directionSource": "estimated",
                       "mode": "volume" if "geometry" in scene["media"] else "silhouette"}
    if fg_stats:
        scene["appearance"] = {**scene.get("appearance", {}), **harmonise(fg_stats, bg_stats)}
    report = {"key": {**key_info, "direction": lighting["key"]["direction"], "color": key_color,
                      "elevationDeg": round(math.degrees(math.asin(float(np.clip(key[1], -1, 1)))), 2)},
              "ambient": ambient, "shadow": {"direction": shadow_direction, **guard_notes},
              "ground": {"bounds": gl["bounds"], "diffuse": gl["diffuse"], "litLinear": gl["lit"], "shadeLinear": gl["shade"],
                         "shadeTint": ground_tint(gl["lit"], gl["shade"]),
                         "measure": "intrinsic shading" if learned.get("shading") is not None else "frame luminance"},
              "light": light_info,
              "harmonisation": {"background": bg_stats, "foreground": fg_stats, "appearance": scene.get("appearance")},
              "limits": "Single-view estimate: monocular normals, one background frame, guessed subject thickness."}
    scene.setdefault("preparation", {})["lighting"] = report
    (folder / "scene.json").write_text(json.dumps(scene, indent=2) + "\n")
    (folder / "relight-report.json").write_text(json.dumps(report, indent=2) + "\n")
    preview(folder / "relight-preview.jpg", reference, scene, key, gl)
    if guard_notes.get("warning"):
        print("warning: " + guard_notes["warning"])
    print(f"scene light: {light_info['source']}" + (f", sun share {sun_share:.2f}" if sun_share is not None else ""))
    print(f"key light {'estimated' if key_info['estimated'] else 'default (' + key_info['reason'] + ')'}: "
          f"direction {lighting['key']['direction']}, colour {key_color}, ambient {ambient}; shadow {shadow_direction}")
    return scene


def preview(path: Path, reference: np.ndarray, scene: dict, key: np.ndarray, gl: dict):
    """Background with the key direction arrow (screen projection of the horizontal part) and the ground map inset."""
    img = cv2.cvtColor(reference, cv2.COLOR_RGB2BGR).copy()
    h, w = img.shape[:2]
    c = np.array([w * 0.5, h * 0.25])
    d = np.array([key[0], -key[1]])
    d = d / max(np.linalg.norm(d), 1e-6) * min(w, h) * 0.15
    cv2.arrowedLine(img, tuple(int(v) for v in c - d), tuple(int(v) for v in c), (0, 220, 255), 4, tipLength=0.25)
    cv2.putText(img, f"key {np.round(key, 2).tolist()}  shadow {scene['shadow']['direction']}", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
    inset = cv2.resize(np.uint8(gl["map"][::-1] * 255), (w // 4, max(1, int(w // 4 * gl["map"].shape[0] / gl["map"].shape[1]))),
                       interpolation=cv2.INTER_NEAREST)
    ih, iw = min(inset.shape[0], h), inset.shape[1]
    img[h - ih:h, w - iw:w] = cv2.cvtColor(inset[:ih], cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
