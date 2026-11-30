#!/usr/bin/env python3
"""Learned scene-light estimates for the background, used by tools/relight_prep.py prepare_scene.

Three models, each run once per background on its temporal-median frame and cached in scenes/calibration/<id>/:

    envmap.npy / envmap.json   DiffusionLight (tools/diffusionlight_probe.py, its own image; light.sbatch): an HDR
                               environment map from a chrome ball painted into the frame -> key-light direction and the
                               sun's share of the light on the ground (overcast skies have no sun peak)
    shading.npy                Intrinsic (Careaga & Aksoy): diffuse shading with albedo removed -> the ground light map
                               measures light, not dark asphalt or black cars
    sky.json                   CLIP zero-shot: sunny vs overcast, a cross-check on the sun's share

analyse_background() runs the last two (calibrate stage, main image). envmap_light() and the readers are pure numpy,
so tests and machines without the models use them (and fall back to relight_prep's single-image heuristics when a
cache file is missing).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722])
SUN_CONE_DEG = 15.0          # DiffusionLight paints a blurred sun: collect its energy within this cone of the peak
MIN_SUN_ELEVATION_DEG = 3.0  # a "sun" below this is a bright horizon or building, not the key light
# The exposure bracket stops at EV -5, so the painted sun is clipped at ~32x the EV 0 white: its energy is
# underestimated. The gain restores a plausible sun share on clear days; recheck it in the cluster validation.
SUN_SHARE_GAIN = 2.0
MAX_SUN_SHARE = 0.85         # the sky always contributes some light on the ground
CLIP_MODEL = "openai/clip-vit-large-patch14"
CLIP_PROMPTS = {
    "sun": ["a photo taken in bright direct sunlight with hard shadows", "a photo taken on a clear sunny day"],
    "overcast": ["a photo taken on an overcast day with soft light and no shadows", "a photo taken on a cloudy, rainy day",
                 "a photo taken on a grey, hazy day"],
}
INTRINSIC_WEIGHTS = "v2.1"


# ---------------------------------------------------------------- DiffusionLight environment map

def envmap_directions(height: int, width: int) -> np.ndarray:
    """Unit directions of an equirectangular DiffusionLight map in the camera's VIEW frame (right, up, towards the
    camera), plus the solid angle per pixel: shape (H, W, 4).

    ball2envmap.py ("Blender convention"): column -> azimuth theta in [0, 2 pi], row -> polar angle phi in [0, pi]
    (row 0 = zenith), R = (sin phi cos theta, sin phi sin theta, cos phi). It looks the ball up with the camera on +x
    (I = (1, 0, 0)) and image u = (1 - N.y) / 2, v = (1 - N.z) / 2: +y is image-left, +z image-up, +x towards the
    camera. So in view terms: right = -R.y, up = R.z, towards the camera = R.x."""
    theta = np.linspace(0, 2 * np.pi, width)
    phi = np.linspace(0, np.pi, height)
    theta, phi = np.meshgrid(theta, phi, indexing="xy")
    r = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1)
    view = np.stack([-r[..., 1], r[..., 2], r[..., 0]], axis=-1)
    solid = np.sin(phi) * (np.pi / max(height - 1, 1)) * (2 * np.pi / max(width - 1, 1))
    return np.concatenate([view, solid[..., None]], axis=-1)


def view_to_app(view: np.ndarray, frame) -> np.ndarray:
    """VIEW-frame directions (right, up, towards the camera) -> app world, through the calibrated ground frame."""
    cv = np.stack([view[..., 0], -view[..., 1], -view[..., 2]], axis=-1)       # OpenCV: x right, y down, z forward
    return np.stack([cv @ frame.right, cv @ frame.n_up, -(cv @ frame.forward)], axis=-1)


def envmap_light(env: np.ndarray, frame) -> dict:
    """Key direction (app world, towards the light) and the sun's share of the irradiance on level ground.

    share = E_sun * L.y / E_ground over the upper hemisphere; 0 under an overcast sky (no peak). The returned
    'share' has SUN_SHARE_GAIN applied and is capped at MAX_SUN_SHARE; 'rawShare' is the map's own value."""
    env = np.asarray(env, np.float64)
    h, w = env.shape[:2]
    grid = envmap_directions(h, w)
    d = view_to_app(grid[..., :3], frame)
    solid = grid[..., 3]
    y = np.clip(env, 0, None) @ LUMA
    upper = d[..., 1] > 0
    e_ground = float((y * np.clip(d[..., 1], 0, None) * solid).sum())
    sky = float(np.median(y[upper])) if upper.any() else 0.0
    info = {"groundIrradiance": round(e_ground, 6), "skyMedian": round(sky, 6)}
    candidates = d[..., 1] > math.sin(math.radians(MIN_SUN_ELEVATION_DEG))
    if e_ground <= 0 or not candidates.any():
        return {**info, "direction": None, "share": 0.0, "rawShare": 0.0, "peakRatio": 0.0}
    peak_index = np.unravel_index(np.argmax(np.where(candidates, y, -1)), y.shape)
    peak = d[peak_index]
    cone = (d @ peak) > math.cos(math.radians(SUN_CONE_DEG))
    excess = np.clip(y - sky, 0, None) * cone
    weights = excess * solid
    if weights.sum() <= 0:
        return {**info, "direction": None, "share": 0.0, "rawShare": 0.0, "peakRatio": 1.0}
    direction = (d * weights[..., None]).reshape(-1, 3).sum(0)
    direction /= np.linalg.norm(direction)
    e_sun = float(weights.sum())                       # normal-incidence irradiance of the sun disc above the sky
    raw = float(np.clip(e_sun * max(direction[1], 0) / e_ground, 0, 1))
    return {**info, "direction": [round(float(v), 4) for v in direction], "rawShare": round(raw, 4),
            "share": round(min(MAX_SUN_SHARE, raw * SUN_SHARE_GAIN), 4),
            "peakRatio": round(float(y[peak_index] / max(sky, 1e-9)), 2),
            "elevationDeg": round(math.degrees(math.asin(np.clip(direction[1], -1, 1))), 2)}


def combine_share(env_share: float, sky: dict | None) -> tuple[float, dict]:
    """The sun share after the CLIP cross-check: a confidently overcast frame removes a painted sun (DiffusionLight
    can hallucinate one); a sunny verdict never adds a sun the map does not have."""
    if not sky:
        return env_share, {"clipFactor": None}
    factor = float(np.clip((sky["sun"] - 0.2) / 0.4, 0, 1))
    return round(env_share * factor, 4), {"clipFactor": round(factor, 3)}


# ---------------------------------------------------------------- Intrinsic + CLIP (main image, calibrate stage)

def intrinsic_shading(reference: np.ndarray, device: str) -> np.ndarray:
    """Luminance of the diffuse shading (albedo removed), float32 at the reference's size. Linear, arbitrary scale."""
    import cv2
    from intrinsic.pipeline import load_models, run_pipeline
    models = load_models(INTRINSIC_WEIGHTS, device=device)
    out = run_pipeline(models, reference.astype(np.float32) / 255.0, device=device)
    shading = np.asarray(out["dif_shd"], np.float32)
    lum = shading @ LUMA.astype(np.float32) if shading.ndim == 3 else shading
    h, w = reference.shape[:2]
    return cv2.resize(lum, (w, h), interpolation=cv2.INTER_LINEAR)


def sky_condition(reference: np.ndarray, device: str) -> dict:
    """CLIP zero-shot probabilities {'sun': p, 'overcast': 1 - p, 'prompts': {...}}."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    texts = CLIP_PROMPTS["sun"] + CLIP_PROMPTS["overcast"]
    inputs = processor(text=texts, images=Image.fromarray(reference), return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        probs = model(**inputs).logits_per_image.softmax(-1)[0].float().cpu().numpy()
    sun = float(probs[:len(CLIP_PROMPTS["sun"])].sum())
    return {"sun": round(sun, 4), "overcast": round(1 - sun, 4), "model": CLIP_MODEL,
            "prompts": {t: round(float(p), 4) for t, p in zip(texts, probs)}}


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def analyse_background(cache: Path, reference: np.ndarray, device: str, mode: str = "auto") -> dict:
    """Run (or reuse) Intrinsic shading and the CLIP sky verdict for this cached median frame.

    mode 'require' fails when a model is unavailable (the cluster jobs), 'auto' warns and skips, 'off' does nothing.
    The cache stamp is median.png's size and mtime, so a recomputed median recomputes these."""
    if mode == "off":
        return {}
    cache = Path(cache)
    median = cache / "median.png"
    stamp = {"median": [median.stat().st_size, median.stat().st_mtime_ns]} if median.exists() else {}
    stamp_path = cache / "scene-light.json"
    fresh = stamp_path.exists() and json.loads(stamp_path.read_text()).get("stamp") == stamp
    done = {}
    jobs = (("shading", cache / "shading.npy", lambda dev: np.save(cache / "shading.npy",
                                                                   intrinsic_shading(reference, dev).astype(np.float16))),
            ("sky", cache / "sky.json", lambda dev: (cache / "sky.json").write_text(
                json.dumps(sky_condition(reference, dev), indent=2) + "\n")))
    dev = None
    for name, path, run in jobs:
        if fresh and path.exists():
            done[name] = "cached"
            continue
        try:
            dev = dev or resolve_device(device)
            run(dev)
            done[name] = "computed"
        except ImportError as error:
            if mode == "require":
                raise SystemExit(f"scene light: {name} model unavailable ({error}); install requirements-light.txt")
            print(f"warning: scene light {name} skipped ({error}); using the single-image heuristic")
            path.unlink(missing_ok=True)
    stamp_path.write_text(json.dumps({"stamp": stamp, "done": done}) + "\n")
    print(f"scene light: {done}")
    return done


def load_cache(cache: Path | None) -> dict:
    """{'envmap': array, 'envmapInfo': dict, 'shading': array, 'sky': dict}, each only when present."""
    out = {}
    if not cache:
        return out
    cache = Path(cache)
    if (cache / "envmap.npy").exists():
        out["envmap"] = np.load(cache / "envmap.npy").astype(np.float32)
        info = cache / "envmap.json"
        out["envmapInfo"] = json.loads(info.read_text()) if info.exists() else {}
    if (cache / "shading.npy").exists():
        out["shading"] = np.load(cache / "shading.npy").astype(np.float32)
    if (cache / "sky.json").exists():
        out["sky"] = json.loads((cache / "sky.json").read_text())
    return out
