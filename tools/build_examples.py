"""Build real, animated demo pairs from selected original-resolution DAVIS frames.

Run fetch_real_media.py first. Dataset annotations supply the alpha masks;
registration and occluder depth are approximate preparation, not learned geometry.
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from prepare import contact_anchor, mask_bounds

SOURCE = Path("scenes/real-sources/DAVIS")
OUT = Path("web/assets/examples")
FPS = 24
SIZE = (1280, 720)
CAMERA = {"height": 1.65, "distance": 8, "targetZ": 0, "fov": 52}


def source_paths(sequence):
    images = sorted((SOURCE / "JPEGImages/Full-Resolution" / sequence).glob("*.jpg"))
    masks = sorted((SOURCE / "Annotations/Full-Resolution" / sequence).glob("*.png"))
    if not images or len(images) != len(masks):
        raise ValueError(f"Missing matching RGB/annotation frames: {sequence}")
    return images, masks


def read_mask(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return np.uint8(np.any(image[:, :, :3] != 0, axis=2) if image.ndim == 3 else image != 0)


class Encoder:
    def __init__(self, path, size, lossless=False):
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libvpx-vp9",
                   "-b:v", "0", "-crf", "0" if lossless else "20", "-deadline", "good", "-cpu-used", "4",
                   "-threads", "2", "-row-mt", "1", "-g", str(FPS * 2), "-pix_fmt", "yuv420p"]
        if lossless:
            command.extend(["-lossless", "1"])
        self.process = subprocess.Popen(command + [str(path)], stdin=subprocess.PIPE)

    def write(self, image):
        self.process.stdin.write(np.ascontiguousarray(image).tobytes())

    def close(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise ValueError("FFmpeg failed to encode an example video.")


def make_foreground(sequence):
    images, masks = source_paths(sequence)
    bounds, anchors = [], []
    for path in masks:
        alpha = read_mask(path).astype(np.float32)
        bound = mask_bounds(alpha)
        if bound is None:
            raise ValueError(f"Empty foreground annotation: {path}")
        bounds.append(bound)
        anchors.append(contact_anchor(alpha, bound))
    source = cv2.imread(str(images[0]))
    source_h, source_w = source.shape[:2]
    anchors = np.asarray(anchors) * [source_w, source_h]
    # A fixed scale preserves actual pose/height changes, including articulated limbs.
    widths = [r - l for l, t, r, b in bounds]
    heights = [b - t for l, t, r, b in bounds]
    scale = min(550 / np.median(heights), 820 / max(widths), 635 / max(heights))
    canvas_size = (960, 720)
    target_anchor = np.array([480, 674])
    metadata = {"frames": len(images), "anchor": (target_anchor / canvas_size).tolist(),
                "referenceHeight": float(np.median(heights) * scale / canvas_size[1]), "source": sequence}
    if "--force" not in sys.argv and all((OUT / "media" / f"{sequence}-{kind}.webm").is_file() and (OUT / "media" / f"{sequence}-{kind}.webm").stat().st_size > 1000 for kind in ["object", "mask"]):
        print(f"Foreground {sequence}: reusing encoded frames", flush=True)
        return metadata
    rgb_writer = Encoder(OUT / "media" / f"{sequence}-object.webm", canvas_size)
    mask_writer = Encoder(OUT / "media" / f"{sequence}-mask.webm", canvas_size, lossless=True)
    previous = anchors[0].copy()
    try:
        for index, (image_path, mask_path) in enumerate(zip(images, masks)):
            image = cv2.imread(str(image_path))
            mask = read_mask(mask_path)
            # Reject tiny compression/annotation jitter, while following real source translation.
            previous = previous * .2 + anchors[index] * .8
            matrix = np.float32([[scale, 0, target_anchor[0] - previous[0] * scale],
                                 [0, scale, target_anchor[1] - previous[1] * scale]])
            # Extend foreground color into a narrow boundary band before alpha sampling.
            weight = cv2.blur(mask.astype(np.float32), (5, 5))
            color = cv2.blur(image.astype(np.float32) * mask[:, :, None], (5, 5)) / np.maximum(weight[:, :, None], .001)
            edge = (mask == 0) & (weight > 0)
            image[edge] = np.uint8(np.clip(color[edge], 0, 255))
            rgb = cv2.warpAffine(image, matrix, canvas_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            alpha = cv2.warpAffine(mask.astype(np.float32), matrix, canvas_size, flags=cv2.INTER_LINEAR)
            alpha = cv2.GaussianBlur(alpha, (3, 3), .45)
            rgb_writer.write(rgb)
            byte = np.uint8(np.clip(alpha * 255, 0, 255))
            mask_writer.write(cv2.cvtColor(byte, cv2.COLOR_GRAY2BGR))
    finally:
        rgb_writer.close(); mask_writer.close()
    print(f"Foreground {sequence}: {len(images)} animated frames", flush=True)
    return metadata


def largest_rectangle(binary):
    heights = np.zeros(binary.shape[1], np.int32)
    best = (0, 0, 0, 0, 0)
    for y, row in enumerate(binary):
        heights = np.where(row, heights + 1, 0)
        stack = []
        for x in range(len(heights) + 1):
            current = int(heights[x]) if x < len(heights) else 0
            start = x
            while stack and stack[-1][1] > current:
                left, height = stack.pop()
                area = (x - left) * height
                if area > best[0]:
                    best = (area, left, y - height + 1, x - left, height)
                start = left
            if not stack or stack[-1][1] < current:
                stack.append((start, current))
    return best[1:]


def ground_from_uv(uv, camera=CAMERA):
    pitch = math.atan2(camera["height"], camera["distance"] - camera["targetZ"])
    focal = SIZE[1] / (2 * math.tan(math.radians(camera["fov"]) / 2))
    dy = (SIZE[1] / 2 - uv[1] * SIZE[1]) / focal
    dx = (uv[0] * SIZE[0] - SIZE[0] / 2) / focal
    ray_y = dy * math.cos(pitch) - math.sin(pitch)
    if ray_y >= -.001:
        raise ValueError("The requested placement must be below the ground horizon.")
    t = -camera["height"] / ray_y
    return [dx * t, camera["distance"] + (-dy * math.sin(pitch) - math.cos(pitch)) * t]


def make_background(sequence):
    images, masks = source_paths(sequence)
    count = min(len(images), 72)
    images, masks = images[:count], masks[:count]
    size = (960, 540)
    first = cv2.resize(cv2.imread(str(images[0])), size)
    reference = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    background = 1 - cv2.resize(read_mask(masks[0]), size, interpolation=cv2.INTER_NEAREST)
    background = cv2.erode(background, np.ones((19, 19), np.uint8))
    points = cv2.goodFeaturesToTrack(reference, 900, .015, 9, mask=background)
    matrices, common = [], np.ones(reference.shape, np.uint8)
    previous = np.float32([[1, 0, 0], [0, 1, 0]])
    successful = 0
    for index, path in enumerate(images):
        frame = cv2.resize(cv2.imread(str(path)), size)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if index:
            tracked, status, errors = cv2.calcOpticalFlowPyrLK(reference, gray, points, None, winSize=(31, 31), maxLevel=4)
            valid = (status[:, 0] == 1) & (errors[:, 0] < 30)
            if valid.sum() >= 15:
                matrix, inliers = cv2.estimateAffinePartial2D(tracked[valid], points[valid], method=cv2.RANSAC, ransacReprojThreshold=2)
                if matrix is not None and inliers.sum() >= 12 and .8 < math.hypot(matrix[0, 0], matrix[0, 1]) < 1.2:
                    previous = matrix.astype(np.float32); successful += 1
        matrices.append(previous.copy())
        valid = cv2.warpAffine(np.ones(reference.shape, np.uint8), previous, size, flags=cv2.INTER_NEAREST)
        common &= valid
    x, y, width, height = largest_rectangle(common)
    if width * height < size[0] * size[1] * .38:
        raise ValueError(f"Not enough stable ground remains in {sequence}; shorten the clip.")
    aspect = SIZE[0] / SIZE[1]
    if width / height > aspect:
        trimmed = round(height * aspect); x += (width - trimmed) // 2; width = trimmed
    else:
        trimmed = round(width / aspect); y += (height - trimmed) // 2; height = trimmed
    rgb_writer = Encoder(OUT / "media" / f"{sequence}-background.webm", SIZE)
    depth_writer = Encoder(OUT / "media" / f"{sequence}-depth.webm", SIZE, lossless=True)
    pitch = math.atan2(CAMERA["height"], CAMERA["distance"])
    focal = SIZE[1] / (2 * math.tan(math.radians(CAMERA["fov"]) / 2))
    rows = np.arange(SIZE[1], dtype=np.float32)
    ray_z = -(SIZE[1] / 2 - rows) / focal * math.sin(pitch) - math.cos(pitch)
    try:
        for index, (path, mask_path, matrix) in enumerate(zip(images, masks, matrices)):
            image = cv2.resize(cv2.imread(str(path)), size)
            annotation = cv2.resize(read_mask(mask_path), size, interpolation=cv2.INTER_NEAREST)
            image = cv2.warpAffine(image, matrix, size)[y:y + height, x:x + width]
            annotation = cv2.warpAffine(annotation, matrix, size, flags=cv2.INTER_NEAREST)[y:y + height, x:x + width]
            image = cv2.resize(image, SIZE, interpolation=cv2.INTER_CUBIC)
            annotation = cv2.resize(annotation, SIZE, interpolation=cv2.INTER_NEAREST)
            depth = np.full(SIZE[::-1], 255, np.uint8)
            bounds = mask_bounds(annotation.astype(np.float32))
            if bounds:
                left, top, right, bottom = bounds
                _, actor_z = ground_from_uv([.5, max(.4, bottom / SIZE[1])])
                axial = (actor_z - CAMERA["distance"]) / ray_z
                values = np.uint8(np.clip((axial - 1) / 29 * 255, 0, 255))
                depth = np.where(annotation > 0, values[:, None], depth).astype(np.uint8)
            rgb_writer.write(image)
            depth_writer.write(cv2.cvtColor(depth, cv2.COLOR_GRAY2BGR))
            if index == 0:
                cv2.imwrite(str(OUT / "media" / f"{sequence}-background.jpg"), image)
    finally:
        rgb_writer.close(); depth_writer.close()
    print(f"Background {sequence}: {count} frames, crop {width}x{height}, registered {successful}/{count-1}", flush=True)
    return {"frames": count, "source": sequence, "registration": "background-feature affine registration, fixed common crop",
            "registeredFrames": successful, "crop": [x, y, width, height],
            "depth": "Annotation-derived actor layer with approximate ground-calibrated depth; not a full scene reconstruction"}


EXAMPLES = [
    {"id": "courtyard-dog", "title": "Courtyard companion", "background": "breakdance-flare", "foreground": "dog",
     "description": "A walking retriever in a stone courtyard, with a spinning performer in the background.",
     "motion": "Walking dog", "height": .95, "foot": [.27, .84], "exposure": .95},
    {"id": "court-dog", "title": "Enclosure visitor", "background": "elephant", "foreground": "dog",
     "description": "A retriever in a steady enclosure view, with a moving elephant and detailed rocks and foliage.",
     "motion": "Walking dog", "height": .92, "foot": [.65, .85], "exposure": .94},
    {"id": "enclosure-camel", "title": "Safari crossing", "background": "elephant", "foreground": "camel",
     "description": "A walking camel joins an elephant enclosure with dust, foliage, rocks and layered movement.",
     "motion": "Walking camel", "height": 1.65, "foot": [.70, .87], "exposure": 1.02},
    {"id": "enclosure-performer", "title": "An unexpected stage", "background": "camel", "foreground": "breakdance-flare",
     "description": "An articulated breakdance performance in a detailed outdoor enclosure. Spin, balance and fabric motion.",
     "motion": "Spinning performer", "height": 1.15, "foot": [.62, .95], "exposure": 1.0, "occlusion": False},
]


def main():
    (OUT / "media").mkdir(parents=True, exist_ok=True)
    if "--manifests-only" in sys.argv:
        existing = [json.loads(path.read_text()) for path in OUT.glob("*/scene.json")]
        foregrounds = {scene["preparation"]["foreground"]["source"]: scene["preparation"]["foreground"] for scene in existing}
        backgrounds = {scene["preparation"]["background"]["source"]: scene["preparation"]["background"] for scene in existing}
    else:
        foregrounds = {name: make_foreground(name) for name in sorted({item["foreground"] for item in EXAMPLES})}
        backgrounds = {name: make_background(name) for name in sorted({item["background"] for item in EXAMPLES})}
    catalog = {"version": 1, "default": "courtyard-dog", "examples": []}
    for item in EXAMPLES:
        directory = OUT / item["id"]; directory.mkdir(exist_ok=True)
        fg, bg = foregrounds[item["foreground"]], backgrounds[item["background"]]
        manifest = {
            "version": 1, "name": item["title"], "output": {"width": 1280, "height": 720}, "camera": CAMERA,
            "object": {"height": item["height"], "referenceHeight": fg["referenceHeight"], "anchor": fg["anchor"],
                       "position": ground_from_uv(item["foot"]), "speed": 1.5, "anchors": []},
            "extraction": "mask", "shadow": {"opacity": .74, "radius": .35, "direction": [.85, -.5], "softness": .035},
            "appearance": {"exposure": item["exposure"], "warmth": -.03},
            "occlusion": {"enabled": item.get("occlusion", True), "near": 1, "far": 30, "softness": .12},
            "playback": {"duration": min(fg["frames"], bg["frames"]) / FPS, "loop": True},
            "media": {"background": f"../media/{item['background']}-background.webm", "depth": f"../media/{item['background']}-depth.webm",
                      "object": f"../media/{item['foreground']}-object.webm", "mask": f"../media/{item['foreground']}-mask.webm"},
            "preparation": {"method": "Original-resolution real DAVIS footage with supplied manual masks; no learned extraction claim",
                            "fps": FPS, "foreground": fg, "background": bg, "license": "CC BY-NC 4.0", "credits": "../credits.html",
                            "animation": "Original articulated source motion; source translation normalized to a support anchor; fixed spatial scale preserves pose changes"},
        }
        if not item.get("occlusion", True):
            manifest["preparation"]["placementNote"] = "Foreground performer is placed in front; approximate background-actor depth is disabled for this preset."
        if item["id"] == "court-dog":
            manifest["preparation"]["replacementNote"] = "Replaces Courtside visitor's panning tennis source with the registered enclosure video; the legacy example URL is retained."
        (directory / "scene.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if not (directory / "poster.jpg").exists():
            shutil.copy2(OUT / "media" / f"{item['background']}-background.jpg", directory / "poster.jpg")
        catalog["examples"].append({key: item[key] for key in ["id", "title", "description", "motion"]} |
                                    {"kind": "real", "manifest": f"assets/examples/{item['id']}/scene.json", "poster": f"assets/examples/{item['id']}/poster.jpg"})
    garden = Path("web/assets/demo/scene.json")
    scene = json.loads(garden.read_text()); scene["playback"]["loop"] = True
    scene["shadow"] = {"opacity": .74, "radius": .35, "direction": [.85, -.5], "softness": .035}
    garden.write_text(json.dumps(scene, indent=2) + "\n")
    catalog["examples"].append({"id": "garden", "title": "Garden robot", "description": "The original illustrated garden, with a waving, stepping toy and a known-depth post.",
                               "motion": "Wave and step", "kind": "synthetic", "manifest": "assets/demo/scene.json", "poster": "assets/demo/poster.jpg"})
    # A true garden composite poster is normally bundled; capture:examples refreshes it.
    if not Path("web/assets/demo/poster.jpg").exists():
        image = cv2.imread(str(OUT / "media" / "breakdance-flare-background.jpg"))
        cv2.imwrite("web/assets/demo/poster.jpg", image)
    (OUT / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    shutil.copy2(SOURCE / "README.md", OUT / "DAVIS-README.md")
    shutil.copy2(SOURCE / "SOURCES.md", OUT / "DAVIS-SOURCES.md")
    print("Built four real video pairs plus the original animated garden.", flush=True)


if __name__ == "__main__":
    main()
