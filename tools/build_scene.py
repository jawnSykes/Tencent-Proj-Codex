#!/usr/bin/env python3
"""Build a scene from your own foreground video and your own static-camera background.

Stages (each one resumable; the cluster runs them as separate Slurm jobs via tools/slurm/submit.py scene):

    segment    normalise the object video (constant frame rate, short side <= --max-short, VP9 WebM), then SAM 2
               mask from your --box / --point prompt (given in SOURCE pixels; scaled here)
    calibrate  temporal-median background frame + Depth Pro 2 geometry, Intrinsic shading and the CLIP sky verdict
               (cached in scenes/calibration/<id>/)
    (light)    DiffusionLight environment map from the median frame: tools/diffusionlight_probe.py in its own image
               (tools/slurm/light.sbatch, between calibrate and assemble); without it the light is estimated
               from the frame alone
    assemble   prepare.py (supplied mask -> anchor track, reference height) -> relight preprocessing
               (tools/relight_prep.py) -> calibrated scene folder <work>/bundle/<id>/ + catalog-entry.json
    all        the three above, in order, on this machine
    install    copy a bundle into web/assets/local-scenes/ and add it to the local catalog

    python tools/build_scene.py all --object fg.mp4 --background bg.mp4 --box 410 120 260 520 --height 0.6 --id my-dog
    python tools/build_scene.py install artifacts/cluster/scenes/my-dog/bundle/my-dog

The work folder defaults to scenes/build/<id>/ (git-ignored). User footage is never written into git-tracked folders.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(path: Path) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(path))
    info = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)), "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    if info["width"] <= 0 or info["fps"] <= 0:
        raise SystemExit(f"cannot read {path}")
    return info


def normalised_size(width: int, height: int, max_short: int) -> tuple[int, int, float]:
    """Even output size with the short side at most max_short (never upscaled), and the scale applied."""
    scale = min(1.0, max_short / min(width, height))
    w, h = max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)
    return w, h, w / width


def scale_prompts(a, scale: float) -> list[str]:
    """segment_sam2.py prompt arguments in normalised-video pixels from source-pixel --box / --point."""
    out = []
    if a.box:
        out += ["--box", *(f"{v * scale:.2f}" for v in a.box)]
    for flag, points in (("--point", a.point), ("--negative-point", a.negative_point)):
        for x, y in points or []:
            out += [flag, f"{x * scale:.2f}", f"{y * scale:.2f}"]
    return out


def run(cmd: list[str]):
    print("+ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


# ---------------------------------------------------------------- stages

def stage_segment(a):
    work = a.work / "ingest"
    work.mkdir(parents=True, exist_ok=True)
    source = Path(a.object).resolve()
    info = probe(source)
    w, h, scale = normalised_size(info["width"], info["height"], a.max_short)
    obj = work / "object.webm"
    meta = {"source": source.name, "sourceSize": [info["width"], info["height"]], "size": [w, h], "scale": scale,
            "fps": round(info["fps"], 6), "start": a.object_start, "duration": a.object_duration}
    meta_path = work / "ingest.json"
    if not (obj.is_file() and meta_path.is_file() and json.loads(meta_path.read_text()) == meta):
        trim = (["-ss", f"{a.object_start:.3f}"] if a.object_start else []) + \
               (["-t", f"{a.object_duration:.3f}"] if a.object_duration else [])
        run([ffmpeg_exe(), "-y", "-loglevel", "error", *trim, "-i", source, "-an",
             "-vf", f"scale={w}:{h}:flags=area", "-fps_mode", "cfr", "-r", f"{info['fps']:.6f}",
             "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "24", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4",
             "-g", "12", "-pix_fmt", "yuv420p", obj])
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    if a.box_from_mask:            # bundled clips: prompt with the reference mask's bounds on the prompt frame
        import compare_masks
        a.box = [float(v) for v in compare_masks.reference_box(Path(a.box_from_mask), a.prompt_frame)]
    prompt = scale_prompts(a, scale)
    if not prompt:
        raise SystemExit("segment needs a prompt: --box and/or --point (source pixels)")
    mask_dir = a.work / "segment"
    mask_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, TOOLS / "segment_sam2.py", "--object", obj, "--output", mask_dir / "mask.webm", *prompt,
           "--prompt-frame", str(a.prompt_frame), "--checkpoint", a.checkpoint, "--device", a.device,
           "--feather", f"{a.feather:g}", "--resume"]
    if a.sam2_work_dir:
        cmd += ["--work-dir", a.sam2_work_dir]
    if a.offload:
        cmd += ["--offload"]
    run(cmd)


def calibration_args(a, extra=()):
    import calibrate_background as cb
    argv = [str(Path(a.background).resolve()), "--id", a.id, "--start", f"{a.start:g}",
            "--depth-backend", a.depth_backend, "--depthpro2-size", a.depthpro2_size, "--device", a.device, *extra]
    if a.title:
        argv += ["--title", a.title]
    if a.ground_polygon:
        argv += ["--ground-polygon", a.ground_polygon]
    return cb, cb.build_parser().parse_args(argv)


def stage_calibrate(a):
    cb, args = calibration_args(a)
    reference, _ = cb.background_geometry(args, Path(args.background).resolve(), a.id)
    if not a.no_relight:                # Intrinsic shading + CLIP sky verdict on the median frame (scene_light.py)
        import scene_light
        scene_light.analyse_background(cb.CACHE / a.id, reference, a.device, a.light_models)


def stage_assemble(a):
    obj, mask = a.work / "ingest" / "object.webm", a.work / "segment" / "mask.webm"
    for path, stage in ((obj, "segment"), (mask, "segment")):
        if not path.is_file():
            raise SystemExit(f"missing {path}: run the {stage} stage first")
    subject = a.work / "subject"
    if subject.exists():
        shutil.rmtree(subject)      # prepare.py refuses a non-empty output; this folder is regenerated each run
    run([sys.executable, TOOLS / "prepare.py", "--method", "mask", "--mask", mask, "--background", Path(a.background).resolve(),
         "--object", obj, "--output", subject, "--name", a.subject_name or a.id, "--height", f"{a.height:g}",
         "--temporal", "0"])
    (subject / f"background{Path(a.background).suffix.lower()}").unlink(missing_ok=True)   # calibration re-encodes it
    if not a.no_relight:
        import relight_prep
        relight_prep.prepare_subject(subject, a)
    cb, args = calibration_args(a, ["--subject-scene", str(subject), "--output-root", str(a.work / "bundle")])
    result = cb.calibrate(args)
    if not a.no_relight:
        relight_prep.prepare_scene(result, a)
    print(f"bundle: {a.work / 'bundle' / a.id}")


def stage_install(a):
    import calibrate_background as cb
    bundle = Path(a.bundle).resolve()
    entry = json.loads((bundle / "catalog-entry.json").read_text())
    target = cb.LOCAL / entry["id"]
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(bundle, target, ignore=shutil.ignore_patterns("catalog-entry.json"))
    cb.upsert_catalog(entry)
    print(f"installed {entry['id']}: npm start, then open http://localhost:4173/?example={entry['id']}")


# ---------------------------------------------------------------- CLI

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 fromfile_prefix_chars="@")   # @FILE: one argument per line (submit.py scene)
    ap.add_argument("stage", choices=["segment", "calibrate", "assemble", "all", "install"])
    ap.add_argument("bundle", nargs="?", help="install: the bundle folder (<work>/bundle/<id>)")
    ap.add_argument("--id", help="scene id (letters, digits, dashes)")
    ap.add_argument("--work", type=Path, help="work folder (default scenes/build/<id>)")
    ap.add_argument("--object", help="your foreground video")
    ap.add_argument("--background", help="your static-camera background video")
    ap.add_argument("--title", help="gallery title")
    ap.add_argument("--subject-name", help="subject name shown in the scene description")
    ap.add_argument("--height", type=float, default=1.0, help="subject's physical height in metres")
    ap.add_argument("--object-start", type=float, default=0.0, help="seconds into the object video")
    ap.add_argument("--object-duration", type=float, help="seconds of object video to use (default: all)")
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the background for the looping segment")
    ap.add_argument("--max-short", type=int, default=1080, help="normalised object short side (never upscaled)")
    seg = ap.add_argument_group("SAM 2 (prompts in source-video pixels; --prompt-frame counts from --object-start)")
    seg.add_argument("--box", nargs=4, type=float, metavar=("X", "Y", "W", "H"))
    seg.add_argument("--point", nargs=2, type=float, action="append", metavar=("X", "Y"))
    seg.add_argument("--negative-point", nargs=2, type=float, action="append", metavar=("X", "Y"))
    seg.add_argument("--box-from-mask", help="prompt with this mask video's bounding box on --prompt-frame (e.g. a bundled clip's mask)")
    seg.add_argument("--prompt-frame", type=int, default=0)
    seg.add_argument("--checkpoint", default="facebook/sam2.1-hiera-large")
    seg.add_argument("--feather", type=float, default=1.0)
    seg.add_argument("--offload", action="store_true")
    seg.add_argument("--sam2-work-dir", help="temporary JPEG frames (default: system temp)")
    cal = ap.add_argument_group("calibration")
    cal.add_argument("--depth-backend", choices=["depthpro2", "moge"], default="depthpro2")
    cal.add_argument("--depthpro2-size", choices=["s", "b", "l", "h"], default="l")
    cal.add_argument("--ground-polygon")
    rel = ap.add_argument_group("relighting")
    rel.add_argument("--no-relight", action="store_true", help="skip relight preprocessing")
    rel.add_argument("--light-models", choices=["auto", "require", "off"], default="auto",
                     help="learned scene light (DiffusionLight, Intrinsic, CLIP; tools/scene_light.py): use when available "
                          "(auto), fail without them (require; the cluster jobs), or use the single-image heuristic (off)")
    rel.add_argument("--geometry-stride", type=int, default=1, help="run Depth Pro 2 on every Nth object frame")
    rel.add_argument("--thickness-factor", type=float, default=1.0,
                     help="subject front-to-back thickness relative to a round cross-section (volume shadow)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    return ap


def parse(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.stage == "install":
        if not a.bundle:
            ap.error("install needs the bundle folder")
        return a
    if not a.id:
        ap.error("--id is required")
    import re
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", a.id):
        ap.error("--id: lower-case letters, digits and dashes, at most 48 characters")
    needs = {"segment": ["object"], "calibrate": ["background"], "assemble": ["background"], "all": ["object", "background"]}
    for key in needs[a.stage]:
        if not getattr(a, key):
            ap.error(f"{a.stage} needs --{key}")
    if a.stage in ("segment", "all") and not (a.box or a.point or a.box_from_mask):
        ap.error("SAM 2 needs a prompt: --box and/or --point (source pixels), or --box-from-mask")
    if a.height <= 0:
        ap.error("--height must be positive")
    a.work = (a.work or ROOT / "scenes" / "build" / a.id).resolve()
    return a


def main(argv=None):
    a = parse(argv)
    stages = {"segment": [stage_segment], "calibrate": [stage_calibrate], "assemble": [stage_assemble],
              "all": [stage_segment, stage_calibrate, stage_assemble], "install": [stage_install]}[a.stage]
    for stage in stages:
        stage(a)


if __name__ == "__main__":
    main()
