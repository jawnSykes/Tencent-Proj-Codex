#!/usr/bin/env python3
"""Submit the SAM 2 and depth-backend cluster jobs with --time and --mem estimated from the clips. Run it from the repo root on the head
node with any Python 3 (stdlib only; clips are probed with OpenCV if it is importable, else inside the job image):

    python3 tools/slurm/submit.py all                      # segment the bundled clips in parallel -> validate
    python3 tools/slurm/submit.py segment --clip dog       # one bundled clip (prompted from its manual mask)
    python3 tools/slurm/submit.py segment --object clips/me.webm --box 410 120 260 520 [--point X Y ...]
    python3 tools/slurm/submit.py validate                 # score existing masks against the manual masks
    python3 tools/slurm/submit.py depth                    # MoGe-2 vs Depth Pro 2 on every background in clips.py
    python3 tools/slurm/submit.py depth --bg autumn-park   # one of them; --background FILE [--homography H] for others
    python3 tools/slurm/submit.py scene --object scenes/inputs/fg.mp4 --background scenes/inputs/bg.mp4 \
        --box 410 120 260 520 --height 0.6 --name my-dog   # your own scene: segment || calibrate -> light -> assemble
    ... --size small --dry-run                             # SAM 2.1 small; print estimates + sbatch lines only
    ... -- --partition=gpu --qos=short                     # anything after -- goes to sbatch untouched

Estimate = SETUP_S + MARGIN x per-frame work, with a MIN_TIME_S floor, clamped to the partition's limit (sinfo).
RATES and MEM below say which numbers were measured and which are assumed. Replace the assumed ones after the
first runs (each segment job prints its elapsed time in grounded-segment-JOB_ID.out and mask.json; each depth job
prints per-frame seconds in summary.md and report.json)."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import BACKGROUNDS, DEPTH_DIR, SCENE_DIR, SEGMENT_DIR, VALIDATION  # noqa: E402  (stdlib only)

ASSETS = Path(os.environ.get("ASSETS", "~/grounded_assets")).expanduser()
SIF = Path(os.environ.get("SIF", ASSETS / "grounded-ml.sif"))
PARTITION = "ICF-Research"   # the #SBATCH --partition default in every job header; -- --partition= or $SBATCH_PARTITION overrides
CHECKPOINTS = {size: f"facebook/sam2.1-hiera-{size}" for size in ("tiny", "small", "base-plus", "large")}
MARGIN = 2.0              # x the estimated work and memory: slower GPUs, shared nodes, network filesystems
SETUP_S = 10 * 60         # image start, torch import, checkpoint load (~0.9 GB for large), JPEG frame extraction
MIN_TIME_S = 20 * 60      # never ask for less: a short job that times out costs a whole requeue
REF_PX = 960 * 720        # resolution the per-frame I/O rate refers to
FRAME_BYTES = 1024 * 1024 * 3 * 4   # SAM 2 keeps every frame as a float32 1024x1024 RGB tensor

# Seconds per frame. SAM 2 resizes every frame to 1024 px, so model time does not depend on the source size.
RATES = {
    # large: measured on ICF-Research, 41-53 s per whole run (model load, frames, tracking, mask encode) for 60-90
    # frames of 960x720, i.e. at most 0.9 s/frame; mostly fixed cost, so long clips land well under this. Others assumed.
    "gpu": {"large": .9, "base-plus": .7, "small": .5, "tiny": .45},
    # small: measured, 280 s for 60 frames of 960x720 (incl. model load) on a desktop CPU; the others are assumed
    "cpu": {"large": 12.0, "base-plus": 7.0, "small": 4.7, "tiny": 4.0},
    "io_per_frame": .02,          # assumed: decode + JPEG write + mask encode at REF_PX
    "validate_per_frame": .15,    # assumed: compare_masks + two prepare.py runs per frame
}
# Depth backends: seconds per inference at DEPTH_REF_PX (1920x1080), scaled by pixel count. Per single frame (median +
# --frames) one MoGe-2 + one Depth Pro 2 inference, plus Depth Pro 2 again for the spread-frames clip; per --video-frames
# frame one of each.
DEPTH_REF_PX = 1920 * 1080
DEPTH_RATES = {
    # moge, l: measured on ICF-Research (autumn park, 2026-11-28): ~0.1 s per inference after a warm-up of 43 s (MoGe-2)
    # / 9 s (Depth Pro 2) on the first frame, model loads 25-29 s; whole job ~4 min. Rates include the warm-up spread
    # over a job. s, b, h assumed.
    "gpu": {"moge": 4.0, "s": .5, "b": .7, "l": 1.0, "h": 3.0},
    # measured on a desktop CPU at 1920x1080: MoGe-2 ViT-L 19-24 s; Depth Pro 2 S 9.6 s (random weights, same compute).
    # b, l, h assumed.
    "cpu": {"moge": 24.0, "s": 10.0, "b": 25.0, "l": 60.0, "h": 150.0},
    "fit_per_result": 1.0,   # measured: 0.4-0.8 s per result (ground-plane RANSAC + error sampling, CPU)
}
# measured peak GPU memory: Depth Pro 2 L 9.9 GB (infer_video window 16 at 1080p), MoGe-2 2.4 GB. Host RAM assumed.
DEPTH_MEM = {"base_gb": 8, "per_video_frame_gb": .08}

# segment: measured 2.4 GB peak RSS for 60 frames of 960x720 on CPU (SAM 2.1 small), i.e. ~1.6 GB + the per-frame
# terms; base rounded up for the large checkpoint and the CUDA context. validate: assumed.
MEM = {"segment_base_gb": 3, "validate_gb": 3}


def clip_info(path):
    """{frames, fps, width, height} of a video: OpenCV here, else OpenCV inside the job image."""
    if not (ROOT / path).is_file():
        sys.exit(f"cannot find {path} (inputs outside web/assets are not in git; see docs/CLUSTER.md, step 1)")
    probe = ("import cv2, json, sys; c = cv2.VideoCapture(sys.argv[1]); "
             "print(json.dumps([int(c.get(7)), c.get(5), int(c.get(3)), int(c.get(4))]))")
    try:
        import cv2  # noqa: F401
        cmd = [sys.executable, "-c", probe, str(path)]
    except ImportError:
        if not SIF.exists():
            sys.exit(f"no OpenCV here and no job image at {SIF}: run 'sbatch tools/slurm/build_image.sbatch' first")
        cmd = ["apptainer", "exec", "--bind", str(ROOT), "--pwd", str(ROOT), str(SIF), "python", "-c", probe, str(path)]
    frames, fps, width, height = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=ROOT).stdout)
    if frames <= 0 or fps <= 0:
        sys.exit(f"cannot read {path}")
    return {"frames": frames, "fps": fps, "width": width, "height": height}


def slurm_seconds(t):
    """Slurm time (D-H[:M[:S]], H:M:S, M:S or M) -> seconds; None for infinite / unknown."""
    if t in ("infinite", "UNLIMITED", "n/a", ""):
        return None
    d, _, rest = t.rpartition("-")
    parts = [int(x) for x in rest.split(":")]
    if d:
        h, m, s = (parts + [0, 0])[:3]
    else:
        h, m, s = ([0] * (3 - len(parts)) + parts) if len(parts) > 1 else (0, parts[0], 0)
    return (int(d) if d else 0) * 86400 + h * 3600 + m * 60 + s


def hms(seconds):
    s = int(math.ceil(seconds / 60) * 60)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:00"


def target_partition(sbatch_args):
    """Partition the job goes to, with sbatch's precedence: command line, then $SBATCH_PARTITION, then the header."""
    for i, x in enumerate(sbatch_args):
        if x.startswith("--partition="):
            return x.split("=", 1)[1]
        if x in ("-p", "--partition") and i + 1 < len(sbatch_args):
            return sbatch_args[i + 1]
        if x.startswith("-p") and len(x) > 2:
            return x[2:]
    return os.environ.get("SBATCH_PARTITION") or PARTITION


def partition_limit_s(sbatch_args):
    """Time limit of the partition the job will go to (see target_partition), via sinfo."""
    cmd = ["sinfo", "-h", "-o", "%l", "-p", target_partition(sbatch_args)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return None
    limits = [v for v in map(slurm_seconds, out) if v]
    return min(limits) if limits else None


def segment_estimate(info, size, device, offload):
    """(work seconds, host RAM GB) for one segment job."""
    rates = RATES["cpu" if device == "cpu" else "gpu"]
    io = RATES["io_per_frame"] * info["width"] * info["height"] / REF_PX
    work = info["frames"] * (rates[size] + io)
    mem = MEM["segment_base_gb"] + info["frames"] * (FRAME_BYTES + info["width"] * info["height"]) / 1e9
    return work, mem


def resources(work_s, mem_gb, limit_s):
    total = max(MIN_TIME_S, SETUP_S + MARGIN * work_s)
    clamped = bool(limit_s and total > limit_s)
    return (limit_s if clamped else total), math.ceil(MARGIN * mem_gb), clamped


def segment_env(a, clip_name=None):
    """Environment for segment.sbatch."""
    env = {"CHECKPOINT": CHECKPOINTS[a.size], "DEVICE": a.device, "OFFLOAD": "1" if a.offload else "0",
           "PROMPT_FRAME": str(a.prompt_frame), "FEATHER": f"{a.feather:g}"}
    if clip_name:
        clip = VALIDATION[clip_name]
        env |= {"OBJECT": clip["object"], "NAME": clip_name, "BOX_FROM_MASK": clip["reference"]}
    else:
        prompt = ([f"--box {' '.join(f'{v:g}' for v in a.box)}"] if a.box else []) \
            + [f"--point {x:g} {y:g}" for x, y in a.point or []] \
            + [f"--negative-point {x:g} {y:g}" for x, y in a.negative_point or []]
        env |= {"OBJECT": a.object, "NAME": a.name or Path(a.object).stem, "PROMPT_ARGS": " ".join(prompt)}
    return env


SUBMITTED = []   # (label, job id) submitted by this run


def submit(a, script, label, env, work_s, mem_gb, gpu, after=(), notes=()):
    """Print the estimate and the sbatch line; submit unless --dry-run (then the returned id is a placeholder)."""
    limit = partition_limit_s(a.sbatch_args)
    time_s, mem, clamped = resources(work_s, mem_gb, limit)
    print(f"\n{label}: partition {target_partition(a.sbatch_args)} (limit {hms(limit) if limit else 'unknown'})")
    for note in notes:
        print(f"  {note}")
    print(f"  estimate: {work_s / 60:.1f} min work x {MARGIN:g} + {SETUP_S // 60} min setup (at least {MIN_TIME_S // 60} min) "
          f"-> --time={hms(time_s)}; ~{mem_gb:.1f} GB x {MARGIN:g} -> --mem={mem}G (RATES / MEM in submit.py)")
    if clamped:
        print(f"  warning: above the partition limit; asking for --time={hms(time_s)}. Rerun to resume (--resume skips done clips).")
    dep = [f"--dependency=afterok:{':'.join(after)}", "--kill-on-invalid-dep=yes"] if after else []
    gres = ["--gres=gpu:1"] if gpu else []
    cmd = ["sbatch", "--parsable", f"--time={hms(time_s)}", f"--mem={mem}G", *gres, *dep, *a.sbatch_args, f"tools/slurm/{script}"]
    print("  " + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()), shlex.join(cmd))
    if a.dry_run:
        return f"<{label}>"
    r = subprocess.run(cmd, env=os.environ | env, capture_output=True, text=True, cwd=ROOT)
    if r.returncode:
        queued = ", ".join(f"{k} {v}" for k, v in SUBMITTED) or "none"
        sys.exit(f"sbatch refused {label}: {r.stderr.strip()}\nalready queued: {queued}"
                 + (f" (cancel with: scancel {' '.join(v for _, v in SUBMITTED)})" if SUBMITTED else ""))
    jid = r.stdout.strip().split(";")[0]
    SUBMITTED.append((label, jid))
    print(f"  submitted {label}: job {jid}")
    return jid


def submit_segment(a, clip_name=None):
    path = VALIDATION[clip_name]["object"] if clip_name else a.object
    info = clip_info(path)
    work, mem = segment_estimate(info, a.size, a.device, a.offload)
    notes = [f"{path}: {info['frames']} frames @ {info['fps']:.2f} fps, {info['width']}x{info['height']}"]
    if not a.offload and info["frames"] * FRAME_BYTES > 8e9:
        notes.append("warning: frames alone exceed ~8 GB of GPU memory; consider --offload")
    label = f"segment {clip_name or Path(path).stem} ({a.size})"
    return submit(a, "segment.sbatch", label, segment_env(a, clip_name), work, mem, gpu=a.device != "cpu", notes=notes)


def submit_validate(a, after=()):
    frames = sum(clip_info(VALIDATION[c]["object"])["frames"] for c in a.clips)
    work = frames * RATES["validate_per_frame"]
    return submit(a, "validate.sbatch", "validate", {"CLIPS": " ".join(a.clips)}, work, MEM["validate_gb"], gpu=False,
                  after=after, notes=[f"clips {' '.join(a.clips)}: {frames} frames; masks from {SEGMENT_DIR}/<clip>/"])


def depth_estimate(info, size, device, frames, video_frames, backends):
    """(work seconds, host RAM GB) for one depth job."""
    rates = DEPTH_RATES["cpu" if device == "cpu" else "gpu"]
    scale = info["width"] * info["height"] / DEPTH_REF_PX
    per_frame = (rates["moge"] if "moge" in backends else 0) + (rates[size] if "depthpro2" in backends else 0)
    clip = frames if "depthpro2" in backends else 0        # spread frames again, as one Depth Pro 2 clip
    results = (1 + frames + video_frames) * len(backends) + clip
    work = scale * ((1 + frames + video_frames) * per_frame + clip * rates[size]) + results * DEPTH_RATES["fit_per_result"]
    return work, DEPTH_MEM["base_gb"] + video_frames * DEPTH_MEM["per_video_frame_gb"] * scale


def depth_targets(a):
    """[(name, video, homography or None)] for this depth submission."""
    if a.background:
        return [(a.name or Path(a.background).stem, a.background, a.homography)]
    return [(name, BACKGROUNDS[name]["video"], BACKGROUNDS[name]["homography"]) for name in a.bg or list(BACKGROUNDS)]


def depth_env(a, name, video, homography):
    env = {"BACKGROUND": video, "NAME": name, "BACKENDS": " ".join(a.backends), "DEPTHPRO2_SIZE": a.depthpro2_size,
           "FRAMES": str(a.frames), "VIDEO_FRAMES": str(a.video_frames), "VIDEO_WINDOW": str(a.video_window),
           "DEVICE": a.device}
    if homography:
        env["HOMOGRAPHY"] = homography
    return env


def require_input(path):
    if not (ROOT / path).is_file():
        sys.exit(f"cannot find {path} (inputs outside web/assets are not in git; see docs/CLUSTER.md, step 1)")


def submit_depth(a, name, video, homography):
    if homography:
        require_input(homography)
    info = clip_info(video)
    work, mem = depth_estimate(info, a.depthpro2_size, a.device, a.frames, a.video_frames, a.backends)
    notes = [f"{video}: {info['frames']} frames @ {info['fps']:.2f} fps, {info['width']}x{info['height']}",
             f"backends {' '.join(a.backends)} (Depth Pro 2 {a.depthpro2_size}); median + {a.frames} frames"
             + (f" + {a.video_frames}-frame video" if "depthpro2" in a.backends and a.video_frames else "")
             + f" -> {DEPTH_DIR}/{name}/"]
    return submit(a, "depth.sbatch", f"depth {name}", depth_env(a, name, video, homography), work, mem,
                  gpu=a.device != "cpu", notes=notes)


# Own-footage scenes (scene.sbatch). Object frames are normalised to a short side of at most SCENE_MAX_SHORT first.
SCENE_MAX_SHORT = 1080
SCENE_RATES = {
    "ingest_per_frame": .05,      # assumed: VP9 encode at 1080p
    "prepare_per_frame": .05,     # measured ~0.02 s/frame at 960x720 (prepare.py, supplied mask); doubled for 1080p
    "relight_fit_per_frame": .05, # assumed: normals, SH fit and geometry encode per object frame
    "calibrate_decode_s": 60,     # assumed: temporal median over 31 sampled background frames
    "light_models_s": 120,        # assumed: Intrinsic + CLIP on the median frame, model loads included
    # assumed (no cluster timing yet): DiffusionLight SDXL at 1024 px, 3 exposures; 'iterative' paints many balls
    "diffusionlight_s": {"iterative": 2400, "normal": 300},
}
SCENE_MEM = {"assemble_gb": 10, "calibrate_gb": 10, "light_gb": 24}   # Depth Pro 2 L peak 9.9 GB GPU (measured); host RAM assumed


def scene_size(info):
    """Normalised object size as tools/build_scene.py makes it."""
    scale = min(1.0, SCENE_MAX_SHORT / min(info["width"], info["height"]))
    return {**info, "width": round(info["width"] * scale / 2) * 2, "height": round(info["height"] * scale / 2) * 2}


def scene_frames(a, info):
    start = int(round(a.object_start * info["fps"]))
    frames = max(0, info["frames"] - start)
    return min(frames, int(round(a.object_duration * info["fps"]))) if a.object_duration else frames


def scene_id(text):
    """A valid scene id from a file stem or name (build_scene.py accepts [a-z0-9][a-z0-9-]{0,47})."""
    value = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48].strip("-")
    if not value:
        sys.exit(f"cannot make a scene id from {text!r}; pass --name")
    return value


def scene_args(a, name):
    """build_scene.py arguments shared by the three stages, one per line (argparse @file)."""
    args = ["--id", name, "--work", f"{SCENE_DIR}/{name}", "--object", a.object, "--background", a.background,
            "--height", f"{a.height:g}", "--object-start", f"{a.object_start:g}", "--start", f"{a.start:g}",
            "--prompt-frame", str(a.prompt_frame), "--checkpoint", CHECKPOINTS[a.size], "--feather", f"{a.feather:g}",
            "--depthpro2-size", a.depthpro2_size, "--geometry-stride", str(a.geometry_stride),
            "--max-short", str(SCENE_MAX_SHORT)]
    if a.object_duration:
        args += ["--object-duration", f"{a.object_duration:g}"]
    if a.title:
        args += ["--title", a.title]
    if a.box:
        args += ["--box", *(f"{v:g}" for v in a.box)]
    for flag, points in (("--point", a.point), ("--negative-point", a.negative_point)):
        for x, y in points or []:
            args += [flag, f"{x:g}", f"{y:g}"]
    if a.offload:
        args.append("--offload")
    if a.box_from_mask:
        args += ["--box-from-mask", a.box_from_mask]
    if a.no_relight:
        args.append("--no-relight")
    else:
        args += ["--light-models", "require"]      # the cluster has the models: never fall back silently
    return args


def submit_scene(a):
    require_input(a.background)
    name = a.name or scene_id(Path(a.object).stem)
    work = ROOT / SCENE_DIR / name
    work.mkdir(parents=True, exist_ok=True)
    args_file = f"{SCENE_DIR}/{name}/args.txt"
    (ROOT / args_file).write_text("\n".join(scene_args(a, name)) + "\n")
    obj = scene_size(clip_info(a.object))
    frames = scene_frames(a, obj)
    obj_px = {**obj, "frames": frames}
    bg = clip_info(a.background)
    gpu = a.device != "cpu"
    rates = DEPTH_RATES["cpu" if a.device == "cpu" else "gpu"]
    env = lambda stage: {"STAGE": stage, "ARGS": args_file, "DEVICE": a.device}  # noqa: E731

    seg_work, seg_mem = segment_estimate(obj_px, a.size, a.device, a.offload)
    seg_work += frames * SCENE_RATES["ingest_per_frame"]
    segment = submit(a, "scene.sbatch", f"scene {name}: segment", env("segment"), seg_work, seg_mem, gpu, notes=[
        f"{a.object}: {frames} frames @ {obj['fps']:.2f} fps, normalised to {obj['width']}x{obj['height']}; "
        f"SAM 2.1 {a.size}"])
    cal_work = SCENE_RATES["calibrate_decode_s"] + rates[a.depthpro2_size] * bg["width"] * bg["height"] / DEPTH_REF_PX
    cal_work += 0 if a.no_relight else SCENE_RATES["light_models_s"]
    calibrate = submit(a, "scene.sbatch", f"scene {name}: calibrate", env("calibrate"), cal_work,
                       SCENE_MEM["calibrate_gb"], gpu, notes=[
        f"{a.background}: {bg['width']}x{bg['height']}; Depth Pro 2 {a.depthpro2_size} on the median frame"
        + ("" if a.no_relight else "; Intrinsic shading + CLIP sky verdict")])
    before_assemble = [segment, calibrate]
    if not a.no_relight:
        light = submit(a, "light.sbatch", f"scene {name}: light", {"SCENE": name, "DEVICE": a.device,
                                                                   "ALGORITHM": a.light_algorithm},
                       SCENE_RATES["diffusionlight_s"][a.light_algorithm], SCENE_MEM["light_gb"], gpu, after=[calibrate],
                       notes=[f"DiffusionLight ({a.light_algorithm}) on scenes/calibration/{name}/median.png "
                              "-> envmap.npy (diffusionlight.sif)"])
        before_assemble = [segment, light]
    relight = 0 if a.no_relight else frames / a.geometry_stride * (
        rates[a.depthpro2_size] * obj["width"] * obj["height"] / DEPTH_REF_PX) + frames * SCENE_RATES["relight_fit_per_frame"]
    asm_work = frames * SCENE_RATES["prepare_per_frame"] + relight + SCENE_RATES["calibrate_decode_s"]
    assemble = submit(a, "scene.sbatch", f"scene {name}: assemble", env("assemble"), asm_work, SCENE_MEM["assemble_gb"],
                      gpu and not a.no_relight, after=before_assemble, notes=[
        "prepare.py" + ("" if a.no_relight else f" + relight preprocessing (Depth Pro 2 on every {a.geometry_stride} frame(s))")
        + f" -> {SCENE_DIR}/{name}/bundle/{name}/"])
    print(f"\nwhen {assemble} finishes, on your machine:\n"
          f"  rsync -a CLUSTER:REPO/{SCENE_DIR}/{name}/bundle/{name}/ {SCENE_DIR}/{name}/bundle/{name}/\n"
          f"  python tools/build_scene.py install {SCENE_DIR}/{name}/bundle/{name}")
    return assemble


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="options after -- go to sbatch, e.g. -- --partition=NAME")
    ap.add_argument("job", choices=["segment", "validate", "all", "depth", "scene"])
    ap.add_argument("--clip", action="append", choices=list(VALIDATION), help="bundled validation clip (repeatable)")
    ap.add_argument("--object", help="your own object video, relative to the repo root")
    ap.add_argument("--name", help="output folder name / scene id (default: the --object or --background file stem)")
    ap.add_argument("--box", nargs=4, type=float, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--point", nargs=2, type=float, action="append", metavar=("X", "Y"))
    ap.add_argument("--negative-point", nargs=2, type=float, action="append", metavar=("X", "Y"))
    ap.add_argument("--prompt-frame", type=int, default=0)
    ap.add_argument("--size", default="large", choices=list(CHECKPOINTS), help="SAM 2.1 checkpoint size")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--offload", action="store_true", help="keep frames and state in host RAM")
    ap.add_argument("--feather", type=float, default=1.0)
    depth = ap.add_argument_group("depth (MoGe-2 vs Depth Pro 2 calibration)")
    depth.add_argument("--bg", action="append", choices=list(BACKGROUNDS), help="background from clips.py (repeatable)")
    depth.add_argument("--background", help="your own static background video, relative to the repo root")
    depth.add_argument("--homography", help="VIRAT img2world homography for --background (optional sanity check)")
    depth.add_argument("--backends", nargs="+", choices=["moge", "depthpro2"], default=["moge", "depthpro2"])
    depth.add_argument("--depthpro2-size", default="l", choices=["s", "b", "l", "h"])
    depth.add_argument("--frames", type=int, default=10, help="individual frames per backend (stability)")
    depth.add_argument("--video-frames", type=int, default=32, help="frames for Depth Pro 2 infer_video (0 skips)")
    depth.add_argument("--video-window", type=int, default=16)
    scene = ap.add_argument_group("scene (your foreground + your background -> app scene bundle)")
    scene.add_argument("--height", type=float, help="subject's physical height in metres (required for scene)")
    scene.add_argument("--box-from-mask", help="prompt SAM 2 with this mask video's bounding box on --prompt-frame")
    scene.add_argument("--title", help="gallery title")
    scene.add_argument("--object-start", type=float, default=0.0, help="seconds into --object")
    scene.add_argument("--object-duration", type=float, help="seconds of --object to use (default: all)")
    scene.add_argument("--start", type=float, default=0.0, help="seconds into --background for the loop")
    scene.add_argument("--geometry-stride", type=int, default=1, help="Depth Pro 2 on every Nth object frame")
    scene.add_argument("--no-relight", action="store_true", help="skip relight preprocessing")
    scene.add_argument("--light-algorithm", choices=["iterative", "normal"], default="iterative",
                       help="DiffusionLight: the paper's 'iterative' (median of many balls) or single-pass 'normal'")
    ap.add_argument("--dry-run", action="store_true")
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    a.sbatch_args = argv[cut + 1:]
    if a.object and a.clip:
        ap.error("use --clip or --object, not both")
    if a.object and a.job not in ("segment", "scene"):
        ap.error("--object works with 'segment' and 'scene' only (validation needs a manual reference mask)")
    if (a.bg or a.homography) and a.job != "depth":
        ap.error("--bg / --homography work with 'depth' only")
    if a.background and a.job not in ("depth", "scene"):
        ap.error("--background works with 'depth' and 'scene' only")
    if a.job == "scene":
        if not (a.object and a.background):
            ap.error("scene needs --object and --background")
        if not a.height or a.height <= 0:
            ap.error("scene needs --height (the subject's height in metres)")
        if a.geometry_stride < 1:
            ap.error("--geometry-stride must be at least 1")
        if a.name and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", a.name):
            ap.error("--name: lower-case letters, digits and dashes, at most 48 characters")
    if a.bg and a.background:
        ap.error("use --bg or --background, not both")
    if a.homography and not a.background:
        ap.error("--homography goes with --background (clips.py BACKGROUNDS carry their own)")
    if a.object and not (a.box or a.point or a.box_from_mask):
        ap.error("--object needs a prompt: --box and/or --point (or --box-from-mask with scene)")
    if a.box_from_mask and a.job != "scene":
        ap.error("--box-from-mask works with 'scene' only")
    a.clips = a.clip or list(VALIDATION)
    return a


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    os.chdir(ROOT)
    if a.job == "scene":
        submit_scene(a)
    elif a.job == "depth":
        for name, video, homography in depth_targets(a):
            submit_depth(a, name, video, homography)
    elif a.job == "validate":
        submit_validate(a)
    elif a.job == "segment" and a.object:
        submit_segment(a)
    else:
        jobs = [submit_segment(a, name) for name in a.clips]
        if a.job == "all":
            submit_validate(a, after=jobs)
    if a.dry_run:
        print("\n(dry run: nothing submitted)")


if __name__ == "__main__":
    main()
