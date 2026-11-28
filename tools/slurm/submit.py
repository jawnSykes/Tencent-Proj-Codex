#!/usr/bin/env python3
"""Submit the SAM 2 and depth-backend cluster jobs with --time and --mem estimated from the clips. Run it from the repo root on the head
node with any Python 3 (stdlib only; clips are probed with OpenCV if it is importable, else inside the job image):

    python3 tools/slurm/submit.py all                      # segment the bundled clips in parallel -> validate
    python3 tools/slurm/submit.py segment --clip dog       # one bundled clip (prompted from its manual mask)
    python3 tools/slurm/submit.py segment --object clips/me.webm --box 410 120 260 520 [--point X Y ...]
    python3 tools/slurm/submit.py validate                 # score existing masks against the manual masks
    python3 tools/slurm/submit.py depth                    # MoGe-2 vs Depth Pro 2 on every background in clips.py
    python3 tools/slurm/submit.py depth --bg autumn-park   # one of them; --background FILE [--homography H] for others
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
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import BACKGROUNDS, DEPTH_DIR, SEGMENT_DIR, VALIDATION  # noqa: E402  (stdlib only)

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


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="options after -- go to sbatch, e.g. -- --partition=NAME")
    ap.add_argument("job", choices=["segment", "validate", "all", "depth"])
    ap.add_argument("--clip", action="append", choices=list(VALIDATION), help="bundled validation clip (repeatable)")
    ap.add_argument("--object", help="your own object video, relative to the repo root")
    ap.add_argument("--name", help="output folder name for --object (default: its file stem)")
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
    ap.add_argument("--dry-run", action="store_true")
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    a.sbatch_args = argv[cut + 1:]
    if a.object and a.clip:
        ap.error("use --clip or --object, not both")
    if a.object and a.job != "segment":
        ap.error("--object works with 'segment' only (validation needs a manual reference mask)")
    if (a.bg or a.background or a.homography) and a.job != "depth":
        ap.error("--bg / --background / --homography work with 'depth' only")
    if a.bg and a.background:
        ap.error("use --bg or --background, not both")
    if a.homography and not a.background:
        ap.error("--homography goes with --background (clips.py BACKGROUNDS carry their own)")
    if a.object and not (a.box or a.point):
        ap.error("--object needs a prompt: --box and/or --point")
    a.clips = a.clip or list(VALIDATION)
    return a


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    os.chdir(ROOT)
    if a.job == "depth":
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
