#!/usr/bin/env python3
"""Download the model weights the cluster jobs use into HF_HOME, skipping files already there, then check that
every file resolves offline. This way a missing weight fails here, not hours into a GPU job. fetch_weights.sbatch
runs it in the job image. To run it by hand:

    HF_HOME=<weights dir> python tools/slurm/precache_weights.py [--sam2 large small] [--moge] [--depthpro2 l h]
        [--diffusionlight] [--light]

Depth Pro 2 checkpoints are plain HTTPS downloads from Apple's CDN (not the Hugging Face Hub). They go to
$HF_HOME/depthpro2/ (or $DEPTHPRO2_DIR), where tools/calibrate_background.py looks for them and where the jobs stage
them with the other weights. Each download is checked against the server's Content-Length, and its SHA-256 is
recorded in SHA256SUMS there; a rerun re-verifies existing files against that record. Their licence (Apple Machine
Learning Research Model License) allows research, non-commercial use only: see THIRD_PARTY.md.
"""
import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import constants, hf_hub_download, snapshot_download

SAM2 = {  # size -> (Hugging Face repo, checkpoint file); as in sam2.build_sam.HF_MODEL_ID_TO_FILENAMES
    "tiny": ("facebook/sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt"),
    "small": ("facebook/sam2.1-hiera-small", "sam2.1_hiera_small.pt"),
    "base-plus": ("facebook/sam2.1-hiera-base-plus", "sam2.1_hiera_base_plus.pt"),
    "large": ("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt"),
}
MOGE = "Ruicheng/moge-2-vitl-normal"  # tools/calibrate_background.py DEFAULT_MODEL
# depth_pro_2.model PRESETS at commit aa389cb (requirements-depthpro2.txt); sizes from the upstream README.
DEPTHPRO2_ROOT = "https://ml-site.cdn-apple.com/models/depth-pro-2"
DEPTHPRO2 = {"s": "depthpro2-s-bgcc6f8bg3.pt", "b": "depthpro2-b-xb7m9egktw.pt", "l": "depthpro2-l-tegstu7fim.pt",
             "h": "depthpro2-h-eivtm5w7m5.pt"}
DEPTHPRO2_FOV = "depthpro2-fov-ew55zg4kq7.pt"   # focal-length estimator, needed by every size
# DiffusionLight (tools/diffusionlight_probe.py, relighting/argument.py defaults for --model_option sdxl):
# repo -> ignore patterns (other frameworks' copies and the single-file checkpoints the diffusers loader never reads).
_SKIP = ["*.msgpack", "*.h5", "*.onnx", "*.onnx_data", "*openvino*", "*.ckpt", "*.tflite"]
DIFFUSIONLIGHT = {
    "stabilityai/stable-diffusion-xl-base-1.0": _SKIP + ["*.bin", "sd_xl_*.safetensors"],
    "diffusers/controlnet-depth-sdxl-1.0": _SKIP + ["*.bin"],
    "madebyollin/sdxl-vae-fp16-fix": _SKIP + ["*.bin", "sdxl.vae.safetensors", "sdxl_vae.safetensors"],
    "Intel/dpt-hybrid-midas": _SKIP,
}


def depthpro2_dir() -> Path:
    """Same rule as tools/calibrate_background.py depthpro2_weights_dir()."""
    if os.environ.get("DEPTHPRO2_DIR"):
        return Path(os.environ["DEPTHPRO2_DIR"]).expanduser()
    return Path(constants.HF_HOME) / "depthpro2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def read_sums(folder: Path) -> dict:
    sums = folder / "SHA256SUMS"
    if not sums.exists():
        return {}
    return {name: digest for digest, name in (line.split(None, 1) for line in sums.read_text().splitlines() if line)}


def write_sums(folder: Path, sums: dict):
    (folder / "SHA256SUMS").write_text("".join(f"{sums[name]}  {name}\n" for name in sorted(sums)))


def download(url: str, target: Path, opener=urllib.request.urlopen):
    """Stream url to target via a .part file; refuse a short or oversized body (Content-Length)."""
    part = target.with_name(target.name + ".part")
    with opener(url) as response:
        expected = int(response.headers.get("Content-Length") or -1)
        got = 0
        with part.open("wb") as handle:
            for block in iter(lambda: response.read(1 << 22), b""):
                handle.write(block)
                got += len(block)
    if expected >= 0 and got != expected:
        part.unlink()
        raise SystemExit(f"{url}: got {got} bytes, expected {expected}; rerun to retry")
    part.replace(target)


def fetch_depthpro2(sizes, folder: Path, offline: bool = False, opener=urllib.request.urlopen) -> list:
    """Download (unless offline) and verify the Depth Pro 2 checkpoints for these sizes plus the FOV estimator."""
    folder.mkdir(parents=True, exist_ok=True)
    sums = read_sums(folder)
    names = [DEPTHPRO2[size] for size in sizes] + ([DEPTHPRO2_FOV] if sizes else [])
    for name in names:
        path = folder / name
        if not path.is_file():
            if offline:
                raise SystemExit(f"missing Depth Pro 2 weight {path}")
            print(f"downloading {DEPTHPRO2_ROOT}/{name} -> {path}", flush=True)
            download(f"{DEPTHPRO2_ROOT}/{name}", path, opener)
            sums[name] = sha256(path)
            write_sums(folder, sums)
        elif name in sums and sha256(path) != sums[name]:
            raise SystemExit(f"{path} does not match its recorded SHA-256 in {folder / 'SHA256SUMS'}; delete it and rerun")
        elif name not in sums:
            sums[name] = sha256(path)
            write_sums(folder, sums)
        print("ok", name, f"{path.stat().st_size / 1e6:.0f} MB", sums[name][:12], flush=True)
    return [folder / name for name in names]


def fetch_light(offline: bool):
    """Intrinsic (torch.hub -> $TORCH_HOME) and CLIP (HF): load them once, the way tools/scene_light.py does, so
    whatever they fetch on first use is cached. Needs the job image (requirements-light.txt)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import scene_light                     # tools/ (parents[1])
    from intrinsic.pipeline import load_models
    from transformers import CLIPModel, CLIPProcessor
    load_models(scene_light.INTRINSIC_WEIGHTS, device="cpu")
    CLIPModel.from_pretrained(scene_light.CLIP_MODEL, local_files_only=offline)
    CLIPProcessor.from_pretrained(scene_light.CLIP_MODEL, local_files_only=offline)
    print("ok intrinsic", scene_light.INTRINSIC_WEIGHTS, "| clip", scene_light.CLIP_MODEL, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sam2", nargs="*", default=["large", "small"], choices=list(SAM2))
    ap.add_argument("--moge", action="store_true", help="also MoGe-2 for calibrate_background.py")
    ap.add_argument("--depthpro2", nargs="*", default=[], choices=list(DEPTHPRO2),
                    help="Depth Pro 2 sizes (research-only weights; plus the FOV estimator)")
    ap.add_argument("--diffusionlight", action="store_true", help="SDXL + ControlNet depth + VAE + DPT for light.sbatch")
    ap.add_argument("--light", action="store_true", help="Intrinsic (academic use only) + CLIP for the calibrate stage")
    a = ap.parse_args()
    files = [SAM2[size] for size in a.sam2]
    for repo, name in files:
        print("ok", repo, hf_hub_download(repo, name), flush=True)
    if a.moge:
        print("ok", MOGE, snapshot_download(MOGE), flush=True)
    if a.depthpro2:
        fetch_depthpro2(a.depthpro2, depthpro2_dir())
    for repo, skip in (DIFFUSIONLIGHT.items() if a.diffusionlight else ()):
        print("ok", repo, snapshot_download(repo, ignore_patterns=skip), flush=True)
    if a.light:
        fetch_light(offline=False)
    # The same lookups the offline jobs make.
    for repo, name in files:
        hf_hub_download(repo, name, local_files_only=True)
    if a.moge:
        snapshot_download(MOGE, local_files_only=True)
    if a.depthpro2:
        fetch_depthpro2(a.depthpro2, depthpro2_dir(), offline=True)
    for repo, skip in (DIFFUSIONLIGHT.items() if a.diffusionlight else ()):
        snapshot_download(repo, ignore_patterns=skip, local_files_only=True)
    if a.light:
        fetch_light(offline=True)
    print(f"all weights cached in {constants.HF_HOME}")


if __name__ == "__main__":
    sys.exit(main())
