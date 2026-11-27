#!/usr/bin/env python3
"""Download the model weights the cluster jobs use into HF_HOME, skipping files already there, then check that
every file resolves offline. This way a missing weight fails here, not hours into a GPU job. fetch_weights.sbatch
runs it in the job image. To run it by hand:

    HF_HOME=<weights dir> python tools/slurm/precache_weights.py [--sam2 large small] [--moge]
"""
import argparse

from huggingface_hub import constants, hf_hub_download, snapshot_download

SAM2 = {  # size -> (Hugging Face repo, checkpoint file); as in sam2.build_sam.HF_MODEL_ID_TO_FILENAMES
    "tiny": ("facebook/sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt"),
    "small": ("facebook/sam2.1-hiera-small", "sam2.1_hiera_small.pt"),
    "base-plus": ("facebook/sam2.1-hiera-base-plus", "sam2.1_hiera_base_plus.pt"),
    "large": ("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt"),
}
MOGE = "Ruicheng/moge-2-vitl-normal"  # tools/calibrate_background.py DEFAULT_MODEL


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sam2", nargs="*", default=["large", "small"], choices=list(SAM2))
    ap.add_argument("--moge", action="store_true", help="also MoGe-2 for calibrate_background.py")
    a = ap.parse_args()
    files = [SAM2[size] for size in a.sam2]
    for repo, name in files:
        print("ok", repo, hf_hub_download(repo, name), flush=True)
    if a.moge:
        print("ok", MOGE, snapshot_download(MOGE), flush=True)
    # The same lookups the offline jobs make.
    for repo, name in files:
        hf_hub_download(repo, name, local_files_only=True)
    if a.moge:
        snapshot_download(MOGE, local_files_only=True)
    print(f"all weights cached in {constants.HF_HUB_CACHE}")


if __name__ == "__main__":
    main()
