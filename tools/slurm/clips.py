"""Cluster job inputs. SAM 2 validation clips: the bundled DAVIS subjects, whose manual masks serve as the reference.
Depth-backend backgrounds: local static-camera videos (BACKGROUNDS below). Stdlib only (submit.py imports it on the head node). Paths are relative to the repository root."""

MEDIA = "web/assets/examples/media"
VALIDATION = {  # name -> object video, DAVIS manual mask, background used by its bundled scene
    name: {"object": f"{MEDIA}/{name}-object.webm", "reference": f"{MEDIA}/{name}-mask.webm",
           "background": f"{MEDIA}/{background}-background.webm"}
    for name, background in (("dog", "elephant"), ("camel", "elephant"), ("breakdance-flare", "camel"))
}
SEGMENT_DIR = "artifacts/cluster/segment"
VALIDATE_DIR = "artifacts/cluster/validate"

# Depth-backend comparison backgrounds (tools/slurm/depth.sbatch). Not in git: rsync the source videos into
# scenes/inputs/ (and the VIRAT homographies into scenes/inputs/homographies/). name -> video, homography or None.
INPUTS = "scenes/inputs"
BACKGROUNDS = {
    "autumn-park": {"video": f"{INPUTS}/bg-autumn-park-table.mp4", "homography": None},
    "virat-000002": {"video": f"{INPUTS}/VIRAT_S_000002.mp4",
                     "homography": f"{INPUTS}/homographies/VIRAT_0000_homography_img2world.txt"},
    "virat-040002": {"video": f"{INPUTS}/VIRAT_S_040002_03_001525_001569.mp4",
                     "homography": f"{INPUTS}/homographies/VIRAT_0400_homography_img2world.txt"},
    "virat-050201": {"video": f"{INPUTS}/VIRAT_S_050201_05_000890_000944.mp4",
                     "homography": f"{INPUTS}/homographies/VIRAT_0502_homography_img2world.txt"},
}
DEPTH_DIR = "artifacts/cluster/depth"
SCENE_DIR = "artifacts/cluster/scenes"   # own-footage scene builds (submit.py scene): <name>/args.txt, ingest/, bundle/
