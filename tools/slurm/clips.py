"""SAM 2 validation clips: the bundled DAVIS subjects, whose manual masks serve as the reference.
Stdlib only (submit.py imports it on the head node). Paths are relative to the repository root."""

MEDIA = "web/assets/examples/media"
VALIDATION = {  # name -> object video, DAVIS manual mask, background used by its bundled scene
    name: {"object": f"{MEDIA}/{name}-object.webm", "reference": f"{MEDIA}/{name}-mask.webm",
           "background": f"{MEDIA}/{background}-background.webm"}
    for name, background in (("dog", "elephant"), ("camel", "elephant"), ("breakdance-flare", "camel"))
}
SEGMENT_DIR = "artifacts/cluster/segment"
VALIDATE_DIR = "artifacts/cluster/validate"
