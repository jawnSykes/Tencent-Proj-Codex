#!/usr/bin/env python3
"""Report anchor drift against a user-supplied stationary contact reference.

This metric is appropriate for a known synthetic contact point. It does not
measure general matting quality or judge intended intrinsic contact motion.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--reference", type=float, nargs=2, required=True, metavar=("U", "V"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scene = json.loads(args.scene.read_text())
    preparation = scene["preparation"]
    anchors = np.asarray(scene["object"]["anchors"], np.float64)[:, 1:]
    dimensions = np.array([preparation["object"]["width"], preparation["object"]["height"]])
    errors = (anchors - args.reference) * dimensions
    report = {
        "scene": scene["name"], "scope": "Synthetic stationary-contact diagnostic; not course acceptance or a general alpha-quality score",
        "referenceNormalized": args.reference, "sourceDimensions": dimensions.tolist(), "samples": len(anchors),
        "anchorPeakToPeakSourcePixels": ((anchors.max(axis=0) - anchors.min(axis=0)) * dimensions).tolist(),
        "anchorMeanAbsoluteErrorSourcePixels": np.abs(errors).mean(axis=0).tolist(),
        "anchorMaxAbsoluteErrorSourcePixels": np.abs(errors).max(axis=0).tolist(),
        "preparationSeconds": preparation["elapsedSeconds"], "preparation": preparation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "preparation"}, indent=2))


if __name__ == "__main__":
    main()
