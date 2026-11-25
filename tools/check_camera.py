"""Measure residual camera motion using background features outside moving-actor depth."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def measure_camera(background_path, depth_path, sample_frames=(12, 24, 36, 48, 60)):
    rgb, depth = cv2.VideoCapture(str(background_path)), cv2.VideoCapture(str(depth_path))
    try:
        ok, image = rgb.read(); ok_depth, d = depth.read()
        if not ok or not ok_depth:
            raise ValueError("Cannot decode background and actor depth.")
        reference = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        allowed = np.uint8(cv2.cvtColor(d, cv2.COLOR_BGR2GRAY) >= 250)
        allowed = cv2.erode(allowed, np.ones((19, 19), np.uint8))
        points = cv2.goodFeaturesToTrack(reference, 900, .02, 10, mask=allowed)
        if points is None or len(points) < 25:
            raise ValueError("Not enough static background features.")
        results = []
        for index in sample_frames:
            rgb.set(cv2.CAP_PROP_POS_FRAMES, index); depth.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = rgb.read(); ok_depth, d = depth.read()
            if not ok or not ok_depth:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            tracked, status, error = cv2.calcOpticalFlowPyrLK(reference, gray, points, None, winSize=(31, 31), maxLevel=4)
            backward, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, reference, tracked, None, winSize=(31, 31), maxLevel=4)
            xy = np.rint(tracked[:, 0]).astype(np.int32)
            height, width = gray.shape
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
            xy = np.clip(xy, [0, 0], [width - 1, height - 1])
            actor_depth = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
            valid = (status[:, 0] == 1) & (back_status[:, 0] == 1) & (error[:, 0] < 18) & inside
            valid &= np.linalg.norm((backward - points)[:, 0], axis=1) < 1.5
            valid &= actor_depth[xy[:, 1], xy[:, 0]] >= 250
            if valid.sum() < 25:
                raise ValueError(f"Not enough reliable background matches at frame {index}.")
            matrix, inliers = cv2.estimateAffinePartial2D(points[valid], tracked[valid], method=cv2.RANSAC, ransacReprojThreshold=1.5)
            if matrix is None or inliers.sum() < 20:
                raise ValueError(f"Background registration is unreliable at frame {index}.")
            grid = np.float32([[[x, y] for x in [width * .2, width * .5, width * .8] for y in [height * .2, height * .5, height * .8]]])
            shifts = np.linalg.norm(cv2.transform(grid, matrix) - grid, axis=2)[0]
            results.append({"frame": index, "backgroundInliers": int(inliers.sum()), "medianViewShiftPixels": float(np.median(shifts)), "maxViewShiftPixels": float(shifts.max())})
        return {"background": str(background_path), "method": "Forward/backward-checked background flow, actor-depth exclusion and RANSAC similarity", "samples": results,
                "maxViewShiftPixels": max(item["maxViewShiftPixels"] for item in results)}
    finally:
        rgb.release(); depth.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scene = json.loads(args.scene.read_text())
    report = measure_camera(args.scene.parent / scene["media"]["background"], args.scene.parent / scene["media"]["depth"])
    report["example"] = scene["name"]
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
