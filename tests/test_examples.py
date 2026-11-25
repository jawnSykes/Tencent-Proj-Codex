import json
from pathlib import Path
import unittest
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_camera import measure_camera


class RealExampleTests(unittest.TestCase):
    def test_former_courtside_pair_uses_a_steadier_source(self):
        manifest = Path("web/assets/examples/court-dog/scene.json")
        scene = json.loads(manifest.read_text())
        self.assertEqual(scene["name"], "Enclosure visitor")
        self.assertEqual(scene["preparation"]["background"]["source"], "elephant")
        self.assertNotIn("tennis", scene["media"]["background"])
        report = measure_camera(manifest.parent / scene["media"]["background"], manifest.parent / scene["media"]["depth"])
        self.assertEqual(len(report["samples"]), 5)
        self.assertLess(report["maxViewShiftPixels"], 10, "A large camera pan must not return to the replacement preset")

    def test_real_foregrounds_have_matching_masks_and_visible_pose_animation(self):
        media = Path("web/assets/examples/media")
        for name in ["dog", "camel", "breakdance-flare"]:
            with self.subTest(subject=name):
                rgb = cv2.VideoCapture(str(media / f"{name}-object.webm"))
                mask = cv2.VideoCapture(str(media / f"{name}-mask.webm"))
                try:
                    self.assertTrue(rgb.isOpened() and mask.isOpened())
                    for prop in [cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS]:
                        self.assertEqual(rgb.get(prop), mask.get(prop))
                    self.assertEqual(rgb.get(cv2.CAP_PROP_FPS), 24)
                    ok, first = mask.read(); self.assertTrue(ok)
                    mask.set(cv2.CAP_PROP_POS_FRAMES, 20)
                    ok, later = mask.read(); self.assertTrue(ok)
                    first = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
                    later = cv2.cvtColor(later, cv2.COLOR_BGR2GRAY)
                    self.assertGreater(float(np.mean(cv2.absdiff(first, later))), 2, "The subject must change pose, not only placement")
                    coverage = np.mean(first > 128)
                    self.assertGreater(coverage, .03); self.assertLess(coverage, .8)
                finally:
                    rgb.release(); mask.release()

    def test_real_backgrounds_are_720p_video_with_synchronized_depth_layers(self):
        catalog = json.loads(Path("web/assets/examples/catalog.json").read_text())
        for example in catalog["examples"]:
            if example["kind"] != "real":
                continue
            manifest = Path("web") / example["manifest"]
            scene = json.loads(manifest.read_text())
            with self.subTest(scene=example["id"]):
                captures = [cv2.VideoCapture(str(manifest.parent / scene["media"][key])) for key in ["background", "depth"]]
                try:
                    for capture in captures:
                        self.assertTrue(capture.isOpened())
                        self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_WIDTH), 1280)
                        self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_HEIGHT), 720)
                    self.assertEqual(captures[0].get(cv2.CAP_PROP_FRAME_COUNT), captures[1].get(cv2.CAP_PROP_FRAME_COUNT))
                    _, first = captures[0].read()
                    captures[0].set(cv2.CAP_PROP_POS_FRAMES, 20)
                    ok, later = captures[0].read(); self.assertTrue(ok)
                    self.assertGreater(float(np.mean(cv2.absdiff(first, later))), 1)
                finally:
                    for capture in captures:
                        capture.release()


if __name__ == "__main__":
    unittest.main()
