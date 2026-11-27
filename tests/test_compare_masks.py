"""Checks for tools/compare_masks.py (synthetic masks; no model needed)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import compare_masks as cm  # noqa: E402

W, H, FPS, FRAMES = 160, 120, 24, 12


def write_masks(path, box_for):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), FPS, (W, H))
    for i in range(FRAMES):
        frame = np.zeros((H, W, 3), np.uint8)
        box = box_for(i)
        if box:
            x0, y0, x1, y1 = box
            frame[y0:y1, x0:x1] = 255
        writer.write(frame)
    writer.release()


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        write_masks(self.tmp / "ref.webm", lambda i: (40, 30, 80, 100))

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_identical_masks_score_one_with_no_drift(self):
        report = cm.compare(self.tmp / "ref.webm", self.tmp / "ref.webm")
        self.assertEqual(report["iou"]["min"], 1.0)
        self.assertEqual(report["anchorDriftPx"]["max"], 0.0)
        self.assertEqual(report["candidateEmptyFrames"], [])

    def test_shift_lowers_iou_and_reports_signed_anchor_drift(self):
        # Candidate 4 px right and 6 px lower (feet at y=106): IoU = 36*64 / (40*70*2 - 36*64).
        write_masks(self.tmp / "cand.webm", lambda i: None if i == 5 else (44, 36, 84, 106))
        report = cm.compare(self.tmp / "cand.webm", self.tmp / "ref.webm", self.tmp / "ref.webm", self.tmp / "out")
        expected = 36 * 64 / (2 * 40 * 70 - 36 * 64)
        self.assertAlmostEqual(report["iou"]["median"], expected, delta=.03)
        self.assertEqual(report["candidateEmptyFrames"], [5])
        self.assertEqual(report["frames"][5]["iou"], 0.0)
        frame = report["frames"][0]
        self.assertAlmostEqual(frame["anchorDx"], 4, delta=1)
        self.assertAlmostEqual(frame["anchorDy"], 6, delta=1)
        self.assertEqual(report["overlayFrames"]["worst-iou-1"], 5)
        saved = json.loads((self.tmp / "out" / "report.json").read_text())
        self.assertEqual(saved["iou"], report["iou"])
        self.assertTrue(list((self.tmp / "out" / "overlays").glob("worst-iou-1-frame0005.png")))

    def test_box_prompt_from_reference(self):
        self.assertEqual(cm.reference_box(self.tmp / "ref.webm"), (40, 30, 40, 70))

    def test_mismatched_videos_are_rejected(self):
        writer = cv2.VideoWriter(str(self.tmp / "short.webm"), cv2.VideoWriter_fourcc(*"VP80"), FPS, (W, H))
        for _ in range(FRAMES - 2):
            writer.write(np.zeros((H, W, 3), np.uint8))
        writer.release()
        with self.assertRaises(ValueError):
            cm.compare(self.tmp / "short.webm", self.tmp / "ref.webm")

    def test_iou_of_two_empty_masks_is_undefined(self):
        empty = np.zeros((4, 4), bool)
        self.assertIsNone(cm.iou(empty, empty))


if __name__ == "__main__":
    unittest.main()
