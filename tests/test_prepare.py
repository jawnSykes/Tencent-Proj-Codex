import sys
from pathlib import Path
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from prepare import chroma_alpha, mask_bounds, contact_anchor, refine_temporally, warp_previous, GrabCutTracker


class PreparationTests(unittest.TestCase):
    def test_contact_uses_support_not_animated_upper_body(self):
        alpha = np.zeros((100, 100), np.float32)
        alpha[80:95, 40:60] = 1
        alpha[20:80, 20:70] = 1
        first = contact_anchor(alpha, mask_bounds(alpha))
        alpha[20:80] = 0
        alpha[20:80, 40:90] = 1
        second = contact_anchor(alpha, mask_bounds(alpha))
        np.testing.assert_allclose(first, [.5, .95])
        np.testing.assert_allclose(first, second)

    def test_chroma_preserves_foreground_and_removes_key(self):
        image = np.zeros((80, 100, 3), np.uint8)
        image[:] = (46, 204, 13)
        image[20:70, 30:60] = (20, 40, 230)
        alpha = chroma_alpha(image, [13/255, 204/255, 46/255], .22, .16)
        self.assertLess(alpha[0, 0], .01)
        self.assertGreater(alpha[40, 40], .99)
        self.assertEqual(mask_bounds(alpha), (30, 20, 60, 70))

    def test_backward_flow_follows_translating_foreground(self):
        random = np.random.default_rng(3)
        previous = random.integers(0, 255, (80, 100), dtype=np.uint8)
        transform = np.float32([[1, 0, 4], [0, 1, 0]])
        current = cv2.warpAffine(previous, transform, (100, 80))
        alpha = np.zeros((80, 100), np.float32); alpha[20:60, 30:50] = 1
        warped, confidence = warp_previous(current, previous, alpha)
        self.assertGreater(warped[40, 52], .8)
        self.assertLess(warped[40, 31], .2)
        self.assertGreater(confidence[40, 40], .5)

    def test_temporal_filter_rejects_disagreements_to_avoid_ghosting(self):
        current = np.array([[0, .5, 1]], np.float32)
        previous = np.array([[1, .6, 0]], np.float32)
        result = refine_temporally(current, previous, np.ones_like(current), .5)
        np.testing.assert_allclose(result, [[0, .55, 1]], atol=1e-6)

    def test_grabcut_segments_simple_non_keyed_object(self):
        frame = np.full((100, 100, 3), 220, np.uint8)
        frame[20:80, 35:65] = (10, 40, 180)
        tracker = GrabCutTracker((25, 10, 50, 80))
        alpha = tracker.segment(frame)
        self.assertGreater(alpha[40, 50], .99)
        self.assertLess(alpha[5, 5], .01)
        next_alpha = tracker.segment(frame, alpha)
        self.assertGreater(next_alpha[40, 50], .99)


if __name__ == "__main__":
    unittest.main()
