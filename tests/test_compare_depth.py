"""Pure helpers of tools/compare_depth_backends.py and the Depth Pro 2 download in tools/slurm/precache_weights.py
(no models, GPU or network needed)."""
import hashlib
import io
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import calibrate_background as cb  # noqa: E402
import compare_depth_backends as cdb  # noqa: E402
from test_calibrate import plane_depth, synthetic_camera  # noqa: E402


class Helpers(unittest.TestCase):
    def test_similarity_fit_recovers_scale_rotation_and_reflection(self):
        rng = np.random.default_rng(2)
        source = rng.uniform(-10, 10, (200, 2))
        angle = math.radians(37)
        R = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        for mirror in (np.eye(2), np.diag([1.0, -1.0])):
            target = 1.7 * source @ (R @ mirror).T + [5.0, -3.0]
            fit = cdb.similarity_fit(source, target)
            self.assertAlmostEqual(fit["scale"], 1.7, places=9)
            self.assertLess(fit["relative_rms"], 1e-9)
            self.assertEqual(fit["reflected"], bool(np.linalg.det(mirror) < 0))
        noisy = cdb.similarity_fit(source, 2 * source + rng.normal(0, 1.0, source.shape))
        self.assertGreater(noisy["relative_rms"], 0.02)

    def test_homography_check_agrees_with_a_consistent_homography(self):
        w, h = 480, 270
        focal = h / (2 * math.tan(math.radians(40) / 2))
        n_up, d = synthetic_camera(6.0, 20.0, 2.0)
        geometry = cb.depthpro2_geometry(plane_depth(n_up, d, focal, w, h, sky_rows=60), focal)
        fit = cb.estimate_calibration(geometry, np.random.default_rng(7))
        # The image -> ground homography of this camera, in units of 0.5 m, with mirrored axes.
        size = cb.output_size(w, h)
        uv = [(x, y) for x in (20, 240, 460) for y in (150, 200, 260)]
        ground = np.array([cb.unproject_ground(((x + .5) / w, (y + .5) / h), fit["camera"], size) for x, y in uv])
        import cv2
        H, _ = cv2.findHomography(np.array(uv, float) + .5, ground * [2.0, -2.0])
        check = cdb.homography_check(fit, H, np.random.default_rng(1))
        self.assertAlmostEqual(check["scale"], 2.0, delta=1e-3)
        self.assertLess(check["relative_rms"], 1e-3)
        self.assertTrue(check["reflected"])

    def test_frame_choices(self):
        self.assertEqual(cdb.spread_indices(1000, 3), [50, 500, 949])
        self.assertEqual(len(cdb.spread_indices(1000, 10)), 10)
        self.assertEqual(cdb.spread_indices(5, 10), [0, 1, 2, 3])
        self.assertEqual(cdb.window_indices(100, 4, 2), [46, 48, 50, 52])
        self.assertEqual(cdb.window_indices(3, 8, 1), [0, 1, 2])

    def test_spread_ignores_failures_and_summary_renders(self):
        good = {"focal_px": 1000.0, "fov": 40.0, "height": 2.0, "pitch": 5.0, "roll": 0.1, "ground_inliers": 10,
                "ground_error": 0.1}
        stats = cdb.spread([good, {**good, "height": 4.0}, {"error": "too few ground points"}])
        self.assertEqual((stats["count"], stats["failed"]), (2, 1))
        self.assertAlmostEqual(stats["height"]["mean"], 3.0)
        self.assertAlmostEqual(stats["height"]["std"], 1.0)
        report = {"id": "x", "device": "cpu", "frames": [1, 2],
                  "source": {"name": "x.mp4", "width": 4, "height": 3, "frames": 9},
                  "backends": {"moge2": {"median": good, "frames_spread": stats, "seconds_median": 1.0,
                                         "seconds_per_frame": 1.0, "frames": [{"error": "too few ground points"}],
                                         "homography": {"scale": 1.2, "relative_rms": .05, "points": 9}},
                               "depthpro2-l": {"error": "cannot load: no module"}}}
        text = cdb.format_summary(report)
        self.assertIn("| moge2 | frames | 2 (1 failed) |", text)
        self.assertIn("3.00 ± 1.00", text)
        self.assertIn("Failed fits: too few ground points", text)
        self.assertIn("| moge2 | 1.200 | 0.050 | 9 |", text)
        self.assertIn("cannot load", text)


class RunBackend(unittest.TestCase):
    def test_rows_for_per_frame_and_clip_backends(self):
        w, h = 240, 136
        focal = h / (2 * math.tan(math.radians(40) / 2))
        n_up, d = synthetic_camera(2.0, 10.0, 1.0)
        geometry = cb.depthpro2_geometry(plane_depth(n_up, d, focal, w, h, sky_rows=30), focal)
        clips = []

        def infer(rgb):
            return geometry

        def infer_video(frames, window):
            clips.append((len(frames), window))
            return [geometry] * len(frames)

        rgb = np.zeros((h, w, 3), np.uint8)
        args = types.SimpleNamespace(seed=7, ground_top=0.45, frame_indices=[10, 20, 30], video_indices=[50, 51],
                                     video_window=16, resolved_device="cpu")
        with tempfile.TemporaryDirectory() as out:
            moge = cdb.run_backend("moge2", lambda: (infer, None), args, rgb, [rgb] * 3, [rgb] * 2, Path(out), None)
            dp2 = cdb.run_backend("depthpro2-l", lambda: (infer, infer_video), args, rgb, [rgb] * 3, [rgb] * 2,
                                  Path(out), None)
        self.assertEqual(clips, [(3, 3), (2, 16)], "spread frames as one clip, then the window")
        self.assertEqual((moge["video_mode"], dp2["video_mode"]), ("per-frame", "infer_video"))
        self.assertNotIn("frames_clip", moge)
        self.assertEqual([r["frame"] for r in dp2["frames_clip"]], [10, 20, 30])
        self.assertAlmostEqual(dp2["frames_clip_spread"]["height"]["mean"], 2.0, delta=0.01)
        text = cdb.format_summary({"id": "x", "device": "cpu", "frames": [10, 20, 30], "video_frames": [50, 51],
                                   "source": {"name": "x.mp4", "width": w, "height": h, "frames": 60},
                                   "backends": {"moge2": moge, "depthpro2-l": dp2}})
        self.assertIn("| moge2 | window | 2 |", text)
        self.assertIn("| depthpro2-l | frames, clip | 3 |", text)
        self.assertIn("| depthpro2-l | window, clip | 2 |", text)


def import_precache():
    """precache_weights.py imports huggingface_hub at the top; stub it where it is not installed (CI)."""
    try:
        import huggingface_hub  # noqa: F401
        stubs = {}
    except ImportError:
        stubs = {"huggingface_hub": types.SimpleNamespace(constants=types.SimpleNamespace(HF_HOME="/nonexistent"),
                                                          hf_hub_download=None, snapshot_download=None)}
    with mock.patch.dict(sys.modules, stubs):
        sys.path.insert(0, str(ROOT / "tools" / "slurm"))
        import precache_weights
    return precache_weights


class FakeResponse(io.BytesIO):
    def __init__(self, body, length):
        super().__init__(body)
        self.headers = {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class DepthPro2Download(unittest.TestCase):
    def setUp(self):
        self.pw = import_precache()
        self.urls = []

    def opener(self, body=b"weights", length=None):
        def open_url(url):
            self.urls.append(url)
            return FakeResponse(body, len(body) if length is None else length)
        return open_url

    def test_downloads_size_and_fov_records_hashes_and_skips_on_rerun(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            paths = self.pw.fetch_depthpro2(["l"], folder, opener=self.opener())
            self.assertEqual([p.name for p in paths], [self.pw.DEPTHPRO2["l"], self.pw.DEPTHPRO2_FOV])
            self.assertEqual(self.urls, [f"{self.pw.DEPTHPRO2_ROOT}/{p.name}" for p in paths])
            sums = self.pw.read_sums(folder)
            self.assertEqual(sums[paths[0].name], hashlib.sha256(b"weights").hexdigest())
            self.pw.fetch_depthpro2(["l"], folder, opener=self.opener())
            self.pw.fetch_depthpro2(["l"], folder, offline=True)
            self.assertEqual(len(self.urls), 2, "rerun downloads nothing")
            paths[0].write_bytes(b"corrupt")
            with self.assertRaises(SystemExit):
                self.pw.fetch_depthpro2(["l"], folder, offline=True)

    def test_short_download_is_refused_and_missing_offline_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with self.assertRaises(SystemExit):
                self.pw.fetch_depthpro2(["s"], folder, opener=self.opener(b"half", length=100))
            self.assertEqual(list(folder.glob("*.pt*")), [], "no partial file is left behind")
            with self.assertRaises(SystemExit):
                self.pw.fetch_depthpro2(["s"], folder, offline=True)

    def test_checkpoint_names_match_the_upstream_presets(self):
        try:
            from depth_pro_2 import PRESETS
        except ImportError:
            self.skipTest("depth_pro_2 not installed (requirements-depthpro2.txt)")
        for size, name in self.pw.DEPTHPRO2.items():
            self.assertEqual(PRESETS[f"depthpro2-{size}"].checkpoint_uri, f"{self.pw.DEPTHPRO2_ROOT}/{name}")
            self.assertEqual(PRESETS[f"depthpro2-{size}"].fov_checkpoint_uri, f"{self.pw.DEPTHPRO2_ROOT}/{self.pw.DEPTHPRO2_FOV}")


if __name__ == "__main__":
    unittest.main()
