"""tools/scene_light.py and tools/diffusionlight_probe.py on synthetic inputs (no DiffusionLight, Intrinsic or CLIP)."""
import json
import math
import shutil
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
import diffusionlight_probe as probe  # noqa: E402
import relight_prep as rp  # noqa: E402
import scene_light as sl  # noqa: E402
from test_calibrate import plane_depth, synthetic_camera  # noqa: E402


def frame(pitch_deg=0.0):
    n_up, d = synthetic_camera(1.6, pitch_deg, 0.0)
    return cb.GroundFrame.from_plane(n_up, d)


def synthetic_envmap(f, sun=None, sun_value=400.0, sky=1.0, zenith_boost=0.0, ground=0.3, h=128, w=256):
    """A DiffusionLight-oriented map: sky (optionally brighter at the zenith), darker ground, optional sun disc."""
    grid = sl.envmap_directions(h, w)
    d = sl.view_to_app(grid[..., :3], f)
    y = np.where(d[..., 1] > 0, sky + zenith_boost * np.clip(d[..., 1], 0, 1), ground)
    if sun is not None:
        sun = np.asarray(sun, float) / np.linalg.norm(sun)
        y = np.where(d @ sun > math.cos(math.radians(3)), sun_value, y)
    return np.repeat(y[..., None], 3, axis=-1).astype(np.float32)


def angle(a, b):
    return math.degrees(math.acos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


class EnvmapOrientation(unittest.TestCase):
    def test_directions_follow_ball2envmap(self):
        h, w = 65, 129
        g = sl.envmap_directions(h, w)[..., :3]
        np.testing.assert_allclose(g[0, 0], [0, 1, 0], atol=1e-6)                # row 0 = zenith = up
        np.testing.assert_allclose(g[h // 2, 0], [0, 0, 1], atol=1e-6)           # theta 0, horizon: R = +x = towards camera
        np.testing.assert_allclose(g[h // 2, (w - 1) // 4], [-1, 0, 0], atol=1e-6)   # R = +y: image-left
        # The repo's own lookup: N = normalise(I + R), u = (1 - N.y) / 2 -> a left-pointing R lands left of centre.
        r = np.array([0.0, 1.0, 0.0])
        n = (np.array([1.0, 0, 0]) + r) / np.linalg.norm([1.0, 1.0, 0])
        self.assertLess((1 - n[1]) / 2, .5)

    def test_level_camera_maps_view_to_app(self):
        f = frame(0.0)
        np.testing.assert_allclose(sl.view_to_app(np.array([1.0, 0, 0]), f), [1, 0, 0], atol=1e-6)
        np.testing.assert_allclose(sl.view_to_app(np.array([0, 1.0, 0]), f), [0, 1, 0], atol=1e-6)
        np.testing.assert_allclose(sl.view_to_app(np.array([0, 0, 1.0]), f), [0, 0, 1], atol=1e-6)


class EnvmapLight(unittest.TestCase):
    def test_sun_direction_and_share_with_a_tilted_camera(self):
        f = frame(15.0)
        sun = np.array([0.5, 0.7, -0.4])
        light = sl.envmap_light(synthetic_envmap(f, sun), f)
        self.assertLess(angle(light["direction"], sun), 3)
        self.assertGreater(light["rawShare"], 0.3)
        self.assertLessEqual(light["share"], sl.MAX_SUN_SHARE)
        self.assertGreater(light["peakRatio"], 50)

    def test_overcast_sky_has_no_sun(self):
        f = frame(10.0)
        for env in (synthetic_envmap(f), synthetic_envmap(f, zenith_boost=1.0)):
            self.assertLess(sl.envmap_light(env, f)["share"], rp.MIN_SUN_SHARE)

    def test_clip_cross_check_only_removes_a_sun(self):
        self.assertEqual(sl.combine_share(.6, None)[0], .6)
        self.assertEqual(sl.combine_share(.6, {"sun": .1})[0], 0)
        self.assertEqual(sl.combine_share(.6, {"sun": .95})[0], .6)
        self.assertEqual(sl.combine_share(0, {"sun": .95})[0], 0)


class GroundFromShading(unittest.TestCase):
    def setUp(self):
        W, H = 320, 180
        focal = H / (2 * math.tan(math.radians(50) / 2))
        n_up, d = synthetic_camera(1.6, 15.0, 0.0)
        geometry = cb.depthpro2_geometry(plane_depth(n_up, d, focal, W, H, sky_rows=H // 3), focal)
        self.fit = cb.estimate_calibration(geometry, np.random.default_rng(7))
        self.W, self.H = W, H

    def test_dark_albedo_is_not_shade(self):
        reference = np.full((self.H, self.W, 3), 200, np.uint8)
        reference[:, :self.W // 2] = 40                       # wet asphalt on the left, evenly lit
        flat = np.ones((self.H, self.W), np.float32)
        gl = rp.ground_light(reference, self.fit, self.fit["camera"]["distance"], shading=flat, sun_share=.7)
        self.assertGreater(gl["map"].min(), .95)

    def test_measured_shade_and_overcast(self):
        reference = np.full((self.H, self.W, 3), 150, np.uint8)
        shading = np.ones((self.H, self.W), np.float32)
        shading[:, :self.W // 2] = .3                         # in shade: only the sky's 30 %
        gl = rp.ground_light(reference, self.fit, self.fit["camera"]["distance"], shading=shading, sun_share=.7)
        vis = gl["map"]
        self.assertLess(vis[:, : vis.shape[1] // 3].mean(), .15)
        self.assertGreater(vis[:, -vis.shape[1] // 3:].mean(), .85)
        gl = rp.ground_light(reference, self.fit, self.fit["camera"]["distance"], shading=shading, sun_share=.05)
        self.assertTrue(gl["diffuse"])
        self.assertTrue(np.all(gl["map"] == 1))

    def test_key_and_ambient_from_share(self):
        key = rp.DEFAULT_KEY
        k, amb = rp.key_and_ambient_from_share(.6, key)
        self.assertAlmostEqual(amb[0] + k[0] * key[1], 1, places=3)
        self.assertAlmostEqual(amb[0], .4, places=3)
        self.assertEqual(rp.key_and_ambient_from_share(.05, key), ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
        k, amb = rp.key_and_ambient_from_share(.99, np.array([0.0, .3, .95]))
        self.assertLessEqual(k[0] / amb[0], rp.MAX_KEY_RATIO + 1e-3)


class BackgroundAnalysis(unittest.TestCase):
    def setUp(self):
        self.cache = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.cache)
        (self.cache / "median.png").write_bytes(b"x")
        self.reference = np.zeros((8, 8, 3), np.uint8)

    def test_computes_once_and_reuses(self):
        calls = []
        with mock.patch.object(sl, "intrinsic_shading", side_effect=lambda r, d: calls.append("i") or np.ones((8, 8))), \
                mock.patch.object(sl, "sky_condition", side_effect=lambda r, d: calls.append("c") or {"sun": .2}):
            sl.analyse_background(self.cache, self.reference, "cpu")
            sl.analyse_background(self.cache, self.reference, "cpu")
        self.assertEqual(calls, ["i", "c"])
        cached = sl.load_cache(self.cache)
        self.assertEqual(cached["shading"].shape, (8, 8))
        self.assertEqual(cached["sky"], {"sun": .2})
        self.assertNotIn("envmap", cached)

    def test_missing_models_skip_or_fail(self):
        missing = mock.patch.object(sl, "intrinsic_shading", side_effect=ImportError("no intrinsic"))
        with missing, mock.patch.object(sl, "sky_condition", return_value={"sun": .5}), mock.patch("builtins.print"):
            self.assertEqual(sl.analyse_background(self.cache, self.reference, "cpu", "auto"), {"sky": "computed"})
        with missing, self.assertRaises(SystemExit):
            sl.analyse_background(self.cache, self.reference, "cpu", "require")
        self.assertEqual(sl.analyse_background(self.cache, self.reference, "cpu", "off"), {})


class Probe(unittest.TestCase):
    def test_letterbox_keeps_aspect(self):
        from PIL import Image
        square = probe.letterbox(Image.new("RGB", (1280, 720), (255, 255, 255)))
        self.assertEqual(square.size, (1024, 1024))
        a = np.asarray(square)
        self.assertEqual(a[0, 512].tolist(), [0, 0, 0])            # black band above
        self.assertEqual(a[512, 512].tolist(), [255, 255, 255])
        self.assertEqual(int((a[:, 512, 0] > 128).sum()), 576)     # 720 * 1024 / 1280

    def test_runs_the_repo_scripts_and_saves_the_map(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        from PIL import Image
        Image.new("RGB", (64, 36)).save(tmp / "median.png")
        calls = []
        fake_ezexr = types.SimpleNamespace(imread=lambda p: np.ones((16, 32, 3), np.float32) * 2)
        with mock.patch.object(probe.subprocess, "run", side_effect=lambda cmd, **kw: calls.append(cmd)), \
                mock.patch.dict(sys.modules, {"ezexr": fake_ezexr}), mock.patch("builtins.print"):
            probe.main([str(tmp / "median.png"), "--work", str(tmp / "work"), "--repo", str(tmp / "repo"), "--algorithm", "normal"])
        self.assertEqual([Path(c[1]).name for c in calls], ["inpaint.py", "ball2envmap.py", "exposure2hdr.py"])
        self.assertIn("normal", calls[0])
        self.assertTrue((tmp / "work" / "input" / "frame.png").is_file())
        self.assertEqual(np.load(tmp / "envmap.npy").shape, (16, 32, 3))
        self.assertEqual(json.loads((tmp / "envmap.json").read_text())["algorithm"], "normal")
        self.assertTrue((tmp / "envmap-preview.png").is_file())


if __name__ == "__main__":
    unittest.main()
