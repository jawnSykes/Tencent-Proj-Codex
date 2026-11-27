"""Geometry checks for tools/calibrate_background.py (no MoGe or video needed)."""
import json
import math
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import calibrate_background as cb  # noqa: E402

W, H = 1920, 1080
# (height m, pitch deg below the horizon, roll deg); includes level and upward-looking cameras.
CAMERAS = [(1.4, 6.0, 0.0), (8.0, 35.0, 4.5), (3.0, 18.0, -12.0), (1.5, -5.9, 1.0), (2.0, 2.0, 0.0)]


def synthetic_camera(height, pitch_deg, roll_deg):
    """World up in camera coordinates (x right, y down, z forward) for a camera with this pitch/roll."""
    t, r = math.radians(pitch_deg), math.radians(roll_deg)
    up_unrolled = np.array([math.sin(r), -math.cos(r), 0.0])
    return math.cos(t) * up_unrolled - math.sin(t) * np.array([0.0, 0.0, 1.0]), height


def ground_points(n_up, d, focal, rng, count=4000):
    """Camera-frame points on the plane n.X + d = 0, seen in the lower image."""
    u = rng.uniform(0, W, count)
    v = rng.uniform(0.5 * H, H, count)
    rays = np.stack([(u - W / 2) / focal, (v - H / 2) / focal, np.ones(count)], axis=1)
    t = -d / (rays @ n_up)
    keep = t > 0
    return rays[keep] * t[keep, None], u[keep], v[keep]


class CameraFit(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.fov = 42.0
        self.focal = H / (2 * math.tan(math.radians(self.fov) / 2))
        self.K = np.array([[self.focal / W, 0, 0.5], [0, self.focal / H, 0.5], [0, 0, 1]])

    def test_recovers_height_pitch_roll_and_fov(self):
        for height, pitch, roll in CAMERAS:
            n_up, d = synthetic_camera(height, pitch, roll)
            camera = cb.app_camera(cb.GroundFrame.from_plane(n_up, d), self.K)
            self.assertAlmostEqual(camera["height"], height, places=9)
            self.assertAlmostEqual(camera["pitch"], pitch, places=9)
            self.assertAlmostEqual(camera["roll"], roll, places=9)
            self.assertAlmostEqual(camera["fov"], self.fov, places=9)
            self.assertAlmostEqual(camera["distance"], height / math.tan(math.radians(max(pitch, 5.0))), places=9)

    def test_app_projection_matches_the_real_pinhole_camera(self):
        size = {"width": W, "height": H}
        for height, pitch, roll in CAMERAS:
            n_up, d = synthetic_camera(height, pitch, roll)
            frame = cb.GroundFrame.from_plane(n_up, d)
            camera = cb.app_camera(frame, self.K)
            points = np.array([[0.4, -0.2, 6.0], [-2.0, 1.0, 12.0], [3.0, 0.3, 25.0]])
            for X, P in zip(points, frame.to_app(points, camera["distance"])):
                x, y, depth = cb.project(P, camera, size)
                self.assertAlmostEqual(x, W / 2 + self.focal * X[0] / X[2], places=6)
                self.assertAlmostEqual(y, H / 2 + self.focal * X[1] / X[2], places=6)
                self.assertAlmostEqual(depth, X[2], places=9)   # depth layers use MoGe z directly
            ground, u, v = ground_points(n_up, d, self.focal, self.rng, 50)
            for X, uu, vv in zip(ground, u, v):
                g = cb.unproject_ground((uu / W, vv / H), camera, size)
                P = frame.to_app(X, camera["distance"])[0]
                self.assertAlmostEqual(P[1], 0.0, places=9)
                self.assertAlmostEqual(g[0], P[0], places=6)
                self.assertAlmostEqual(g[1], P[2], places=6)

    def test_ransac_plane_ignores_clutter(self):
        n_up, d = synthetic_camera(2.5, 20.0, 3.0)
        ground, _, _ = ground_points(n_up, d, self.focal, self.rng)
        ground += self.rng.normal(0, 0.01, ground.shape)
        clutter = ground[:800] + np.outer(self.rng.uniform(0.3, 2.0, 800), -n_up)   # bushes above the ground
        fit_n, fit_d, inliers = cb.fit_plane(np.vstack([ground, clutter]), self.rng)
        self.assertGreater(fit_n @ n_up, math.cos(math.radians(0.5)))
        self.assertAlmostEqual(fit_d, d, delta=0.03)
        self.assertGreater(inliers[: len(ground)].mean(), 0.95)
        self.assertLess(inliers[len(ground):].mean(), 0.05)

    def test_depth_layer_marks_only_raised_geometry(self):
        n_up, d = synthetic_camera(2.0, 15.0, 0.0)
        frame = cb.GroundFrame.from_plane(n_up, d)
        ys, xs = np.mgrid[0:H, 0:W]
        rays = np.stack([(xs - W / 2) / self.focal, (ys - H / 2) / self.focal, np.ones((H, W))], axis=-1)
        t = -d / (rays @ n_up)
        valid = t > 0
        points = np.where(valid[..., None], rays * t[..., None], 0.0)
        post = (xs > 900) & (xs < 1000) & (ys > 560) & (ys < 700)
        points[post] = rays[post] * 3.0                    # a post 3 m away, in front of where these rays meet the ground
        size = cb.output_size(W, H)
        image, depth_range, fraction = cb.depth_layer(points, valid | post, frame, 0.15, size)
        self.assertEqual(image.shape, (720, 1280))
        self.assertGreater(fraction, 0)
        scale = 1280 / W
        value = image[int(650 * scale), int(950 * scale)] / 255
        self.assertAlmostEqual(depth_range["near"] + value * (depth_range["far"] - depth_range["near"]), 3.0, delta=0.3)
        self.assertEqual(image[int(800 * scale), int(400 * scale)], 255, "ground must not occlude")

    def test_start_position_avoids_ground_behind_raised_geometry(self):
        n_up, d = synthetic_camera(2.0, 15.0, 0.0)
        frame = cb.GroundFrame.from_plane(n_up, d)
        camera = cb.app_camera(frame, self.K)
        ys, xs = np.mgrid[0:H, 0:W]
        rays = np.stack([(xs - W / 2) / self.focal, (ys - H / 2) / self.focal, np.ones((H, W))], axis=-1)
        points = rays * (-d / (rays @ n_up))[..., None]
        ground = ys > 0.5 * H
        occluder = (abs(xs - 0.5 * W) < 60) & (ys > 0.75 * H) & (ys < 0.85 * H)   # a bench right on the default spot
        plain = cb.start_position(points, ground, frame, camera, (W, H))
        clear = cb.start_position(points, ground, frame, camera, (W, H), occluder=occluder)
        def pixel(pos):
            p = cb.project([pos[0], 0.0, pos[1]], camera, {"width": W, "height": H})
            return p[0], p[1]
        x, y = pixel(plain)
        self.assertTrue(abs(x - 0.5 * W) < 60 and 0.75 * H < y < 0.85 * H, "default spot is on the bench")
        x, y = pixel(clear)
        # the clearance window (width 10%, 12% above, 3% below) around the start pixel misses the bench
        beside = abs(x - 0.5 * W) >= 60 + 0.05 * W - 1
        above_or_below = y <= 0.75 * H - 0.03 * H + 1 or y >= 0.85 * H + 0.12 * H - 1
        self.assertTrue(beside or above_or_below, (x, y))

    def test_output_size_keeps_aspect_and_short_side(self):
        self.assertEqual(cb.output_size(1920, 1080), {"width": 1280, "height": 720})
        self.assertEqual(cb.output_size(1080, 1920), {"width": 720, "height": 1280})

    @unittest.skipUnless(shutil.which("node"), "node is needed for the core.js cross-check")
    def test_python_projection_matches_core_js(self):
        cases = [({"height": 1.33, "distance": 12.9, "targetZ": 0, "fov": 40.4, "roll": -0.9}, [0.5, 0.0, 3.0]),
                 ({"height": 8.0, "distance": 11.4, "targetZ": 0, "fov": 55, "roll": 12}, [-3.0, 1.2, -6.0]),
                 ({"height": 1.3, "distance": 14.86, "targetZ": 0, "fov": 40.3, "roll": -0.14, "pitch": -5.88}, [0.4, 0.3, 2.0])]
        script = ("import {project} from './web/core.js';"
                  f"const cases={json.dumps(cases)};"
                  "console.log(JSON.stringify(cases.map(([c,p])=>project(p,c,{width:1280,height:720}))));")
        result = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, check=True,
                                           capture_output=True, text=True).stdout)
        for (camera, point), js in zip(cases, result):
            x, y, depth = cb.project(point, camera, {"width": 1280, "height": 720})
            self.assertAlmostEqual(x, js["x"], places=9)
            self.assertAlmostEqual(y, js["y"], places=9)
            self.assertAlmostEqual(depth, js["depth"], places=9)


if __name__ == "__main__":
    unittest.main()
