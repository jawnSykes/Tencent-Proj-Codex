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


def plane_depth(n_up, d, focal, width, height, sky_rows=0):
    """Optical-axis depth of the plane n.X + d = 0 for every pixel (inf where the ray misses it, and for sky rows)."""
    ys, xs = np.mgrid[0:height, 0:width]
    rays = np.stack([(xs + 0.5 - width / 2) / focal, (ys + 0.5 - height / 2) / focal, np.ones((height, width))], axis=-1)
    t = -d / (rays @ n_up)
    depth = np.where(t > 0, t, np.inf)
    depth[:sky_rows] = np.inf
    return depth


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def __float__(self):
        return float(self.value)


class DepthPro2Backend(unittest.TestCase):
    """The Depth Pro 2 path without weights or torch: depth -> run_moge-style dict -> the same calibration."""

    def setUp(self):
        self.w, self.h = 480, 270
        self.fov = 40.0
        self.focal = self.h / (2 * math.tan(math.radians(self.fov) / 2))

    def test_unprojection_inverts_the_pinhole_projection(self):
        depth = np.random.default_rng(1).uniform(1, 30, (self.h, self.w))
        points = cb.points_from_depth(depth, self.focal)
        np.testing.assert_allclose(points[..., 2], depth)
        ys, xs = np.mgrid[0:self.h, 0:self.w]
        np.testing.assert_allclose(self.focal * points[..., 0] / points[..., 2] + self.w / 2, xs + 0.5, atol=1e-9)
        np.testing.assert_allclose(self.focal * points[..., 1] / points[..., 2] + self.h / 2, ys + 0.5, atol=1e-9)

    def test_point_map_normals_point_up_and_towards_the_camera(self):
        n_up, d = synthetic_camera(2.0, 15.0, 5.0)
        depth = plane_depth(n_up, d, self.focal, self.w, self.h)
        geometry = cb.depthpro2_geometry(depth, self.focal)
        normal, ok = geometry["normal"], np.linalg.norm(geometry["normal"], axis=-1) > 0
        self.assertGreater(ok[self.h // 2:].mean(), 0.9)
        self.assertGreater((normal[ok] @ n_up).min(), math.cos(math.radians(0.5)))
        self.assertTrue((normal[ok][:, 1] < 0).all(), "upward normals have y < 0, as MoGe's do")
        self.assertTrue(((normal * geometry["points"]).sum(-1)[ok] < 0).all())
        self.assertFalse(ok[:, :1].any() or ok[-1:].any(), "border pixels have no central difference")

    def test_geometry_dict_matches_moge_and_drops_sky_and_far_values(self):
        n_up, d = synthetic_camera(1.5, 4.0, 0.0)
        depth = plane_depth(n_up, d, self.focal, self.w, self.h, sky_rows=40)
        depth[100, 100] = 5000.0                               # kilometres away: masked like sky
        geometry = cb.depthpro2_geometry(depth, self.focal)
        self.assertLessEqual({"points", "mask", "intrinsics", "normal"}, set(geometry))
        self.assertEqual(geometry["points"].shape, (self.h, self.w, 3))
        self.assertEqual(geometry["normal"].shape, (self.h, self.w, 3))
        self.assertEqual(geometry["mask"].dtype, bool)
        self.assertFalse(geometry["mask"][:40].any() or geometry["mask"][100, 100])
        self.assertTrue(np.isfinite(geometry["points"]).all(), "masked pixels carry zeros, not inf")
        K = geometry["intrinsics"]
        self.assertAlmostEqual(K[0, 0], self.focal / self.w)
        self.assertAlmostEqual(K[1, 1], self.focal / self.h)
        self.assertEqual((K[0, 2], K[1, 2]), (0.5, 0.5))

    def test_calibration_from_depth_recovers_the_camera(self):
        for height, pitch, roll in [(1.4, 6.0, 0.0), (8.0, 25.0, -4.0), (3.0, 12.0, 3.0)]:
            n_up, d = synthetic_camera(height, pitch, roll)
            depth = plane_depth(n_up, d, self.focal, self.w, self.h, sky_rows=self.h // 4)
            geometry = cb.depthpro2_geometry(depth, self.focal)
            fit = cb.estimate_calibration(geometry, np.random.default_rng(7))
            self.assertEqual(fit["method"], "dominant upward normal in the lower image")
            self.assertAlmostEqual(fit["camera"]["height"], height, delta=1e-3 * height)
            self.assertAlmostEqual(fit["camera"]["pitch"], pitch, delta=0.05)
            self.assertAlmostEqual(fit["camera"]["roll"], roll, delta=0.05)
            self.assertAlmostEqual(fit["camera"]["fov"], self.fov, places=6)
            self.assertLess(fit["ground_error"], 1e-3 * height)

    def test_config_uses_local_checkpoints_and_refuses_missing_ones_offline(self):
        import dataclasses
        import tempfile
        import types
        from unittest import mock

        @dataclasses.dataclass
        class Config:
            checkpoint_uri: str = "https://cdn.example/m/depthpro2-l-abc.pt"
            fov_checkpoint_uri: str = "https://cdn.example/m/depthpro2-fov-def.pt"

        stub = types.SimpleNamespace(PRESETS={"depthpro2-l": Config()})
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, {"depth_pro_2": stub}):
            weights = Path(folder)
            (weights / "depthpro2-l-abc.pt").write_bytes(b"x")
            with mock.patch.dict("os.environ", {"HF_HUB_OFFLINE": "0"}):
                config = cb.depthpro2_config("l", weights)
            self.assertEqual(config.checkpoint_uri, str(weights / "depthpro2-l-abc.pt"))
            self.assertTrue(config.fov_checkpoint_uri.startswith("https://"), "online: upstream downloads the rest")
            with mock.patch.dict("os.environ", {"HF_HUB_OFFLINE": "1"}), self.assertRaises(SystemExit):
                cb.depthpro2_config("l", weights)
            (weights / "depthpro2-fov-def.pt").write_bytes(b"x")
            with mock.patch.dict("os.environ", {"HF_HUB_OFFLINE": "1"}):
                self.assertEqual(cb.depthpro2_config("l", weights).fov_checkpoint_uri, str(weights / "depthpro2-fov-def.pt"))
            with mock.patch.dict("os.environ", {"DEPTHPRO2_DIR": folder}):
                self.assertEqual(cb.depthpro2_weights_dir(), weights)

    def test_loader_wraps_the_upstream_api(self):
        import types
        from unittest import mock

        n_up, d = synthetic_camera(2.0, 10.0, 0.0)
        depth = plane_depth(n_up, d, self.focal, self.w, self.h)
        calls = []

        class Model:
            def infer(self, x, f_px=None):
                calls.append(("infer", x))
                return {"depth": FakeTensor(depth), "focallength_px": FakeTensor(self_focal)}

            def infer_video(self, frames, window, overlap):
                frames = list(frames)
                calls.append(("video", len(frames), window, overlap))
                return [{"depth": FakeTensor(depth), "focallength_px": FakeTensor(self_focal)} for _ in frames]

        self_focal = self.focal
        stub = types.SimpleNamespace(create_model_and_transforms=lambda config, device: (Model(), lambda rgb: rgb.shape))
        rgb = np.zeros((self.h, self.w, 3), np.uint8)
        with mock.patch.dict(sys.modules, {"depth_pro_2": stub}), mock.patch.object(cb, "depthpro2_config", lambda size: size):
            infer, infer_video = cb.load_depthpro2("l", "cpu")
            geometry = infer(rgb)
            video = infer_video([rgb] * 5, window=16)
        self.assertEqual(calls[0], ("infer", (self.h, self.w, 3)), "frames go in at full resolution")
        self.assertEqual(calls[1], ("video", 5, 16, 4))
        self.assertEqual(len(video), 5)
        self.assertAlmostEqual(geometry["intrinsics"][1, 1] * self.h, self.focal)

        class NoFov(Model):
            def infer(self, x, f_px=None):
                return {"depth": None, "focallength_px": None}

        stub.create_model_and_transforms = lambda config, device: (NoFov(), lambda rgb: rgb)
        with mock.patch.dict(sys.modules, {"depth_pro_2": stub}), mock.patch.object(cb, "depthpro2_config", lambda size: size):
            with self.assertRaises(SystemExit):
                cb.load_depthpro2("l", "cpu")[0](rgb)


if __name__ == "__main__":
    unittest.main()
