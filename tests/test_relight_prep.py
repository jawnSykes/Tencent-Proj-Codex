"""tools/relight_prep.py on synthetic inputs with known answers (no Depth Pro 2 needed)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import calibrate_background as cb  # noqa: E402
import relight_prep as rp  # noqa: E402
from test_calibrate import plane_depth, synthetic_camera  # noqa: E402


def sphere(h=240, w=320, radius_px=80, distance=4.0, focal=400.0):
    """Depth (metres) and alpha of a sphere centred in the image; radius in metres matches radius_px at distance."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    r_m = radius_px * distance / focal
    px, py = (xs + .5 - w / 2) * distance / focal, (ys + .5 - h / 2) * distance / focal
    inside = px ** 2 + py ** 2 < r_m ** 2
    depth = np.where(inside, distance - np.sqrt(np.clip(r_m ** 2 - px ** 2 - py ** 2, 0, None)), distance * 3)
    return depth, inside.astype(np.float32), focal


def hemisphere_normals(n, rng):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v[:, 2] = np.abs(v[:, 2])        # facing the camera
    return v


class SphericalHarmonics(unittest.TestCase):
    def test_sh1_fit_recovers_a_linear_light(self):
        rng = np.random.default_rng(1)
        n = hemisphere_normals(5000, rng)
        truth = np.array([0.6, 0.2, 0.3, -0.1])
        values = truth[0] + n @ truth[1:] + rng.normal(0, .01, len(n))
        np.testing.assert_allclose(rp.fit_sh1(n, values), truth, atol=.01)

    def test_sh1_direction_survives_lambert_clamp_and_outliers(self):
        rng = np.random.default_rng(2)
        n = hemisphere_normals(8000, rng)
        L = np.array([-.5, .7, .5]) / np.linalg.norm([-.5, .7, .5])
        values = .2 + .8 * np.clip(n @ L, 0, None)
        values[:400] = rng.uniform(0, 3, 400)               # specular / albedo outliers
        c = rp.fit_sh1(n, values)
        angle = math.degrees(math.acos(np.clip(c[1:] @ L / np.linalg.norm(c[1:]), -1, 1)))
        # An order-1 fit to a clamped cosine seen over one hemisphere is biased (about 12 deg here); that is the model's
        # limit, so the report flags the estimate and the app lets you override it.
        self.assertLess(angle, 15)

    def test_source_light_has_mean_one_and_bounded_strength(self):
        rng = np.random.default_rng(3)
        n = hemisphere_normals(3000, rng)
        sh = rp.source_light(n, .5 + 2.0 * n[:, 0])["sh"]
        self.assertAlmostEqual(float(np.mean(sh[0] + n @ np.array(sh[1:]))), 1.0, places=2)
        self.assertLessEqual(np.linalg.norm(sh[1:]), .8 + 1e-6)
        self.assertEqual(rp.source_light(n[:10], np.ones(10))["sh"], [1.0, 0.0, 0.0, 0.0])


class SubjectGeometry(unittest.TestCase):
    def test_sphere_normals_depth_and_thickness(self):
        depth, alpha, focal = sphere()
        g = rp.frame_geometry(depth, focal, alpha)
        h, w = alpha.shape
        cy, cx = h // 2, w // 2
        self.assertGreater(g["normal"][cy, cx, 2], .95, "centre faces the camera")
        self.assertGreater(g["normal"][cy, cx + 70, 0], .5, "right side points right")
        self.assertGreater(g["normal"][cy - 70, cx, 1], .5, "top points up (billboard y up)")
        self.assertEqual(g["depth"][cy, cx], g["depth"][alpha > .5].max(), "centre is nearest the camera")
        self.assertAlmostEqual(g["thickness"][cy, cx], 2 * 80 / h, delta=.1 * 2 * 80 / h)
        middle = (g["depth"] - g["thickness"] / 2)[alpha > .5]
        self.assertAlmostEqual(float(np.median(middle)), 0, places=4, msg="volume centred on the billboard plane")
        self.assertFalse(g["normal"][alpha < .5].any() or g["depth"][alpha < .5].any())

    def test_depth_units_ignore_metric_scale(self):
        depth, alpha, focal = sphere()
        a = rp.frame_geometry(depth, focal, alpha)
        b = rp.frame_geometry(depth * 3.0, focal, alpha)    # same shape, three times further and bigger
        np.testing.assert_allclose(a["depth"], b["depth"], atol=2e-3)

    def test_tiles_round_trip(self):
        depth, alpha, focal = sphere()
        g = rp.frame_geometry(depth, focal, alpha)
        frame = rp.pack_tiles(g, .5, .8)
        self.assertEqual(frame.shape, alpha.shape)
        back = rp.unpack_tiles(frame, .5, .8)
        h, w = alpha.shape
        import cv2
        half = lambda x: cv2.resize(x, (w // 2, h // 2), interpolation=cv2.INTER_AREA)  # noqa: E731
        inside = half(g["thickness"]) > 0
        self.assertLess(np.abs(back["nx"] - half(g["normal"][..., 0]))[inside].max(), .03)
        self.assertLess(np.abs(back["depth"] - half(g["depth"]))[inside].max(), .01)
        self.assertLess(np.abs(back["thickness"] - half(g["thickness"]))[inside].max(), .01)
        self.assertTrue(np.all(np.abs(back["nx"][~half(alpha).astype(bool)]) < .01), "neutral outside")


class SceneLight(unittest.TestCase):
    def test_shadow_direction_from_light_and_guards(self):
        direction, notes = rp.guard_shadow(rp.DEFAULT_KEY)
        np.testing.assert_allclose(direction, [.85, -.5], atol=1e-3)
        self.assertEqual(notes, {})
        direction, notes = rp.guard_shadow([1.0, .02, 0.0])          # low, side-on sun
        self.assertIn("elevationClampedFrom", notes)
        self.assertIn("warning", notes)
        self.assertGreaterEqual(abs(direction[1]), rp.MIN_SHADOW_Z)
        self.assertTrue(all(abs(v) <= 4 for v in direction))
        direction, _ = rp.guard_shadow([0, 1, 0])                       # overhead: short shadow, still valid
        self.assertLess(np.hypot(*direction), .1 + 1e-6)

    def test_key_direction_falls_back_without_normal_variety(self):
        rng = np.random.default_rng(4)
        ground_only = np.tile([0.0, 1.0, 0.0], (2000, 1)) + rng.normal(0, .01, (2000, 3))
        key, info = rp.key_direction(ground_only, rng.uniform(.2, .4, 2000))
        self.assertFalse(info["estimated"])
        np.testing.assert_allclose(key, rp.DEFAULT_KEY)
        n = hemisphere_normals(6000, rng)
        n[:, [1, 2]] = n[:, [2, 1]]                                     # upper hemisphere in app y
        L = np.array([.6, .6, .5]) / np.linalg.norm([.6, .6, .5])
        key, info = rp.key_direction(n, .1 + np.clip(n @ L, 0, None))
        self.assertTrue(info["estimated"])
        self.assertLess(math.degrees(math.acos(np.clip(key @ L, -1, 1))), 10)
        weak = .5 + .05 * np.clip(n @ L, 0, None)                      # almost no directional signal
        key, info = rp.key_direction(n, weak)
        self.assertFalse(info["estimated"])
        horizon = np.array([-1.0, .02, -.08]) / np.linalg.norm([-1.0, .02, -.08])
        key, info = rp.key_direction(n, .1 + np.clip(n @ horizon, 0, None))
        self.assertFalse(info["estimated"], "a key fitted on the horizon is not trusted")
        np.testing.assert_allclose(key, rp.DEFAULT_KEY)

    def test_ground_map_finds_shade_and_colours_normalise(self):
        W, H = 320, 180
        focal = H / (2 * math.tan(math.radians(50) / 2))
        n_up, d = synthetic_camera(1.6, 15.0, 0.0)
        geometry = cb.depthpro2_geometry(plane_depth(n_up, d, focal, W, H, sky_rows=H // 3), focal)
        fit = cb.estimate_calibration(geometry, np.random.default_rng(7))
        reference = np.full((H, W, 3), 200, np.uint8)
        reference[:, :W // 2] = 70                                        # left half of the ground in shade
        gl = rp.ground_light(reference, fit, fit["camera"]["distance"])
        self.assertFalse(gl["diffuse"])
        vis = gl["map"]
        self.assertLess(vis[:, : vis.shape[1] // 3].mean(), .3)          # app x < 0 is image left
        self.assertGreater(vis[:, -vis.shape[1] // 3:].mean(), .7)
        key, ambient = rp.key_and_ambient(gl["lit"], gl["shade"], rp.DEFAULT_KEY, gl["diffuse"])
        lit = np.array(ambient) + np.array(key) * rp.DEFAULT_KEY[1]
        self.assertAlmostEqual(float(lit @ rp.LUMA), 1.0, places=3)
        flat = np.full((H, W, 3), 150, np.uint8)
        gl = rp.ground_light(flat, fit, fit["camera"]["distance"])
        self.assertTrue(gl["diffuse"])
        self.assertTrue(np.all(gl["map"] == 1))
        key, ambient = rp.key_and_ambient(gl["lit"], gl["shade"], rp.DEFAULT_KEY, True)
        self.assertEqual((key, ambient), ([0, 0, 0], [1, 1, 1]))

    def test_light_intensities_are_neutral_normalised_and_capped(self):
        L = rp.DEFAULT_KEY
        albedo = np.array([.6, .45, .1])
        key, ambient = rp.key_and_ambient(albedo * 1.0, albedo * .3, L, False)
        self.assertEqual(len(set(key)), 1, "neutral key")
        self.assertEqual(len(set(ambient)), 1, "neutral ambient")
        self.assertAlmostEqual(ambient[0] + key[0] * L[1], 1.0, places=3)
        self.assertAlmostEqual(ambient[0], .3, places=3, msg="ambient = shaded / lit luminance ratio")
        # Very dark "shade" (dark albedo, not shade) is capped to a plausible sun : shade ratio.
        key, ambient = rp.key_and_ambient(albedo, albedo * .01, np.array([-.9, .19, -.39]), False)
        self.assertLessEqual(key[0] / ambient[0], rp.MAX_KEY_RATIO + 1e-3)
        tint = rp.ground_tint(np.array([.8, .8, .8]), np.array([.2, .25, .35]))
        self.assertGreater(tint[2], tint[0], "the diagnostic tint still reports bluer shade")

    def test_harmonise_is_neutral_for_matching_statistics(self):
        stats = {"mean": [.2, .18, .15], "logLumStd": .8, "saturation": .3}
        self.assertEqual(rp.harmonise(stats, stats), {"exposure": 1.0, "warmth": 0.0, "contrast": 1.0, "saturation": 1.0})
        warm_bg = {**stats, "mean": [.3, .18, .1]}
        self.assertGreater(rp.harmonise(stats, warm_bg)["warmth"], 0)
        self.assertGreater(rp.harmonise({**stats, "mean": [.02, .02, .02]}, stats)["exposure"], 1)


if __name__ == "__main__":
    unittest.main()
