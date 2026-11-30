"""tools/build_scene.py: prompt scaling, output size, and an end-to-end assemble + install on bundled clips
(the SAM 2 and Depth Pro 2 outputs are stood in for by the DAVIS mask and a synthetic ground plane)."""
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import build_scene as bs  # noqa: E402
import calibrate_background as cb  # noqa: E402
from test_calibrate import plane_depth, synthetic_camera  # noqa: E402

MEDIA = ROOT / "web" / "assets" / "examples" / "media"


class Helpers(unittest.TestCase):
    def test_normalised_size_is_even_and_never_upscales(self):
        self.assertEqual(bs.normalised_size(3840, 2160, 1080), (1920, 1080, 0.5))
        self.assertEqual(bs.normalised_size(960, 720, 1080)[:2], (960, 720))
        w, h, s = bs.normalised_size(1081, 1921, 1080)
        self.assertEqual((w % 2, h % 2), (0, 0))
        self.assertLessEqual(min(w, h), 1080)

    def test_prompts_scale_from_source_pixels(self):
        a = bs.parse(["segment", "--id", "x", "--object", "o.mp4", "--box", "100", "200", "300", "400",
                      "--point", "10", "20", "--negative-point", "4", "6"])
        self.assertEqual(bs.scale_prompts(a, .5), ["--box", "50.00", "100.00", "150.00", "200.00",
                                                   "--point", "5.00", "10.00", "--negative-point", "2.00", "3.00"])

    def test_parse_requires_prompt_inputs_and_a_safe_id(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            bs.parse(["all", "--id", "x", "--object", "o.mp4", "--background", "b.mp4"])          # no prompt
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            bs.parse(["calibrate", "--id", "../evil", "--background", "b.mp4"])
        self.assertEqual(bs.parse(["calibrate", "--id", "ok-1", "--background", "b.mp4"]).depth_backend, "depthpro2")


class Ingest(unittest.TestCase):
    def test_segment_normalises_the_video_and_scales_the_prompt(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        calls, real_run = [], bs.run
        fake = lambda cmd: calls.append(cmd) if "segment_sam2.py" in str(cmd[1]) else real_run(cmd)  # noqa: E731
        with mock.patch.object(bs, "run", side_effect=fake):
            bs.main(["segment", "--id", "dog", "--work", str(tmp), "--object", str(MEDIA / "dog-object.webm"),
                     "--max-short", "360", "--box", "100", "200", "300", "400", "--device", "cpu"])
        info = bs.probe(tmp / "ingest" / "object.webm")
        self.assertEqual((info["width"], info["height"]), (480, 360))
        self.assertEqual(info["frames"], 60)
        self.assertEqual(info["fps"], 24.0)
        sam2 = [str(c) for c in calls[0]]
        self.assertEqual(sam2[sam2.index("--box") + 1:sam2.index("--box") + 5], ["50.00", "100.00", "150.00", "200.00"])
        mtime = (tmp / "ingest" / "object.webm").stat().st_mtime_ns
        with mock.patch.object(bs, "run", side_effect=fake):
            bs.main(["segment", "--id", "dog", "--work", str(tmp), "--object", str(MEDIA / "dog-object.webm"),
                     "--max-short", "360", "--box", "100", "200", "300", "400", "--device", "cpu"])
        self.assertEqual((tmp / "ingest" / "object.webm").stat().st_mtime_ns, mtime, "unchanged inputs are not re-encoded")


    def test_segment_prompts_from_a_reference_mask(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        calls, real_run = [], bs.run
        fake = lambda cmd: calls.append(cmd) if "segment_sam2.py" in str(cmd[1]) else real_run(cmd)  # noqa: E731
        with mock.patch.object(bs, "run", side_effect=fake):
            bs.main(["segment", "--id", "dog", "--work", str(tmp / "w"),
                     "--object", str(MEDIA / "dog-object.webm"), "--box-from-mask", str(MEDIA / "dog-mask.webm"), "--device", "cpu"])
        import compare_masks
        box = [float(v) for v in compare_masks.reference_box(MEDIA / "dog-mask.webm", 0)]
        sam2 = [str(c) for c in calls[0]]
        i = sam2.index("--box")
        self.assertEqual([float(v) for v in sam2[i + 1:i + 5]], [round(v, 2) for v in box])
        self.assertIn(str(tmp / "w" / "segment" / "mask.webm"), sam2)


class Assemble(unittest.TestCase):
    """prepare.py + calibration on bundled clips, with a seeded calibration cache instead of Depth Pro 2."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.local, self.cache = self.tmp / "local-scenes", self.tmp / "calibration"
        patches = [mock.patch.object(cb, "LOCAL", self.local), mock.patch.object(cb, "CACHE", self.cache),
                   mock.patch.object(cb, "ROOT", self.tmp)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.work = self.tmp / "work"
        (self.work / "ingest").mkdir(parents=True)
        (self.work / "segment").mkdir()
        shutil.copy2(MEDIA / "dog-object.webm", self.work / "ingest" / "object.webm")
        shutil.copy2(MEDIA / "dog-mask.webm", self.work / "segment" / "mask.webm")
        background = MEDIA / "elephant-background.webm"
        info = cb.video_info(background)
        W, H = info["width"], info["height"]
        focal = H / (2 * math.tan(math.radians(50) / 2))
        n_up, d = synthetic_camera(1.6, 8.0, 0.0)
        geometry = cb.depthpro2_geometry(plane_depth(n_up, d, focal, W, H, sky_rows=H // 3), focal)
        seeded = self.cache / "my-dog"
        seeded.mkdir(parents=True)
        np.savez_compressed(seeded / "depthpro2-l.npz", **geometry)
        cap = cv2.VideoCapture(str(background))
        ok, frame = cap.read()
        cap.release()
        cv2.imwrite(str(seeded / "median.png"), frame)
        self.argv = ["assemble", "--id", "my-dog", "--work", str(self.work), "--background", str(background),
                     "--height", "0.6", "--title", "My dog", "--no-relight", "--device", "cpu"]

    def test_assemble_builds_a_self_contained_bundle_and_install_catalogs_it(self):
        bs.main(self.argv)
        bundle = self.work / "bundle" / "my-dog"
        scene = json.loads((bundle / "scene.json").read_text())
        self.assertEqual(scene["media"]["object"], "object.webm")
        self.assertEqual(scene["media"]["mask"], "mask.webm")
        for name in ("background.webm", "object.webm", "mask.webm", "poster.jpg", "catalog-entry.json"):
            self.assertTrue((bundle / name).is_file(), name)
        self.assertEqual(scene["extraction"], "mask")
        self.assertEqual(scene["object"]["height"], 0.6)
        self.assertTrue(scene["playback"]["loop"])
        self.assertAlmostEqual(scene["playback"]["duration"], 2.5, places=2)
        self.assertGreater(len(scene["object"]["anchors"]), 50, "prepare.py anchor track carried through")
        self.assertAlmostEqual(scene["camera"]["height"], 1.6, delta=0.01)
        self.assertEqual(scene["preparation"]["calibration"]["depthBackend"], "depthpro2")
        self.assertFalse(self.local.exists(), "a bundle built elsewhere does not touch the local catalog")

        bs.main(["install", str(bundle)])
        catalog = json.loads((self.local / "catalog.json").read_text())
        self.assertEqual([e["id"] for e in catalog["examples"]], ["my-dog"])
        self.assertTrue((self.local / "my-dog" / "scene.json").is_file())
        self.assertFalse((self.local / "my-dog" / "catalog-entry.json").exists())

    def test_assemble_with_relighting_adds_geometry_light_and_harmonisation(self):
        def fake_model(rgb):
            h, w = rgb.shape[:2]
            ys, xs = np.mgrid[0:h, 0:w]
            bump = np.exp(-(((xs - w / 2) / (w / 4)) ** 2 + ((ys - h / 2) / (h / 4)) ** 2))
            return {"depth": (5.0 - 0.5 * bump).astype(np.float32), "focallength_px": np.float64(w)}

        argv = [x for x in self.argv if x != "--no-relight"] + ["--geometry-stride", "4"]
        with mock.patch.object(cb, "load_depthpro2", return_value=(fake_model, None)):
            bs.main(argv)
        bundle = self.work / "bundle" / "my-dog"
        scene = json.loads((bundle / "scene.json").read_text())
        self.assertEqual(scene["media"]["geometry"], "geometry.webm")
        self.assertEqual(scene["media"]["groundLight"], "ground-light.png")
        geo, obj = bs.probe(bundle / "geometry.webm"), bs.probe(bundle / "object.webm")
        self.assertEqual(geo, obj, "geometry matches the object's size, fps and frame count")
        lighting = scene["lighting"]
        self.assertEqual(set(lighting["key"]), {"direction", "color"})
        self.assertAlmostEqual(float(np.linalg.norm(lighting["key"]["direction"])), 1, places=3)
        self.assertEqual(len(lighting["source"]["sh"]), 4)
        self.assertGreater(lighting["geometry"]["depthRange"], 0)
        self.assertEqual(scene["shadow"]["mode"], "volume")
        self.assertEqual(scene["shadow"]["directionSource"], "estimated")
        self.assertGreaterEqual(abs(scene["shadow"]["direction"][1]), 0.05)
        self.assertLessEqual({"exposure", "warmth", "contrast", "saturation"}, set(scene["appearance"]))
        for name in ("ground-light.png", "relight-report.json", "relight-preview.jpg"):
            self.assertTrue((bundle / name).is_file(), name)

    def test_learned_light_overcast_gives_ambient_light_and_no_cast_shadow(self):
        import scene_light
        from test_scene_light import synthetic_envmap
        seeded = self.cache / "my-dog"
        frame = cb.GroundFrame.from_plane(*synthetic_camera(1.6, 8.0, 0.0))
        np.save(seeded / "envmap.npy", synthetic_envmap(frame, zenith_boost=.5))          # overcast: no sun peak
        (seeded / "sky.json").write_text(json.dumps({"sun": .1, "overcast": .9}))

        def fake_model(rgb):
            h, w = rgb.shape[:2]
            return {"depth": np.full((h, w), 5.0, np.float32), "focallength_px": np.float64(w)}

        argv = [x for x in self.argv if x != "--no-relight"] + ["--geometry-stride", "8", "--light-models", "require"]
        with mock.patch.object(cb, "load_depthpro2", return_value=(fake_model, None)):
            bs.main(argv)
        scene = json.loads((self.work / "bundle" / "my-dog" / "scene.json").read_text())
        self.assertEqual(scene["lighting"]["key"]["color"], [0.0, 0.0, 0.0])
        self.assertEqual(scene["lighting"]["ambient"], [1.0, 1.0, 1.0])
        report = scene["preparation"]["lighting"]
        self.assertEqual(report["light"]["source"], "diffusionlight")
        self.assertTrue(report["ground"]["diffuse"])
        self.assertEqual(report["ground"]["measure"], "frame luminance")          # no shading.npy seeded

    def test_require_fails_without_a_light_map(self):
        argv = [x for x in self.argv if x != "--no-relight"] + ["--light-models", "require"]
        fake = lambda rgb: {"depth": np.full(rgb.shape[:2], 5.0, np.float32), "focallength_px": np.float64(rgb.shape[1])}  # noqa: E731
        with mock.patch.object(cb, "load_depthpro2", return_value=(fake, None)), self.assertRaisesRegex(SystemExit, "DiffusionLight"):
            bs.main(argv + ["--geometry-stride", "8"])

    def test_calibration_cache_recomputes_for_a_different_background(self):
        (self.cache / "my-dog" / "source.json").write_text(json.dumps({"background": "other.mp4", "bytes": 1, "samples": 31}))
        with mock.patch.object(cb, "run_depthpro2", side_effect=RuntimeError("recomputed")):
            with self.assertRaisesRegex(RuntimeError, "recomputed"):
                bs.main(["calibrate", "--id", "my-dog", "--background", str(MEDIA / "elephant-background.webm"), "--device", "cpu"])


if __name__ == "__main__":
    unittest.main()
