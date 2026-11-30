"""Pure helpers and dry-run output of tools/slurm/submit.py (stdlib; no Slurm, OpenCV or GPU needed)."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "slurm"))
import submit  # noqa: E402
from clips import BACKGROUNDS, VALIDATION  # noqa: E402

INFO = {"frames": 60, "fps": 24.0, "width": 960, "height": 720}


class HelperTests(unittest.TestCase):
    def test_slurm_time_formats(self):
        self.assertEqual(submit.slurm_seconds("30"), 1800)
        self.assertEqual(submit.slurm_seconds("10:30"), 630)
        self.assertEqual(submit.slurm_seconds("2:00:00"), 7200)
        self.assertEqual(submit.slurm_seconds("1-12"), 129600)
        self.assertEqual(submit.slurm_seconds("2-00:30:00"), 174600)
        self.assertIsNone(submit.slurm_seconds("infinite"))

    def test_hms_rounds_up_to_the_minute(self):
        self.assertEqual(submit.hms(61), "00:02:00")
        self.assertEqual(submit.hms(3600), "01:00:00")

    def test_resources_floor_margin_and_partition_clamp(self):
        self.assertEqual(submit.resources(10, 1.2, None), (submit.MIN_TIME_S, 3, False))
        long = 10 * 3600
        self.assertEqual(submit.resources(long, 4, None)[0], submit.SETUP_S + submit.MARGIN * long)
        self.assertEqual(submit.resources(long, 4, 7200), (7200, 8, True))

    def test_segment_estimate_scales_with_frames_and_model(self):
        small, mem_small = submit.segment_estimate(INFO, "small", "cuda", False)
        large, _ = submit.segment_estimate(INFO, "large", "cuda", False)
        cpu, _ = submit.segment_estimate(INFO, "large", "cpu", False)
        double, mem_double = submit.segment_estimate(dict(INFO, frames=120), "small", "cuda", False)
        self.assertLess(small, large)
        self.assertLess(large, cpu)
        self.assertAlmostEqual(double, 2 * small)
        self.assertGreater(mem_double, mem_small)

    def test_env_for_validation_clip_prompts_from_the_manual_mask(self):
        a = submit.parse(["segment", "--clip", "dog", "--size", "small"])
        env = submit.segment_env(a, "dog")
        self.assertEqual(env["OBJECT"], VALIDATION["dog"]["object"])
        self.assertEqual(env["BOX_FROM_MASK"], VALIDATION["dog"]["reference"])
        self.assertEqual(env["CHECKPOINT"], "facebook/sam2.1-hiera-small")
        self.assertNotIn("PROMPT_ARGS", env)

    def test_env_for_own_clip_carries_the_prompt(self):
        a = submit.parse(["segment", "--object", "clips/me.webm", "--box", "10", "20", "30", "40",
                          "--point", "15", "25", "--negative-point", "1", "2"])
        env = submit.segment_env(a)
        self.assertEqual(env["PROMPT_ARGS"], "--box 10 20 30 40 --point 15 25 --negative-point 1 2")
        self.assertEqual(env["NAME"], "me")

    def test_argument_errors(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (["segment", "--object", "x.webm"],                       # no prompt
                         ["all", "--object", "x.webm", "--box", "1", "1", "5", "5"],  # own clip has no reference
                         ["segment", "--clip", "dog", "--object", "x.webm", "--point", "1", "1"]):
                with self.assertRaises(SystemExit):
                    submit.parse(argv)

    def test_partition_precedence(self):
        with mock.patch.dict(submit.os.environ, {}, clear=True):
            self.assertEqual(submit.target_partition([]), "ICF-Research")
            self.assertEqual(submit.target_partition(["--partition=a"]), "a")
            self.assertEqual(submit.target_partition(["-p", "b"]), "b")
            self.assertEqual(submit.target_partition(["-pc"]), "c")
        with mock.patch.dict(submit.os.environ, {"SBATCH_PARTITION": "env"}):
            self.assertEqual(submit.target_partition([]), "env")
            self.assertEqual(submit.target_partition(["--partition", "cli"]), "cli")

    def test_every_job_header_names_the_default_partition(self):
        for script in (ROOT / "tools" / "slurm").glob("*.sbatch"):
            self.assertIn(f"#SBATCH --partition={submit.PARTITION}\n", script.read_text(), script.name)

    def test_depth_estimate_scales_with_frames_size_and_backends(self):
        hd = {"frames": 900, "fps": 30.0, "width": 1920, "height": 1080}
        both, mem = submit.depth_estimate(hd, "l", "cuda", 10, 32, ["moge", "depthpro2"])
        rates = submit.DEPTH_RATES["gpu"]
        fits = ((11 + 32) * 2 + 10) * submit.DEPTH_RATES["fit_per_result"]
        self.assertAlmostEqual(both, 43 * (rates["moge"] + rates["l"]) + 10 * rates["l"] + fits)
        self.assertGreater(submit.depth_estimate(hd, "h", "cuda", 10, 32, ["moge", "depthpro2"])[0], both)
        self.assertGreater(submit.depth_estimate(hd, "l", "cpu", 10, 32, ["moge", "depthpro2"])[0], both)
        moge_only, _ = submit.depth_estimate(hd, "l", "cuda", 10, 32, ["moge"])
        self.assertAlmostEqual(moge_only, 43 * rates["moge"] + 43 * submit.DEPTH_RATES["fit_per_result"])
        self.assertLess(submit.depth_estimate(hd, "l", "cuda", 10, 0, ["moge"])[1], mem, "memory grows with the window")
        half = dict(hd, width=960, height=540)
        self.assertLess(submit.depth_estimate(half, "l", "cuda", 10, 32, ["moge", "depthpro2"])[0], both)

    def test_depth_targets_and_env(self):
        a = submit.parse(["depth"])
        self.assertEqual([t[0] for t in submit.depth_targets(a)], list(BACKGROUNDS))
        a = submit.parse(["depth", "--bg", "virat-040002", "--depthpro2-size", "h", "--frames", "4"])
        (name, video, homography), = submit.depth_targets(a)
        env = submit.depth_env(a, name, video, homography)
        self.assertEqual(env["BACKGROUND"], BACKGROUNDS["virat-040002"]["video"])
        self.assertEqual(env["HOMOGRAPHY"], BACKGROUNDS["virat-040002"]["homography"])
        self.assertEqual((env["DEPTHPRO2_SIZE"], env["FRAMES"], env["BACKENDS"]), ("h", "4", "moge depthpro2"))
        a = submit.parse(["depth", "--background", "scenes/inputs/own.mp4", "--backends", "depthpro2"])
        (name, video, homography), = submit.depth_targets(a)
        env = submit.depth_env(a, name, video, homography)
        self.assertEqual((name, env["BACKENDS"]), ("own", "depthpro2"))
        self.assertNotIn("HOMOGRAPHY", env)
        a = submit.parse(["depth", "--bg", "autumn-park"])
        self.assertNotIn("HOMOGRAPHY", submit.depth_env(a, *submit.depth_targets(a)[0]))

    def test_depth_argument_errors(self):
        for argv in (["segment", "--clip", "dog", "--bg", "autumn-park"],
                     ["depth", "--bg", "autumn-park", "--background", "x.mp4"],
                     ["depth", "--homography", "h.txt"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                submit.parse(argv)

    def test_sbatch_args_after_double_dash(self):
        a = submit.parse(["validate", "--", "--partition=gpu", "--qos=short"])
        self.assertEqual(a.sbatch_args, ["--partition=gpu", "--qos=short"])


class DryRunTests(unittest.TestCase):
    def run_dry(self, argv):
        out = io.StringIO()
        with mock.patch.object(submit, "clip_info", return_value=INFO), \
                mock.patch.object(submit, "partition_limit_s", return_value=None), \
                mock.patch.object(submit.subprocess, "run", side_effect=AssertionError("dry run must not submit")), \
                contextlib.redirect_stdout(out):
            submit.main(argv)
        return out.getvalue()

    def test_all_chains_validate_after_every_segment_job(self):
        text = self.run_dry(["all", "--dry-run"])
        lines = [ln for ln in text.splitlines() if "sbatch --parsable" in ln]
        self.assertEqual(len(lines), len(VALIDATION) + 1)
        self.assertTrue(all("--gres=gpu:1" in ln and "segment.sbatch" in ln for ln in lines[:-1]))
        self.assertIn("validate.sbatch", lines[-1])
        self.assertNotIn("--gres", lines[-1])
        deps = ":".join(f"<segment {name} (large)>" for name in VALIDATION)
        self.assertIn(f"--dependency=afterok:{deps}", lines[-1].replace("'", ""))
        self.assertIn("nothing submitted", text)

    def test_depth_submits_one_gpu_job_per_background(self):
        with mock.patch.object(submit, "require_input"):
            text = self.run_dry(["depth", "--dry-run"])
        lines = [ln for ln in text.splitlines() if "sbatch --parsable" in ln]
        self.assertEqual(len(lines), len(BACKGROUNDS))
        self.assertTrue(all("--gres=gpu:1" in ln and "depth.sbatch" in ln for ln in lines))
        self.assertEqual(sum("HOMOGRAPHY=" in ln for ln in lines),
                         sum(1 for b in BACKGROUNDS.values() if b["homography"]))
        with mock.patch.object(submit, "require_input"):
            text = self.run_dry(["depth", "--bg", "autumn-park", "--device", "cpu", "--dry-run"])
        line = next(ln for ln in text.splitlines() if "sbatch --parsable" in ln)
        self.assertNotIn("--gres", line)

    def test_cpu_segment_requests_no_gpu(self):
        text = self.run_dry(["segment", "--clip", "dog", "--device", "cpu", "--dry-run", "--", "--partition=p"])
        line = next(ln for ln in text.splitlines() if "sbatch --parsable" in ln)
        self.assertNotIn("--gres", line)
        self.assertIn("--partition=p", line)
        self.assertIn("DEVICE=cpu", line)

    def test_scene_chains_light_after_calibrate_and_assemble_after_segment_and_light(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(submit, "ROOT", Path(tmp)), \
                mock.patch.object(submit, "require_input"):
            text = self.run_dry(["scene", "--object", "scenes/inputs/fg.mp4", "--background", "scenes/inputs/bg.mp4",
                                 "--box", "1", "2", "3", "4", "--height", "0.6", "--name", "my-dog", "--dry-run"])
            args = (Path(tmp) / "artifacts/cluster/scenes/my-dog/args.txt").read_text().splitlines()
        lines = [ln for ln in text.splitlines() if "sbatch --parsable" in ln]
        self.assertEqual(len(lines), 4)
        self.assertTrue(all("--gres=gpu:1" in ln for ln in lines))
        scene_lines = [ln for ln in lines if "scene.sbatch" in ln]
        self.assertEqual([ln.split("STAGE=")[1].split()[0] for ln in scene_lines], ["segment", "calibrate", "assemble"])
        light = next(ln for ln in lines if "light.sbatch" in ln)
        self.assertIn("SCENE=my-dog", light)
        self.assertIn("--dependency=afterok:<scene my-dog: calibrate>", light.replace("'", ""))
        self.assertIn("--dependency=afterok:<scene my-dog: segment>:<scene my-dog: light>", scene_lines[2].replace("'", ""))
        self.assertEqual(args[args.index("--light-models") + 1], "require")
        self.assertIn("build_scene.py install artifacts/cluster/scenes/my-dog/bundle/my-dog", text)
        self.assertEqual(args[args.index("--box") + 1:args.index("--box") + 5], ["1", "2", "3", "4"])
        self.assertEqual(args[args.index("--work") + 1], "artifacts/cluster/scenes/my-dog")
        self.assertEqual(args[args.index("--height") + 1], "0.6")

    def test_scene_prompt_from_a_mask(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(submit, "ROOT", Path(tmp)), \
                mock.patch.object(submit, "require_input"):
            self.run_dry(["scene", "--object", "web/assets/examples/media/camel-object.webm", "--background", "bg.mp4",
                          "--box-from-mask", "web/assets/examples/media/camel-mask.webm", "--height", "1.65",
                          "--name", "camel-park", "--dry-run"])
            args = (Path(tmp) / "artifacts/cluster/scenes/camel-park/args.txt").read_text().splitlines()
        self.assertEqual(args[args.index("--box-from-mask") + 1], "web/assets/examples/media/camel-mask.webm")
        self.assertNotIn("--box", args)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            submit.parse(["segment", "--object", "o.mp4", "--box-from-mask", "m.webm"])

    def test_default_scene_id_is_sanitised(self):
        self.assertEqual(submit.scene_id("Dog Walk.v2"), "dog-walk-v2")
        self.assertEqual(submit.scene_id("VIRAT_S_0001"), "virat-s-0001")
        with self.assertRaises(SystemExit):
            submit.scene_id("...")

    def test_scene_argument_errors(self):
        base = ["scene", "--object", "o.mp4", "--background", "b.mp4", "--box", "1", "2", "3", "4"]
        for argv in (base, base + ["--height", "1", "--name", "Bad Name"], ["scene", "--object", "o.mp4", "--height", "1"],
                     base + ["--height", "1", "--geometry-stride", "0"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                submit.parse(argv)
        self.assertEqual(submit.parse(base + ["--height", "1"]).job, "scene")

    def test_scene_size_and_frames_follow_build_scene(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import build_scene
        info = {"frames": 300, "fps": 30.0, "width": 3840, "height": 2160}
        w, h, _ = build_scene.normalised_size(3840, 2160, submit.SCENE_MAX_SHORT)
        self.assertEqual((submit.scene_size(info)["width"], submit.scene_size(info)["height"]), (w, h))
        a = submit.parse(["scene", "--object", "o", "--background", "b", "--box", "1", "2", "3", "4", "--height", "1",
                          "--object-start", "2", "--object-duration", "3"])
        self.assertEqual(submit.scene_frames(a, info), 90)


if __name__ == "__main__":
    unittest.main()
