"""Checks for tools/segment_sam2.py with a stubbed SAM 2 predictor (no torch, weights or GPU needed)."""
import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import segment_sam2 as seg  # noqa: E402
from prepare import probe  # noqa: E402

W, H, FPS, FRAMES = 160, 120, 24, 24


def box_at(index):
    """The synthetic object's box (x0, y0, x1, y1) in frame `index`: walks right, feet at y=100."""
    x0 = 20 + 3 * index
    return x0, 40, x0 + 30, 100


def write_clip(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), FPS, (W, H))
    for i in range(FRAMES):
        frame = np.full((H, W, 3), 128, np.uint8)
        x0, y0, x1, y1 = box_at(i)
        frame[y0:y1, x0:x1] = (30, 30, 220)  # red in BGR
        writer.write(frame)
    writer.release()


class StubPredictor:
    """SAM 2 video-predictor interface; 'segments' the red object by colour, frame by frame."""

    def __init__(self, drop=()):
        self.drop = set(drop)
        self.calls = []

    def init_state(self, video_path, offload_video_to_cpu=False, offload_state_to_cpu=False):
        names = sorted(Path(video_path).glob("*.jpg"), key=lambda p: int(p.stem))
        assert [int(p.stem) for p in names] == list(range(len(names))), "SAM 2 needs <index>.jpg frames"
        return {"frames": [cv2.imread(str(p)) for p in names]}

    def add_new_points_or_box(self, state, frame_idx, obj_id, points=None, labels=None, box=None):
        self.calls.append(("prompt", frame_idx, obj_id, None if box is None else list(box),
                           None if points is None else points.tolist(), None if labels is None else labels.tolist()))
        return frame_idx, [obj_id], None

    def propagate_in_video(self, state, start_frame_idx=None, reverse=False):
        self.calls.append(("propagate", start_frame_idx, reverse))
        n = len(state["frames"])
        order = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, n)
        for i in order:
            frame = state["frames"][i].astype(np.int16)
            red = (frame[..., 2] - frame[..., 1]) > 100
            if i in self.drop:
                red[:] = False
            logits = np.where(red, 10.0, -10.0).astype(np.float32)[None, None]  # (objects, 1, H, W)
            yield i, [seg.OBJECT_ID], logits


def args_for(tmp, **overrides):
    values = dict(object=tmp / "clip.webm", output=tmp / "out" / "mask.webm", box=[15, 35, 50, 70], point=None,
                  negative_point=None, prompt_frame=0, checkpoint=None, device="cpu", offload=False, feather=1.0,
                  jump=.35, sidecar=None, work_dir=None, resume=False)
    values.update(overrides)
    return argparse.Namespace(**values)


class PromptTests(unittest.TestCase):
    info = {"width": W, "height": H}

    def test_box_becomes_corner_form_and_points_get_labels(self):
        prompt = seg.build_prompt(self.info, points=[(30, 50)], negative=[(5, 5)], box=(10, 20, 30, 40))
        self.assertEqual(prompt["box"], [10, 20, 40, 60])
        np.testing.assert_array_equal(prompt["points"], [[30, 50], [5, 5]])
        np.testing.assert_array_equal(prompt["labels"], [1, 0])

    def test_rejects_missing_outside_and_negative_only_prompts(self):
        with self.assertRaises(ValueError):
            seg.build_prompt(self.info)
        with self.assertRaises(ValueError):
            seg.build_prompt(self.info, points=[(W, 10)])
        with self.assertRaises(ValueError):
            seg.build_prompt(self.info, box=(100, 10, 80, 20))
        with self.assertRaises(ValueError):
            seg.build_prompt(self.info, negative=[(5, 5)])

    def test_review_flags_empty_frames_and_area_jumps(self):
        result = seg.review([100, 104, 0, 100, 40, 41], jump=.35)
        self.assertEqual(result["emptyFrames"], [2])
        self.assertEqual(result["areaJumpFrames"], [2, 3, 4])

    def test_feather_keeps_interior_and_exterior_and_softens_edges(self):
        mask = np.zeros((40, 40), bool); mask[10:30, 10:30] = True
        alpha = seg.soften(mask, 1.0)
        self.assertEqual(alpha[20, 20], 255); self.assertEqual(alpha[0, 0], 0)
        self.assertTrue(0 < alpha[20, 10] < 255)
        np.testing.assert_array_equal(seg.soften(mask, 0), np.uint8(mask) * 255)


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        write_clip(self.tmp / "clip.webm")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_mask_matches_object_timing_and_tracks_the_object(self):
        args = args_for(self.tmp)
        report = seg.segment(args, predictor=StubPredictor())
        info = probe(args.output)
        self.assertEqual((info["width"], info["height"], info["frames"]), (W, H, FRAMES))
        self.assertAlmostEqual(info["fps"], FPS, places=2)
        cap = cv2.VideoCapture(str(args.output))
        for i in range(FRAMES):
            ok, frame = cap.read()
            self.assertTrue(ok)
            x0, y0, x1, y1 = box_at(i)
            self.assertGreater(frame[(y0 + y1) // 2, (x0 + x1) // 2, 0], 200, f"frame {i} centre")
            self.assertLess(frame[10, 5, 0], 30, f"frame {i} background")
        cap.release()
        sidecar = json.loads((self.tmp / "out" / "mask.json").read_text())
        self.assertEqual(sidecar["review"]["emptyFrames"], [])
        self.assertEqual(len(sidecar["maskArea"]), FRAMES)
        self.assertEqual(sidecar["prompt"]["box"], [15, 35, 65, 105])
        self.assertEqual(report["maskSha256"], sidecar["maskSha256"])

    def test_late_prompt_frame_tracks_forward_then_backward(self):
        stub = StubPredictor()
        seg.segment(args_for(self.tmp, prompt_frame=10, box=[45, 35, 50, 70]), predictor=stub)
        self.assertEqual([c for c in stub.calls if c[0] == "propagate"], [("propagate", 10, False), ("propagate", 10, True)])
        self.assertEqual(stub.calls[0][1], 10)

    def test_first_frame_prompt_runs_one_forward_pass(self):
        stub = StubPredictor()
        seg.segment(args_for(self.tmp), predictor=stub)
        self.assertEqual([c for c in stub.calls if c[0] == "propagate"], [("propagate", 0, False)])

    def test_empty_frames_are_listed_for_review(self):
        seg.segment(args_for(self.tmp), predictor=StubPredictor(drop={7}))
        sidecar = json.loads((self.tmp / "out" / "mask.json").read_text())
        self.assertEqual(sidecar["review"]["emptyFrames"], [7])
        self.assertIn(7, sidecar["review"]["areaJumpFrames"])
        self.assertIn(8, sidecar["review"]["areaJumpFrames"])

    def test_resume_skips_only_when_inputs_and_settings_match(self):
        seg.segment(args_for(self.tmp), predictor=StubPredictor())
        again = StubPredictor()
        seg.segment(args_for(self.tmp, resume=True), predictor=again)
        self.assertEqual(again.calls, [])
        changed = StubPredictor()
        seg.segment(args_for(self.tmp, resume=True, feather=0.0), predictor=changed)
        self.assertNotEqual(changed.calls, [])

    def test_invalid_inputs_fail_before_running_the_model(self):
        with self.assertRaises(ValueError):
            seg.segment(args_for(self.tmp, prompt_frame=FRAMES), predictor=StubPredictor())
        with self.assertRaises(ValueError):
            seg.segment(args_for(self.tmp, output=self.tmp / "mask.mp4"), predictor=StubPredictor())

    def test_prepare_accepts_the_mask_and_anchors_on_the_feet(self):
        args = args_for(self.tmp)
        seg.segment(args, predictor=StubPredictor())
        scene_dir = self.tmp / "scene"
        result = subprocess.run([sys.executable, str(ROOT / "tools" / "prepare.py"), "--method", "mask",
                                 "--mask", str(args.output), "--object", str(args.object), "--background", str(args.object),
                                 "--output", str(scene_dir), "--temporal", "0", "--anchor-smoothing", "0"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        scene = json.loads((scene_dir / "scene.json").read_text())
        anchors = scene["object"]["anchors"]
        self.assertEqual(len(anchors), FRAMES)
        for i in (0, FRAMES - 1):
            x0, _, x1, y1 = box_at(i)
            self.assertAlmostEqual(anchors[i][1], (x0 + x1) / 2 / W, delta=2 / W)
            self.assertAlmostEqual(anchors[i][2], y1 / H, delta=2 / H)


if __name__ == "__main__":
    unittest.main()
