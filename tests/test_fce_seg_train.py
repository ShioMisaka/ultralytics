# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Offline checks for the FCE segmentation queue. Run directly with the fork's Python."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fce_seg.prepare_dataset import _assignments
from scripts.fce_seg.train import _queue, build_plan
from scripts.fce_seg.worker import MASK_KEY, check_batch, find_resume


class QueueTests(unittest.TestCase):
    """Test frozen task selection and training safeguards."""

    def test_plan(self):
        """New and legacy suites keep exact counts, unique task names, and explicit loss assignments."""
        for suite, n in (("smoke", 1), ("core", 6), ("standard", 11), ("full", 33), ("fce26", 15), ("all", 48)):
            plan = build_plan(suite)
            self.assertEqual(len(plan), n)
            self.assertEqual(len({(x["experiment"], x["seed"]) for x in plan.values()}), n)
        all_plan = build_plan("all")
        self.assertEqual({t["experiment"] for t in all_plan.values()}, {f"E{i:02d}" for i in range(1, 17)})
        self.assertEqual(
            {t["source"] for t in all_plan.values()},
            {"yolo11m-seg.pt", "yolo11s-seg.pt", "yolo26m-seg.pt", "yolo26s-seg.pt"},
        )
        for i in range(1, 17):
            self.assertEqual([t["seed"] for t in all_plan.values() if t["experiment"] == f"E{i:02d}"], [42, 123, 2026])
        full = build_plan("full")
        for i in range(1, 12):
            self.assertEqual([t["seed"] for t in full.values() if t["experiment"] == f"E{i:02d}"], [42, 123, 2026])
        for name in ("E09_yolo26m_seg_none_seed42", "E10_yolo26m_seg_all_seed123", "E11_yolo26s_seg_all_seed2026"):
            self.assertEqual(full[name]["source"], name.split("_")[1] + "-seg.pt")
            self.assertEqual(full[name]["iou_type"], "CIoU")
        fce26 = build_plan("fce26")
        self.assertEqual({t["experiment"] for t in fce26.values()}, {"E12", "E13", "E14", "E15", "E16"})
        self.assertEqual({t["source"] for t in fce26.values()}, {"yolo26m-seg.pt", "yolo26s-seg.pt"})
        expected = {
            "E12": ("yolo26m-fce-seg.yaml", "none", "WIoU", "yolo26m-seg.pt"),
            "E13": ("yolo26m-fce-seg.yaml", "all", "WIoU", "yolo26m-seg.pt"),
            "E14": ("yolo26s-fce-seg.yaml", "all", "WIoU", "yolo26s-seg.pt"),
            "E15": ("yolo26m-fce-seg.yaml", "all", "CIoU", "yolo26m-seg.pt"),
            "E16": ("yolo26m-seg.yaml", "all", "WIoU", "yolo26m-seg.pt"),
        }
        for code, (model, stage, iou, source) in expected.items():
            matched = [t for t in fce26.values() if t["experiment"] == code]
            self.assertEqual([t["seed"] for t in matched], [42, 123, 2026])
            for t in matched:
                self.assertEqual(
                    (t["model"], t["fce_augment"], t["iou_type"], t["source"]), (model, stage, iou, source)
                )

    def test_preflight_both_families(self):
        """Check suite-specific preflight probes block the queue on failure and never run empty."""
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.fce_seg.train._launch") as launch:
            run = Path(tmp)
            (run / "_work").mkdir()
            (run / "_work/data.yaml").touch()
            state = {"tasks": build_plan("full")}
            launch.side_effect = [None, OSError("preflight OOM")]
            with self.assertRaisesRegex(OSError, "preflight OOM"):
                _queue(run, {"suite": "full", "train": {}, "test": True}, state)
            self.assertEqual([c.args[1][:3] for c in launch.call_args_list], ["E06", "E10"])
            self.assertFalse(state.get("smoke_passed"))

            launch.reset_mock(side_effect=True)
            launch.side_effect = [None, None, OSError("E16 preflight failed")]
            state26 = {"tasks": build_plan("fce26")}
            with self.assertRaisesRegex(OSError, "E16 preflight failed"):
                _queue(run, {"suite": "fce26", "train": {}, "test": True}, state26)
            self.assertEqual([c.args[1][:3] for c in launch.call_args_list], ["E13", "E14", "E16"])
            self.assertFalse(state26.get("smoke_passed"))

            launch.reset_mock(side_effect=True)
            launch.side_effect = [None, None, None, None, OSError("all preflight failed")]
            state_all = {"tasks": build_plan("all")}
            with self.assertRaisesRegex(OSError, "all preflight failed"):
                _queue(run, {"suite": "all", "train": {}, "test": True}, state_all)
            self.assertEqual([c.args[1][:3] for c in launch.call_args_list], ["E06", "E10", "E13", "E14", "E16"])
            self.assertFalse(state_all.get("smoke_passed"))

            launch.reset_mock(side_effect=True)
            with self.assertRaisesRegex(ValueError, "No preflight probes"):
                _queue(run, {"suite": "fce26", "train": {}, "test": True}, {"tasks": build_plan("core")})
            launch.assert_not_called()

    def test_grouping(self):
        """Do not split matching frames, near duplicates, or the unpaired square's trajectory."""
        rows = {s: (g, split) for s, _, g, split in _assignments()}
        self.assertEqual(len(rows), 133)
        self.assertNotIn("square_0013", rows)
        for stem, group in rows.items():
            label, index = stem.split("_")
            step = 35 if label == "circle" else 32
            if int(index) <= step:
                self.assertEqual(group, rows[f"{label}_{int(index) + step:04d}"])
        self.assertEqual(rows["square_0045"], rows["square_0044"])
        self.assertEqual(rows["square_0032"], rows["square_0006"])

    def test_retry_validation_only(self):
        """A failed validation does not block other tasks or require another train on resume."""
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.fce_seg.train._launch") as launch:
            run = Path(tmp)
            state = {"tasks": {"a": {"status": "PENDING"}, "b": {"status": "PENDING"}}, "smoke_passed": True}
            config = {"suite": "full", "test": True}
            launch.side_effect = [None, ValueError("invalid metrics"), None, None, None]
            _queue(run, config, state)
            self.assertEqual([t["status"] for t in state["tasks"].values()], ["FAILED", "COMPLETED"])
            launch.reset_mock(side_effect=True)
            _queue(run, config, state)
            self.assertEqual([call.args[1:] for call in launch.call_args_list], [("a", "val"), ("a", "test")])
            self.assertEqual(state["tasks"]["a"]["status"], "COMPLETED")

    def test_batch_change(self):
        """An implicit OOM retry must not silently change the experiment."""
        trainer = SimpleNamespace(batch_size=8, train_loader=SimpleNamespace(batch_size=8))
        check_batch(trainer, 8)
        trainer.batch_size = 4
        with self.assertRaises(RuntimeError):
            check_batch(trainer, 8)

    def test_resume(self):
        """Skip partial, stripped and final checkpoints."""
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.assertIsNone(find_resume(d, 4))
            (d / "last.pt").write_bytes(b"interrupted")
            torch.save({"epoch": 0, "optimizer": None}, d / "epoch0.pt")
            torch.save({"epoch": 1, "optimizer": {"state": {}}, "ema": True}, d / "epoch1.pt")
            self.assertEqual(find_resume(d, 4), (d / "epoch1.pt", 2))
            self.assertIsNone(find_resume(d, 2))
            self.assertEqual(MASK_KEY, "metrics/mAP50-95(M)")


if __name__ == "__main__":
    unittest.main()
