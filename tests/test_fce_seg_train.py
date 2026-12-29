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
        """All suites have unique runs and only the four core comparisons repeat."""
        for suite, n in (("smoke", 1), ("core", 6), ("standard", 8), ("full", 16)):
            plan = build_plan(suite)
            self.assertEqual(len(plan), n)
            self.assertEqual(len({(x["experiment"], x["seed"]) for x in plan.values()}), n)
        self.assertEqual([t["seed"] for t in plan.values() if t["experiment"] == "E06"], [42, 123, 2026])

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
