# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Offline evaluation tests; run directly with python -B tests/test_fce_evaluate.py."""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fce_seg import evaluate as ev


def _csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class EvaluateTests(unittest.TestCase):
    """Cover geometry, matching, deterministic corruptions, and local YOLO orchestration."""

    def test_geometry_and_matching(self):
        """Check hole filling, two-pixel tolerance, class matching, and scoring denominators."""
        import torch

        from ultralytics.engine.results import Boxes

        gt = np.zeros((64, 64), np.uint8)
        gt[16:48, 16:48] = 1
        hole = gt.copy()
        hole[22:30, 22:30] = 0
        # A hole is ignored, but an external island is not.
        hole[6:8, 6:8] = 1
        self.assertEqual(int(ev._exterior(hole).sum()), int(gt.sum()) + 4)
        x2 = np.roll(gt, 2, axis=1)
        x3 = np.roll(gt, 3, axis=1)
        self.assertEqual(ev._boundary_f1(x2, gt), 1.0)
        self.assertLess(ev._boundary_f1(x3, gt), 1.0)
        self.assertAlmostEqual(ev._boundary_f1(x3, gt), ev._boundary_f1(gt, x3))

        boxes = torch.tensor([[0, 0, 1, 1, 0.99, 0], [0, 0, 1, 1, 0.90, 1], [0, 0, 1, 1, 0.70, 1]])
        detections = SimpleNamespace(
            boxes=Boxes(boxes, gt.shape), masks=SimpleNamespace(data=torch.as_tensor(np.stack([gt, x3, x2])))
        )
        matched = ev._score(detections, gt, 1)
        self.assertEqual((matched["matched"], matched["n_false_positives"]), (1, 2))
        self.assertAlmostEqual(matched["match_conf"], 0.70)
        self.assertAlmostEqual(matched["mask_iou"], 30 / 34)
        self.assertAlmostEqual(matched["dice"], 30 / 32)
        self.assertEqual(matched["boundary_f1"], 1.0)

        wrong_class = ev._score(detections, gt, 2)
        self.assertEqual((wrong_class["missed"], wrong_class["n_false_positives"]), (1, 3))
        detections.masks.data[1:] = torch.as_tensor(np.roll(gt, 24, axis=1))
        bad_mask = ev._score(detections, gt, 1)
        self.assertEqual(bad_mask["missed"], 1)
        self.assertGreater(bad_mask["best_same_class_iou"], 0)
        self.assertEqual(bad_mask["mask_iou"], 0)

        missing = ev._score(SimpleNamespace(boxes=[], masks=None), gt, 1)
        summary = ev._summarize([matched, missing])
        self.assertEqual(summary["recall"], 0.5)
        self.assertAlmostEqual(summary["mask_iou"], 15 / 34)
        self.assertAlmostEqual(summary["mask_iou_matched"], 30 / 34)
        self.assertEqual((summary["n_predictions"], summary["n_missed"], summary["n_images_with_fp"]), (3, 1, 1))
        all_missed = ev._summarize([missing])
        self.assertEqual((all_missed["recall"], all_missed["mask_iou"], all_missed["miss_rate"]), (0, 0, 1))
        self.assertIsNone(all_missed["precision"])
        self.assertIsNone(all_missed["boundary_f1_matched"])

    def test_corruption_reproducibility_and_fallbacks(self):
        """Verify identical seeded pixels and metadata, fallbacks, and unmodified inputs."""
        image = np.full((160, 192, 3), 110, np.uint8)
        original = image.copy()
        box = np.array([[40, 40, 100, 120]], dtype=np.float32)
        state = np.random.get_state()
        seeds = set()
        for scenario in reversed(ev.SCENARIOS):
            a, a_seed, a_spec = ev._degrade(image, box, "example", scenario)
            b, b_seed, b_spec = ev._degrade(image, box, "example", scenario)
            np.testing.assert_array_equal(a, b)
            self.assertEqual((a_seed, a_spec), (b_seed, b_spec))
            self.assertFalse(np.array_equal(a, original))
            self.assertNotEqual(a_seed, ev._degrade(image, box, "another", scenario)[1])
            seeds.add(a_seed)
        self.assertEqual(len(seeds), len(ev.SCENARIOS))
        np.testing.assert_array_equal(image, original)
        restored = np.random.get_state()
        np.testing.assert_array_equal(restored[1], state[1])
        self.assertEqual(restored[2:], state[2:])
        small = np.array([[40, 40, 55, 58]], dtype=np.float32)
        bars = ev._degrade(image, small, "example", "bars")[2]
        self.assertEqual((bars["applied"], len(bars["artifacts"])), ("lines", 3))
        self.assertEqual(ev._degrade(np.full_like(image, 10), box, "example", "dark")[2]["applied"], "dim")

    def test_offline_local_segment_checkpoint_all_missed(self):
        """Exercise real local validation and prediction, including the all-missed reports."""
        import torch

        from ultralytics import YOLO

        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            config = root / "tiny-seg.yaml"
            config.write_text(
                "nc: 2\nbackbone:\n  - [-1, 1, Conv, [8, 3, 2]]\n  - [-1, 1, Conv, [8, 3, 2]]\n"
                "  - [-1, 1, Conv, [8, 3, 2]]\nhead:\n  - [[-1], 1, Segment, [nc, 4, 8]]\n",
                encoding="utf-8",
            )
            model = YOLO(str(config), task="segment")
            network = cast(Any, model.model)
            network.names = {0: "circle", 1: "square"}
            with torch.no_grad():
                for classifier in network.model[-1].cv3:
                    classifier[-1].weight.zero_()
                    classifier[-1].bias.fill_(-100)
            weights = root / "local.pt"
            model.save(weights)
            dataset = root / "dataset"
            for part in ("images", "labels"):
                for split in ("val", "test"):
                    (dataset / part / split).mkdir(parents=True)
            manifest = dataset / "manifest.csv"
            manifest.write_text(
                "stem,split,short_side,class_id\nb,test,250,1\na,test,129,0\nz,val,130,0\n", encoding="utf-8"
            )
            data = dataset / "data.yaml"
            data.write_text(
                "train: images/train\nval: images/val\ntest: images/test\nnames: [circle, square]\n"
                "download: raise RuntimeError('must never run')\n",
                encoding="utf-8",
            )
            for i, stem in enumerate(("a", "b")):
                img = np.full((64, 80, 3), 110, np.uint8)
                jpeg = dataset / "images" / "test" / f"{stem}.jpg"
                self.assertTrue(cv2.imwrite(str(jpeg), img))
                (dataset / "labels" / "test" / f"{stem}.txt").write_text(
                    f"{i} 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n", encoding="utf-8"
                )
            for part, suffix in (("images", ".jpg"), ("labels", ".txt")):
                (dataset / part / "val" / f"z{suffix}").write_bytes(
                    (dataset / part / "test" / f"a{suffix}").read_bytes()
                )
            # The validator must not read, refresh, or erase a source .npy cache or create a label cache.
            (dataset / "images" / "test" / "a.npy").write_bytes(b"not a numpy array")
            original = {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()}
            out = root / "run" / "test"
            with patch.object(ev, "WARMUP", 1), patch.object(ev, "REPEATS", 2):
                metrics = ev.evaluate(weights, data, manifest, out, "test", 64, "cpu", 2)
            self.assertEqual(metrics, json.loads((out / "metrics.json").read_text(encoding="utf-8")))
            self.assertEqual(
                (metrics["n_images"], metrics["n_missed"], metrics["mask_map50"], metrics["mask_map"]), (2, 2, 0, 0)
            )
            self.assertIsNone(metrics["mask_iou_matched"])
            self.assertGreater(metrics["params"], 0)
            self.assertGreater(metrics["inference_ms"], 0)
            classes = _csv(out / "per_class.csv")
            self.assertEqual(
                [(r["class_id"], r["n_images"], float(r["mask_map"])) for r in classes], [("0", "1", 0), ("1", "1", 0)]
            )
            self.assertTrue((out / "plots" / "BoxPR_curve.png").is_file())
            self.assertTrue((out / "plots" / "MaskPR_curve.png").is_file())
            rows = _csv(out / "per_image.csv")
            self.assertEqual(len(rows), 2 * (len(ev.SCENARIOS) + 1))
            self.assertEqual({r["size_bin"] for r in rows}, {"small", "large"})
            for row in rows:
                self.assertEqual((row["matched"], row["missed"], row["failure_reason"]), ("0", "1", "miss"))
                self.assertTrue((out / row["failure_path"]).is_file())
                if row["scenario"] == "clean":
                    self.assertTrue((out / row["prediction_path"]).is_file())
                    self.assertFalse(row["seed"])
                else:
                    self.assertTrue(row["seed"])
                    self.assertIn("applied", json.loads(row["params"]))
            summary = _csv(out / "robustness.csv")
            self.assertEqual([r["scenario"] for r in summary], ["clean", *ev.SCENARIOS])
            self.assertTrue(all((r["n_images"], r["n_matched"], r["dice_matched"]) == ("2", "0", "") for r in summary))
            self.assertIn(
                ("clean", "0", "small", "1"),
                [(r["scenario"], r["class_id"], r["size_bin"], r["n_images"]) for r in _csv(out / "by_class_size.csv")],
            )
            speed = json.loads((out / "speed.json").read_text(encoding="utf-8"))
            self.assertEqual((speed["batch"], speed["warmup"], speed["repeats"], speed["stem"]), (1, 1, 2, "a"))
            self.assertEqual(speed["inference_ms"], speed["cpu"]["inference_ms"])
            if not torch.cuda.is_available():
                self.assertIsNone(speed["gpu"])

            # The queue keeps its data YAML above the split dataset and passes an absolute YAML `path`.
            queue_data = root / "data.yaml"
            queue_data.write_text(f"path: {dataset.as_posix()}\n" + data.read_text(encoding="utf-8"), encoding="utf-8")
            val_out = root / "run" / "val"
            with patch.object(ev, "WARMUP", 1), patch.object(ev, "REPEATS", 2):
                val = ev.evaluate(weights, queue_data, manifest, val_out, "val", 64, "cpu", 2, robustness=False)
            self.assertEqual((val["n_images"], val["robustness"]), (1, False))
            self.assertEqual([r["scenario"] for r in _csv(val_out / "robustness.csv")], ["clean"])
            self.assertEqual(
                [(r["class_id"], r["n_images"], r["mask_map"]) for r in _csv(val_out / "per_class.csv")],
                [("0", "1", "0.0"), ("1", "0", "")],
            )
            self.assertEqual(original, {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as cache, patch.dict(
        os.environ, YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=cache, MPLCONFIGDIR=cache
    ), patch("socket.getaddrinfo", side_effect=AssertionError("DNS forbidden")), patch(
        "socket.socket.connect", side_effect=AssertionError("network forbidden")
    ):
        unittest.main()
