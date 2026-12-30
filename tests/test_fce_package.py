# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Offline tests; run directly with Python, without loading pytest's repository hooks."""

import csv
import hashlib
import json
import os
import sys
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fce_seg import package as archive


class PackageTests(unittest.TestCase):
    """Exercise package generation with a small synthetic batch."""

    def setUp(self):
        """Create two completed tasks and one failed task with partial artifacts."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.batch_dir = self.root / "runs/run"
        self.first = "experiments/E01_y11m_seg_base_seed42/"
        self.failed = "experiments/E02_y11s_seg_fce_seed42/"
        tasks = {}
        for task, exp, seed, model, augment, status, val in (
            (self.first, "E01", 42, "yolo11m-seg.yaml", "none", "COMPLETED", 0.25),
            ("experiments/E01_y11m_seg_base_seed43/", "E01", 43, "yolo11m-seg.yaml", "none", "COMPLETED", 0.75),
            (self.failed, "E02", 42, "yolo11s-seg.yaml", "all", "FAILED", 0.99),
        ):
            tasks[Path(task).name] = {
                "status": status,
                "experiment": exp,
                "seed": seed,
                "model": model,
                "fce_augment": augment,
            }
            self.put(task + "val/metrics.json", json.dumps({"mask_map": val, "box_map": 0.8, "params": 123}))
            self.put(task + "val/robustness.csv", "scenario,mask_map\ndark,0.27\n")
            if status == "COMPLETED":
                self.put(task + "test/metrics.json", '{"mask_map": 0.1, "boundary_f1": 0.55}')
        self.status = {"batch_id": "batch-01", "tasks": tasks}
        self.put("status.json", json.dumps(self.status))
        for weight in ("best.pt", "best_mask.pt", "last.pt", "epoch21.pt", "another.pt"):
            self.put(self.first + f"weights/{weight}", weight)
        self.put(self.failed + "train.log", "partial log")
        self.put(self.failed + "weights/last.pt", "partial weight")
        self.put(self.first + "results.png", "plot bytes")
        self.put(self.first + "results.csv", "epoch,val/box_loss\n1,0.33\n")
        self.put(self.first + "val/plots/MaskPR_curve.png", "final metric curve")
        self.put(self.first + "test/plots/confusion_matrix.png", "matrix")
        self.put(
            self.first + "val/per_image.csv",
            "prediction_path,failure_path\npredictions/sample.jpg,failures/clean/sample.jpg\n",
        )
        self.put("reproducibility/split_manifest.csv", "split,stem\nval,example\n")
        for name in (
            "_work/recover.txt",
            "_work/smoke/experiments/E06/results.csv",
            "experiments/unknown/results.csv",
            "debug.json",
            self.first + "train/results.png",
            self.first + "train_batch2162.jpg",
            self.first + "val_batch1_pred.jpg",
            self.first + "labels.jpg",
            self.first + "MaskF1_curve.png",
            self.first + "val/plots/val_batch0_labels.jpg",
            self.first + "val/predictions/stale.jpg",
            self.first + "val/failures/dark/stale.jpg",
            self.first + "val/old/metrics.json",
            self.first + "weights/live24.pt",
            self.first + "test2/metrics.json",
            "data/train.csv",
            ".hide.json",
            self.first + "val/cache/metrics.json",
            self.first + "val/foo.cache",
            self.first + "val/save.tmp.json",
            self.first + "val/export.onnx",
            self.first + "val/images/sample.jpg",
            self.first + "best.pt",
        ):
            self.put(name, "ignore")
        self.put(self.first + "val/predictions/sample.jpg", "overlay")
        self.put(self.first + "val/failures/clean/sample.jpg", "missed")
        self.put("pipeline.log", "")
        with (self.batch_dir / "pipeline.log").open("r+b") as f:
            f.truncate(archive.MAX_RESULT_BYTES + 1)

    def put(self, name, text):
        """Write a fixture relative to the current run."""
        path = self.batch_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def table(self, name):
        """Read a generated CSV table."""
        with (self.batch_dir / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def members(self, path):
        """Check the external and internal digests and return archive members."""
        digest, name = path.with_suffix(".gz.sha256").read_text().strip().split("  ", 1)
        self.assertEqual((digest, name), (hashlib.sha256(path.read_bytes()).hexdigest(), path.name))
        with tarfile.open(path) as z:

            def read(name):
                stream = z.extractfile(name)
                assert stream is not None
                return stream.read()

            files = set(z.getnames())
            manifest = dict(line.split("  ", 1)[::-1] for line in read("MANIFEST.sha256").decode().splitlines())
            self.assertEqual(set(manifest), files - {"MANIFEST.sha256"})
            for name, digest in manifest.items():
                self.assertEqual(hashlib.sha256(read(name)).hexdigest(), digest)
            if "weights_index.json" in files:
                index = json.loads(read("weights_index.json"))
                self.assertEqual({row["path"] for row in index}, {name for name in files if name.endswith(".pt")})
                for row in index:
                    self.assertEqual((row["sha256"], row["bytes"]), (manifest[row["path"]], len(read(row["path"]))))
        return files

    def test_summary(self):
        """Retain partial raw results while computing split-specific completed-task statistics."""
        try:
            from openpyxl import load_workbook
        except ImportError:
            self.skipTest("openpyxl is not installed")
        archive.summarize(self.batch_dir)
        rows = self.table("summary.csv")
        self.assertEqual(len(rows), 5)
        failed = next(row for row in rows if row["status"] == "FAILED")
        self.assertEqual((failed["split"], failed["mask_map"]), ("val", "0.99"))
        self.assertEqual({row["scale"] for row in rows}, {"m", "s"})
        self.assertEqual(
            json.loads((self.batch_dir / "summary.json").read_text(encoding="utf-8"))["batch_id"], "batch-01"
        )
        comparisons = [r for r in self.table("comparison.csv") if r["metric"] == "mask_map"]
        self.assertEqual({r["group"] for r in comparisons}, {"experiment"})
        self.assertEqual({r["seed"] for r in self.table("model_comparison.csv")}, {"42"})
        self.assertFalse(self.table("augmentation_ablation.csv"))
        self.assertFalse(self.table("scale_comparison.csv"))
        stats = {r["split"]: r for r in comparisons if r["group"] == "experiment"}
        self.assertEqual((stats["val"]["n"], stats["test"]["n"]), ("2", "2"))
        self.assertEqual((float(stats["val"]["mean"]), float(stats["test"]["mean"])), (0.5, 0.1))
        self.assertAlmostEqual(float(stats["val"]["std"]), 0.35355339)
        self.assertEqual([r["scenario"] for r in self.table("robustness.csv")], ["dark"] * 3)
        for split in ("val", "test"):
            self.assertIn("mask_map", (self.batch_dir / f"comparison_{split}.svg").read_text(encoding="utf-8"))
        book = load_workbook(self.batch_dir / "summary.xlsx", read_only=True)
        try:
            self.assertEqual(book.sheetnames, ["summary", "comparison", "robustness"])
            self.assertEqual(list(book["summary"].values)[1][0], Path(self.first).name)
        finally:
            book.close()
        self.assertIn("FAILED: 1", (self.batch_dir / "RUN_SUMMARY.txt").read_text(encoding="utf-8"))
        members = self.members(archive.package(self.batch_dir, self.root / "summary-archive", "results")[0])
        self.assertTrue({"summary.xlsx", "summary.json", "comparison_val.svg", "RUN_SUMMARY.txt"} <= members)

    def test_missing_openpyxl(self):
        """Missing Excel support is explicit and does not leave a partial summary."""
        with patch.dict(sys.modules, {"openpyxl": None}), self.assertRaisesRegex(RuntimeError, "openpyxl"):
            archive.summarize(self.batch_dir)
        self.assertFalse((self.batch_dir / "summary.csv").exists())

    def test_all_modes(self):
        """Partition results and weights and exclude work, data, temporary files and links."""
        outside = self.root / "outside.log"
        outside.write_text("not part of run", encoding="utf-8")
        os.link(outside, self.batch_dir / self.first / "train.log")
        try:
            (self.batch_dir / self.first / "args.yaml").symlink_to(outside)
        except OSError:
            pass  # Creating symlinks can require Windows developer mode or elevated privileges.
        dest = self.batch_dir / "deliveries"
        dest.mkdir()
        self.put("deliveries/unrelated.json", "not part of this run")
        analysis_path, visuals_path, weights_path = archive.package(self.batch_dir, dest, "split")
        self.assertEqual(analysis_path.name, "batch-01_analysis.tar.gz")
        self.assertEqual(visuals_path.name, "batch-01_visuals.tar.gz")
        results, visuals, weights = map(self.members, (analysis_path, visuals_path, weights_path))
        self.assertEqual(
            results,
            {
                "status.json",
                "MANIFEST.sha256",
                "reproducibility/split_manifest.csv",
                self.failed + "train.log",
                self.first + "results.csv",
                self.first + "val/per_image.csv",
            }
            | {
                p.relative_to(self.batch_dir).as_posix()
                for p in self.batch_dir.glob("experiments/*/[vt]*/metrics.json")
                if p.parent.name in archive.SPLITS
            }
            | {p.relative_to(self.batch_dir).as_posix() for p in self.batch_dir.glob("experiments/*/*/robustness.csv")},
        )
        self.assertEqual(
            weights,
            {"MANIFEST.sha256", "weights_index.json", self.failed + "weights/last.pt"}
            | {self.first + f"weights/{name}.pt" for name in ("best", "best_mask", "last")},
        )
        self.assertEqual(
            visuals,
            {
                "MANIFEST.sha256",
                self.first + "results.png",
                self.first + "val/plots/MaskPR_curve.png",
                self.first + "test/plots/confusion_matrix.png",
                self.first + "val/predictions/sample.jpg",
                self.first + "val/failures/clean/sample.jpg",
            },
        )
        self.assertEqual(self.members(archive.package(self.batch_dir, dest, "all")[0]), results | visuals | weights)
        for mode, expected in (
            ("analysis", results),
            ("visuals", visuals),
            ("results", results | visuals),
            ("weights", weights),
        ):
            self.assertEqual(self.members(archive.package(self.batch_dir, self.root / mode, mode)[0]), expected)
        self.assertIn("batch-01", (dest / "batch-01_split_RUN_SUMMARY.txt").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            archive.package(self.batch_dir, dest, "bogus")

    def test_training_defaults(self):
        """Formal runs package only analysis; an explicit mode can opt a standalone smoke run into packaging."""
        from argparse import Namespace

        from scripts.fce_seg.train import _finish, _settings

        args = Namespace(
            data_root=self.root, weights_dir=self.root, device="cpu", val_only=False, pack=None, suite="full"
        )
        args.batch = args.workers = args.imgsz = args.epochs = None
        self.assertEqual(_settings(args)["pack"], "analysis")
        args.suite = "smoke"
        self.assertIsNone(_settings(args)["pack"])
        self.put("pipeline.log", "")
        with patch.object(archive, "package", side_effect=AssertionError("unexpected archive")):
            self.assertEqual(_finish(self.batch_dir, self.status, None, False), 1)
        self.assertTrue(archive.summary_ready(self.batch_dir))
        (self.batch_dir / "summary.csv").unlink()
        self.assertFalse(archive.summary_ready(self.batch_dir))
        args.pack = "split"
        self.assertEqual(_settings(args)["pack"], "split")

    def test_repack_old_split_defaults_to_analysis(self):
        """A previous split batch should not repack heavy artifacts or start a worker on --pack-only."""
        from scripts.fce_seg.train import main

        self.put("config.json", '{"suite":"full", "pack":"split"}')
        self.status["tasks"].pop(Path(self.failed).name)
        self.put("status.json", json.dumps(self.status))
        log = self.put("pipeline.log", "previous batch")
        archive.summarize(self.batch_dir)
        args = patch.object(sys, "argv", ["train.py", "--pack-only", str(self.batch_dir)])
        with args, patch("scripts.fce_seg.train._queue") as queue, patch.object(archive, "summarize") as summarize:
            self.assertEqual(main(), 0)
            queue.assert_not_called()
            summarize.assert_not_called()
        self.assertEqual(log.read_text(encoding="utf-8"), "previous batch")
        paths = list((self.root / "packages").glob("batch-01*.tar.gz"))
        self.assertEqual([p.name for p in paths], ["batch-01_analysis.tar.gz"])
        members = self.members(paths[0])
        self.assertIn("summary.xlsx", members)
        self.assertNotIn("comparison_test.svg", members)
        self.assertFalse(any(name.endswith((".jpg", ".pt", ".png")) for name in members))

    def test_collision_and_failed_verification(self):
        """Do not publish any artifacts on validation failure or overwrite unrelated files."""
        dest = self.root / "dest"
        corrupt = patch.object(archive, "_verify_tar", side_effect=ValueError("bad archive"))
        with corrupt, self.assertRaisesRegex(ValueError, "bad archive"):
            archive.package(self.batch_dir, dest, "split")
        self.assertEqual(list(dest.iterdir()), [])
        occupied = dest / "batch-01_weights.tar.gz.sha256"
        occupied.write_text("unrelated", encoding="utf-8")
        archives = archive.package(self.batch_dir, dest, "split")
        self.assertTrue(all(p.name.startswith("batch-01_r02_") for p in archives))
        self.assertTrue((dest / "batch-01_r02_split_RUN_SUMMARY.txt").exists())
        self.assertEqual(occupied.read_text(encoding="utf-8"), "unrelated")
        self.status["batch_id"] = "batch-02"
        self.put("status.json", json.dumps(self.status))
        archives = archive.package(self.batch_dir, dest, "split")
        self.assertTrue(all(p.name.startswith("batch-02_") for p in archives))
        self.assertTrue((dest / "batch-02_split_RUN_SUMMARY.txt").exists())
        self.assertEqual(occupied.read_text(encoding="utf-8"), "unrelated")


if __name__ == "__main__":
    unittest.main(verbosity=2)
