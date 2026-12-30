# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Offline FCE segmentation checks. Run directly: python tests/test_fce_pretrained.py."""

from __future__ import annotations

import json
import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

os.environ.setdefault("YOLO_OFFLINE", "true")
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.fce_seg.pretrained import FCETrainer, validate_sources
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import YAML
from ultralytics.utils.loss import v8SegmentationLoss


class TestFCEPretrained(unittest.TestCase):
    """Check model structure, transfer values, and real train/resume routing."""

    @classmethod
    def setUpClass(cls):
        """Bound CPU threads and disallow any network fetches."""
        threads = torch.get_num_threads()
        torch.set_num_threads(min(threads, 2))
        cls.addClassCleanup(torch.set_num_threads, threads)
        patches = ExitStack()
        cls.addClassCleanup(patches.close)
        for target in (
            "ultralytics.data.utils.check_font",
            "ultralytics.engine.model.checks.check_pip_update_available",
            "ultralytics.engine.trainer.callbacks.add_integration_callbacks",
        ):
            patches.enter_context(patch(target))
        patches.enter_context(
            patch("ultralytics.utils.downloads.safe_download", side_effect=AssertionError("No downloads in this test"))
        )

    def setUp(self):
        """Isolate temporary datasets, checkpoints and training artifacts."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_wiou_segmentation_backward(self):
        """Exercise nonzero WIoU box and mask loss with gradients reaching both branches and FCE attention."""
        torch.manual_seed(7)
        model = SegmentationModel("yolo11n-fce-seg.yaml", nc=2, verbose=False)
        model.__dict__["args"] = get_cfg(overrides={"iou_type": "WIoU"})
        model.train()
        masks = torch.zeros(2, 16, 16)
        masks[:, 4:12, 4:12] = 1
        batch = {
            "img": torch.randn(2, 3, 64, 64),
            "batch_idx": torch.tensor([0, 1]),
            "cls": torch.tensor([[0.0], [1.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]]),
            "masks": masks,
        }
        loss, items = model.loss(batch)
        criterion = cast(v8SegmentationLoss, model.criterion)
        self.assertEqual(criterion.bbox_loss.iou_type, "WIoU")
        self.assertTrue(torch.isfinite(loss).all())
        self.assertGreater(items["box_loss"].item(), 0)
        self.assertGreater(items["seg_loss"].item(), 0)
        loss.sum().backward()
        layers = cast(nn.Sequential, model.model)
        for layer in (layers[5], layers[-1].get_submodule("cv2"), layers[-1].get_submodule("proto")):
            grads = [p.grad for p in layer.parameters() if p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.abs().max() > 0 for g in grads))

    def test_train_and_resume_with_local_checkpoints(self):
        """Verify the public YOLO training path and exact resume from an unstripped periodic checkpoint."""
        images = self.tmp / "images"
        labels = self.tmp / "labels"
        images.mkdir()
        labels.mkdir()
        for i in range(2):
            Image.new("RGB", (64, 64), (20 + 100 * i, 130, 200)).save(images / f"{i}.png")
            (labels / f"{i}.txt").write_text(f"{i} 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n", encoding="utf-8")
        data = self.tmp / "data.yaml"
        YAML.save(str(data), {"path": str(self.tmp), "train": "images", "val": "images", "names": ["a", "b"]})

        source_path = self.tmp / "yolo11m-seg.pt"
        sentinels = {
            ("model.4.cv2.conv.weight", "model.4.cv2.conv.weight"): 0.03125,
            ("model.5.conv.weight", "model.6.conv.weight"): 0.0625,
            ("model.6.cv2.conv.weight", "model.7.cv2.conv.weight"): 0.09375,
            ("model.7.conv.weight", "model.9.conv.weight"): 0.125,
            ("model.13.cv2.conv.weight", "model.15.cv2.conv.weight"): 0.15625,
            ("model.23.cv2.0.2.bias", "model.25.cv2.0.2.bias"): 0.1875,
            ("model.23.cv3.0.0.1.conv.weight", "model.25.cv3.0.0.1.conv.weight"): 0.21875,
            ("model.23.cv4.0.2.bias", "model.25.cv4.0.2.bias"): 0.25,
            ("model.23.proto.upsample.bias", "model.25.proto.upsample.bias"): 0.28125,
        }
        source = SegmentationModel("yolo11m-seg.yaml", verbose=False)
        source.names.update({0: "a", 1: "b"})  # Matching names still must not transfer COCO logits.
        with torch.no_grad():
            state = source.state_dict()
            for (src, _), value in sentinels.items():
                state[src].view(-1)[0] = value
            state["model.13.cv1.bn.bias"].fill_(0.75)
            state["model.23.cv3.0.2.bias"].fill_(0.75)
        torch.save({"model": source.half()}, source_path)
        del source, state

        def check_initial_weights(trainer):
            state = trainer.model.state_dict()
            for (_, dst), value in sentinels.items():
                self.assertEqual(state[dst].view(-1)[0].item(), value, dst)
            self.assertEqual(state["model.15.cv1.bn.bias"].abs().max().item(), 0)
            self.assertEqual(state["model.25.cv3.0.2.bias"].numel(), 2)
            self.assertFalse(torch.any(state["model.25.cv3.0.2.bias"] == 0.75))
            torch.testing.assert_close(state["model.14.w"], torch.ones(2))

        def stop_after_save(trainer):
            trainer.stop = True

        model = YOLO("yolo11m-fce-seg.yaml")
        model.add_callback("on_pretrain_routine_end", check_initial_weights)
        model.add_callback("on_model_save", stop_after_save)
        model.train(
            trainer=FCETrainer,
            pretrained=str(source_path),
            data=str(data),
            project=str(self.tmp),
            name="train",
            epochs=2,
            save_period=1,
            device="cpu",
            batch=2,
            imgsz=64,
            workers=0,
            amp=False,
            plots=False,
            optimizer="SGD",
            warmup_epochs=0,
            nbs=2,
            mosaic=0,
            iou_type="WIoU",
        )
        report_path = self.tmp / "train" / "weight_transfer.json"
        report_bytes = report_path.read_bytes()
        report = json.loads(report_bytes)
        self.assertEqual(
            (report["mode"], report["scale"], report["source_nc"], report["target_nc"]), ("standard_to_fce", "m", 80, 2)
        )
        skipped = {entry["target"]: entry["reason"] for entry in report["skipped"] if entry["target"]}
        self.assertEqual(report["transferred"] + len(skipped), report["target_tensors"])
        self.assertEqual(skipped["model.15.cv1.conv.weight"], "shape_mismatch")
        self.assertEqual(skipped["model.15.cv1.bn.bias"], "paired_with_incompatible_conv")
        self.assertEqual(skipped["model.14.w"], "concat_replaced_by_bifpn")
        self.assertEqual(skipped["model.25.cv3.0.2.bias"], "class_logits")

        resume_path = self.tmp / "train" / "weights" / "epoch0.pt"
        resumed = YOLO(str(resume_path))
        saved_model = cast(SegmentationModel, resumed.model)
        expected_state = saved_model.state_dict()
        self.assertEqual(saved_model.names, {0: "a", 1: "b"})
        checkpoint = cast(dict[str, Any], resumed.ckpt)
        self.assertEqual(checkpoint["epoch"], 0)
        self.assertGreater(checkpoint["updates"], 0)
        self.assertTrue(checkpoint["optimizer"]["state"])
        source_path.unlink()  # Resume must not consult the original pretrained path.

        def check_restored_weights(trainer):
            self.assertEqual(trainer.start_epoch, 1)
            self.assertTrue(trainer.optimizer.state)
            self.assertEqual(trainer.args.iou_type, "WIoU")
            for name, value in trainer.model.state_dict().items():
                torch.testing.assert_close(value, expected_state[name], rtol=0, atol=0, msg=name)

        resumed.add_callback("on_pretrain_routine_end", check_restored_weights)
        resumed.train(trainer=FCETrainer, resume=True)
        self.assertEqual(report_path.read_bytes(), report_bytes)
        self.assertTrue((self.tmp / "train" / "weights" / "epoch1.pt").is_file())

    def _queue_fixture(self):
        """Create a two-image, two-epoch CPU run for checkpoint recovery tests."""
        data = self.tmp / "data.yaml"
        YAML.save(str(data), {"path": str(self.tmp), "train": "images", "val": "images", "names": ["a", "b"]})
        for part in ("images", "labels"):
            (self.tmp / part).mkdir()
        for i in range(2):
            Image.new("RGB", (64, 64), (20 + 100 * i, 130, 200)).save(self.tmp / f"images/{i}.png")
            (self.tmp / f"labels/{i}.txt").write_text(f"{i} 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n")
        config = {
            "weights_dir": str(self.tmp),
            "train": {
                "epochs": 2,
                "batch": 2,
                "workers": 0,
                "device": "cpu",
                "imgsz": 64,
                "plots": False,
                "amp": False,
                "mosaic": 0,
            },
        }
        return self.tmp / "experiments/mini", config, data

    def test_queue_interrupt_before_mask_save(self):
        """Recover the missing mask selection and the actual pre-EMA weights after an interrupted save."""
        from scripts.fce_seg.worker import train_one
        from ultralytics.models.yolo.segment.val import SegmentationValidator

        folder, config, data = self._queue_fixture()
        task = {
            "model": "yolo11n-fce-seg.yaml",
            "source": "base.pt",
            "seed": 42,
            "fce_augment": "all",
            "iou_type": "WIoU",
        }
        YOLO("yolo11n-seg.yaml").save(self.tmp / "base.pt")
        original = FCETrainer.run_callbacks
        expected = {}

        def interrupt(trainer, event):
            if event == "on_model_save":
                expected["weights"] = trainer.model.model[0].conv.weight.detach().clone()
                expected["wiou"] = trainer.model.criterion.bbox_loss._wiou_loss_mean
                raise InterruptedError("simulated interruption")
            original(trainer, event)

        # Simulate the CUDA AMP validator's initial choice on CPU, before the queue's callbacks run.
        run_callbacks = SegmentationValidator.run_callbacks
        checked = []

        def check_precision(validator, event):
            if event == "on_val_start" and validator.training:
                validator.args.quantize = 16
            run_callbacks(validator, event)
            if event == "on_val_batch_start" and validator.training:
                self.assertIsNone(validator.args.quantize)
                checked.append(event)

        validation = patch.object(SegmentationValidator, "run_callbacks", check_precision)
        training = patch.object(FCETrainer, "run_callbacks", interrupt)
        with validation, training, self.assertRaises(InterruptedError):
            train_one(folder, task, config, data)
        self.assertTrue(checked)
        self.assertFalse((folder / "weights/best_mask.pt").exists())

        def verify(trainer, event):
            original(trainer, event)
            if event == "on_train_start":
                self.assertEqual(trainer.start_epoch, 1)
                self.assertTrue((folder / "weights/best_mask.pt").exists())
                self.assertEqual(trainer.model.criterion.bbox_loss._wiou_loss_mean, expected["wiou"])
                torch.testing.assert_close(trainer.model.model[0].conv.weight, expected["weights"], rtol=0, atol=0)

        with patch.object(FCETrainer, "run_callbacks", verify):
            train_one(folder, task, config, data)
        self.assertTrue(json.loads((folder / "training.json").read_text())["resumed"])
        self.assertEqual(len((folder / "results.csv").read_text().splitlines()), 3)
        saved = torch.load(folder / "weights/best_mask.pt", map_location="cpu", weights_only=False)
        self.assertIsNone(saved["model"].model[5]._last_output)

    def test_yolo26_seg_source_and_resume(self):
        """Validate the source family and restore the live weights of the native dual-head trainer."""
        from scripts.fce_seg.worker import train_one
        from ultralytics.models.yolo.segment.train import SegmentationTrainer

        source = self.tmp / "yolo26n-seg.pt"
        YOLO("yolo26n-seg.yaml").save(source)
        validate_sources(self.tmp, {source.name})
        renamed = source.rename(self.tmp / "yolo11n-seg.pt")
        with self.assertRaises(ValueError):
            validate_sources(self.tmp, {renamed.name})
        renamed.rename(source)
        folder, config, data = self._queue_fixture()
        task = {
            "model": "yolo26n-seg.yaml",
            "source": source.name,
            "seed": 42,
            "fce_augment": "all",
            "iou_type": "CIoU",
        }
        original = SegmentationTrainer.run_callbacks

        def interrupt(trainer, event):
            original(trainer, event)
            if event == "on_model_save":
                self.assertTrue(trainer.ema.ema.end2end)
                raise InterruptedError("after first epoch")

        with patch.object(SegmentationTrainer, "run_callbacks", interrupt), self.assertRaises(InterruptedError):
            train_one(folder, task, config, data)
        train_one(folder, task, config, data)
        self.assertTrue(json.loads((folder / "training.json").read_text())["resumed"])
        self.assertTrue((folder / "weights/best_mask.pt").is_file())
        self.assertEqual(len((folder / "results.csv").read_text().splitlines()), 3)

    def test_legacy_official_upsample_metadata(self):
        """Accept the 8.2.100 Upsample size spelling but still reject changes to its scale factor."""
        source = YOLO("yolo11s-seg.yaml")
        head = cast(dict[str, Any], cast(SegmentationModel, source.model).yaml)["head"]
        for row in (head[0], head[3]):
            row[3][0] = "None"
        checkpoint = self.tmp / "yolo11s-seg.pt"
        source.save(checkpoint)
        validate_sources(self.tmp, {checkpoint.name})
        head[3][3][1] = 4
        source.save(checkpoint)
        with self.assertRaisesRegex(ValueError, "yolo11-seg.yaml architecture"):
            validate_sources(self.tmp, {checkpoint.name})

    def test_reject_incompatible_checkpoints(self):
        """Reject an official-shaped checkpoint at another scale or on a resume path."""
        trainer = object.__new__(FCETrainer)
        trainer.data = {"nc": 2, "channels": 3}
        trainer.args = get_cfg()
        trainer.save_dir = self.tmp
        trainer.resume = False
        source = SegmentationModel("yolo11n-seg.yaml", verbose=False)
        with self.assertRaisesRegex(ValueError, "same-scale"):
            trainer.get_model("yolo11m-fce-seg.yaml", weights=source, verbose=False)
        mislabeled = patch.dict(cast(dict, source.yaml), {"scale": "m"})
        with mislabeled, self.assertRaisesRegex(ValueError, "do not match the declared"):
            trainer.get_model("yolo11m-fce-seg.yaml", weights=source, verbose=False)
        trainer.resume = True
        with self.assertRaisesRegex(ValueError, "yolo11-fce-seg.yaml architecture"):
            trainer.get_model("yolo11n-fce-seg.yaml", weights=source, verbose=False)
        trainer.args.resume = str(self.tmp / "missing.pt")
        with self.assertRaises(FileNotFoundError):
            trainer.check_resume({})
        # Cross-family rejections: YOLO11 <-> YOLO26-FCE and YOLO26 <-> YOLO11-FCE.
        source26 = SegmentationModel("yolo26n-seg.yaml", verbose=False)
        trainer.resume = False
        with self.assertRaisesRegex(ValueError, "yolo26-seg.yaml architecture"):
            trainer.get_model("yolo26n-fce-seg.yaml", weights=source, verbose=False)
        with self.assertRaisesRegex(ValueError, "yolo11-seg.yaml architecture"):
            trainer.get_model("yolo11n-fce-seg.yaml", weights=source26, verbose=False)
        with self.assertRaisesRegex(ValueError, "same-scale"):
            trainer.get_model("yolo26m-fce-seg.yaml", weights=source26, verbose=False)
        # Reject fused or non-80-class official YOLO26 source.
        source26_2 = SegmentationModel("yolo26n-seg.yaml", nc=2, verbose=False)
        with self.assertRaisesRegex(ValueError, "80 classes"):
            trainer.get_model("yolo26n-fce-seg.yaml", weights=source26_2, verbose=False)
        source26_fused = SegmentationModel("yolo26n-seg.yaml", verbose=False)
        source26_fused.fuse()
        with self.assertRaisesRegex(ValueError, "dual-head|unfused"):
            trainer.get_model("yolo26n-fce-seg.yaml", weights=source26_fused, verbose=False)
        # Reject standard YOLO26 checkpoint on resume=True.
        trainer.resume = True
        with self.assertRaisesRegex(ValueError, "yolo26-fce-seg.yaml architecture"):
            trainer.get_model("yolo26n-fce-seg.yaml", weights=source26, verbose=False)

    def test_yolo26_fce_transfer_dual_branch_resume_and_guards(self):
        """Verify semantic transfer for YOLO26-FCE s/m, dual-branch WIoU resume, and strict missing-state rejection."""
        from scripts.fce_seg.worker import _restore_live, train_one
        from ultralytics.utils.loss import E2ELoss

        folder, config, data = self._queue_fixture()
        for scale in ("s", "m"):
            src = SegmentationModel(f"yolo26{scale}-seg.yaml", verbose=False)
            src.names.update({0: "a", 1: "b"})
            sentinels = {
                ("model.4.cv2.conv.weight", "model.4.cv2.conv.weight"): 0.03125,
                ("model.5.conv.weight", "model.6.conv.weight"): 0.0625,
                ("model.6.cv2.conv.weight", "model.7.cv2.conv.weight"): 0.09375,
                ("model.7.conv.weight", "model.9.conv.weight"): 0.125,
                ("model.23.cv2.0.2.bias", "model.25.cv2.0.2.bias"): 0.1875,
                ("model.23.one2one_cv2.0.2.bias", "model.25.one2one_cv2.0.2.bias"): 0.21875,
                ("model.23.cv4.0.2.bias", "model.25.cv4.0.2.bias"): 0.25,
                ("model.23.one2one_cv4.0.2.bias", "model.25.one2one_cv4.0.2.bias"): 0.28125,
                ("model.23.proto.upsample.bias", "model.25.proto.upsample.bias"): 0.3125,
                ("model.23.proto.semseg.0.conv.weight", "model.25.proto.semseg.0.conv.weight"): 0.34375,
            }
            with torch.no_grad():
                sd = src.state_dict()
                for (sk, _), val in sentinels.items():
                    sd[sk].view(-1)[0] = val
                sd["model.23.cv3.0.2.bias"].fill_(0.75)
                sd["model.23.one2one_cv3.0.2.bias"].fill_(0.75)
                sd["model.23.proto.semseg.2.bias"].fill_(0.75)
            save_dir = self.tmp / f"transfer_{scale}"
            save_dir.mkdir()
            trainer = object.__new__(FCETrainer)
            trainer.data = {"nc": 2, "channels": 3}
            trainer.args = get_cfg()
            trainer.save_dir = save_dir
            trainer.resume = False
            dst = trainer.get_model(f"yolo26{scale}-fce-seg.yaml", weights=src, verbose=False)
            dst_sd = dst.state_dict()
            for (_, dk), val in sentinels.items():
                self.assertEqual(dst_sd[dk].view(-1)[0].item(), val, f"{scale}:{dk}")
            self.assertEqual(dst_sd["model.25.cv3.0.2.bias"].numel(), 2)
            self.assertEqual(dst_sd["model.25.one2one_cv3.0.2.bias"].numel(), 2)
            self.assertEqual(dst_sd["model.25.proto.semseg.2.bias"].numel(), 2)
            self.assertFalse(torch.any(dst_sd["model.25.cv3.0.2.bias"] == 0.75))
            self.assertFalse(torch.any(dst_sd["model.25.one2one_cv3.0.2.bias"] == 0.75))
            self.assertFalse(torch.any(dst_sd["model.25.proto.semseg.2.bias"] == 0.75))
            report = json.loads((save_dir / "weight_transfer.json").read_text(encoding="utf-8"))
            self.assertEqual((report["mode"], report["family"], report["scale"]), ("standard_to_fce", "yolo26", scale))
            skipped = {e["target"]: e["reason"] for e in report["skipped"] if e["target"]}
            self.assertEqual(report["transferred"] + len(skipped), report["target_tensors"])
            self.assertEqual(skipped["model.25.cv3.0.2.bias"], "class_logits")
            self.assertEqual(skipped["model.25.one2one_cv3.0.2.bias"], "class_logits")
            self.assertEqual(skipped["model.25.proto.semseg.2.bias"], "semseg_logits")
            self.assertEqual(skipped["model.14.w"], "concat_replaced_by_bifpn")

        # Real 2-epoch interrupt + resume test for YOLO26-FCE + WIoU with fixed-input loss check.
        source = self.tmp / "yolo26n-seg.pt"
        YOLO("yolo26n-seg.yaml").save(source)
        task = {
            "model": "yolo26n-fce-seg.yaml",
            "source": source.name,
            "seed": 42,
            "fce_augment": "all",
            "iou_type": "WIoU",
        }
        original = FCETrainer.run_callbacks
        captured: dict[str, Any] = {}
        fixed_batch = {
            "img": torch.randn(2, 3, 64, 64),
            "batch_idx": torch.tensor([0, 1]),
            "cls": torch.tensor([[0.0], [1.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]]),
            "masks": torch.ones(2, 16, 16),
            "sem_masks": torch.zeros(2, 16, 16, dtype=torch.long),
        }

        def interrupt(trainer, event):
            if event == "on_model_save":
                crit = trainer.model.criterion
                self.assertIsInstance(crit, E2ELoss)
                captured["o2m"] = crit.one2many.bbox_loss._wiou_loss_mean
                captured["o2o"] = crit.one2one.bbox_loss._wiou_loss_mean
                captured["updates"] = crit.updates
                captured["o2m_gain"] = crit.o2m
                captured["o2o_gain"] = crit.o2o
                captured["weight"] = trainer.model.model[0].conv.weight.detach().clone()
                with torch.no_grad():
                    trainer.model.train()
                    o2m_copy, o2o_copy = captured["o2m"], captured["o2o"]
                    captured["next_loss"] = trainer.model.loss(fixed_batch)[0].detach().clone()
                    crit.one2many.bbox_loss._wiou_loss_mean = o2m_copy
                    crit.one2one.bbox_loss._wiou_loss_mean = o2o_copy
                raise InterruptedError("after epoch 0")
            original(trainer, event)

        with patch.object(FCETrainer, "run_callbacks", interrupt), self.assertRaises(InterruptedError):
            train_one(folder, task, config, data)

        live_path = folder / "weights/live0.pt"
        live_backup = live_path.read_bytes()
        # Missing/corrupted dual-branch states must be rejected loudly without deleting live0.pt.
        raw_live = torch.load(live_path, map_location="cpu", weights_only=True)
        for label, bad_patch in (
            ("missing_dict", {k: v for k, v in raw_live.items() if k != "wiou_branches"}),
            ("missing_o2o", {**raw_live, "wiou_branches": {"one2many": 0.5}}),
            ("nan_o2m", {**raw_live, "wiou_branches": {"one2many": float("nan"), "one2one": 0.5}}),
            ("neg_o2o", {**raw_live, "wiou_branches": {"one2many": 0.5, "one2one": -0.1}}),
            ("wrong_updates", {**raw_live, "e2e_updates": 99}),
        ):
            torch.save(bad_patch, live_path)
            with self.assertRaises(ValueError, msg=label):
                fake_model = SegmentationModel("yolo26n-fce-seg.yaml", nc=2, verbose=False)
                fake_model.__dict__["args"] = get_cfg(overrides={"iou_type": "WIoU", "epochs": 2})
                fake_model.criterion = cast(E2ELoss, fake_model.init_criterion())
                fake_model.criterion.updates = 0
                fake_model.criterion.update()
                fake_trainer = type("T", (), {"start_epoch": 1, "wdir": live_path.parent, "model": fake_model})()
                _restore_live(fake_trainer)
            self.assertTrue(live_path.is_file(), label)
        live_path.write_bytes(live_backup)

        def verify(trainer, event):
            original(trainer, event)
            if event == "on_train_start":
                crit = trainer.model.criterion
                self.assertEqual(crit.updates, captured["updates"])
                self.assertEqual(crit.o2m, captured["o2m_gain"])
                self.assertEqual(crit.o2o, captured["o2o_gain"])
                self.assertEqual(crit.one2many.bbox_loss._wiou_loss_mean, captured["o2m"])
                self.assertEqual(crit.one2one.bbox_loss._wiou_loss_mean, captured["o2o"])
                torch.testing.assert_close(trainer.model.model[0].conv.weight, captured["weight"], rtol=0, atol=0)
                with torch.no_grad():
                    trainer.model.train()
                    recomputed = trainer.model.loss(fixed_batch)[0].detach()
                    crit.one2many.bbox_loss._wiou_loss_mean = captured["o2m"]
                    crit.one2one.bbox_loss._wiou_loss_mean = captured["o2o"]
                torch.testing.assert_close(recomputed, captured["next_loss"], rtol=1e-5, atol=1e-5)

        with patch.object(FCETrainer, "run_callbacks", verify):
            train_one(folder, task, config, data)
        self.assertTrue(json.loads((folder / "training.json").read_text())["resumed"])
        saved = torch.load(folder / "weights/best_mask.pt", map_location="cpu", weights_only=False)
        self.assertIsNone(saved["model"].model[5]._last_output)

        # Verify backward-compatible restore for legacy YOLO11 WIoU and legacy YOLO26 CIoU live files.
        legacy_dir = self.tmp / "legacy_live"
        legacy_dir.mkdir()
        y11 = SegmentationModel("yolo11n-fce-seg.yaml", nc=2, verbose=False)
        y11.__dict__["args"] = get_cfg(overrides={"iou_type": "WIoU", "epochs": 2})
        y11.criterion = cast(v8SegmentationLoss, y11.init_criterion())
        torch.save({"epoch": 0, "state": y11.state_dict(), "wiou": 0.42}, legacy_dir / "live0.pt")
        _restore_live(type("T", (), {"start_epoch": 1, "wdir": legacy_dir, "model": y11})())
        self.assertEqual(y11.criterion.bbox_loss._wiou_loss_mean, 0.42)
        y26 = SegmentationModel("yolo26n-seg.yaml", nc=2, verbose=False)
        y26.__dict__["args"] = get_cfg(overrides={"iou_type": "CIoU", "epochs": 2})
        y26.criterion = cast(E2ELoss, y26.init_criterion())
        y26.criterion.updates = 0
        y26.criterion.update()
        torch.save({"epoch": 0, "state": y26.state_dict(), "wiou": None}, legacy_dir / "live0.pt")
        _restore_live(type("T", (), {"start_epoch": 1, "wdir": legacy_dir, "model": y26})())
        self.assertEqual(y26.criterion.updates, 1)

        # Verify E15 (YOLO26-FCE + CIoU) and E16 (official YOLO26 + WIoU) honor configured iou_type.
        for label, mdl, iou in (("e15", "yolo26n-fce-seg.yaml", "CIoU"), ("e16", "yolo26n-seg.yaml", "WIoU")):
            f = self.tmp / f"exp_{label}"
            c = {**config, "train": {**config["train"], "epochs": 1}}
            t = {"model": mdl, "source": source.name, "seed": 42, "fce_augment": "all", "iou_type": iou}
            seen: list[str] = []
            cls = (
                FCETrainer
                if "-fce-" in mdl
                else __import__(
                    "ultralytics.models.yolo.segment.train", fromlist=["SegmentationTrainer"]
                ).SegmentationTrainer
            )
            orig = cls.run_callbacks

            def check_iou(trainer, event, _orig=orig, _seen=seen):
                if event == "on_model_save":
                    crit = trainer.model.criterion
                    _seen.extend([crit.one2many.bbox_loss.iou_type, crit.one2one.bbox_loss.iou_type])
                _orig(trainer, event)

            with patch.object(cls, "run_callbacks", check_iou):
                train_one(f, t, c, data)
            self.assertEqual(seen, [iou, iou], label)


if __name__ == "__main__":
    unittest.main(verbosity=2)
