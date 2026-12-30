# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Train one segmentation model and retain its best validation mask checkpoint."""

from __future__ import annotations

import json
import math
import shutil
import time
from functools import partial
from pathlib import Path

MASK_KEY = "metrics/mAP50-95(M)"


def check_batch(trainer, expected: int):
    """Reject a loader clamp or automatic first-epoch OOM batch reduction."""
    if trainer.batch_size != expected or trainer.train_loader.batch_size != expected:
        raise RuntimeError(
            f"Batch changed from {expected} to {trainer.train_loader.batch_size}; start a new batch plan"
        )


def _validate_fp32(validator):
    """Keep the queue's EMA forward and loss in FP32 without disabling AMP for training."""
    if validator.training:
        # The validator sets this from trainer.amp before on_val_start, then uses it for inputs and autocast.
        validator.args.quantize = None


def find_resume(weights: Path, epochs: int) -> tuple[Path, int] | None:
    """Return the newest intact local training checkpoint and number of completed epochs."""
    from ultralytics.utils.patches import torch_load

    periodic = sorted(weights.glob("epoch[0-9]*.pt"), key=lambda p: int(p.stem[5:]), reverse=True)
    for path in [weights / "last.pt", *periodic]:
        if not path.is_file():
            continue
        try:
            ckpt = torch_load(path, map_location="cpu")
            count = ckpt.get("epoch", -1) + 1
            if 0 < count < epochs and ckpt.get("optimizer") is not None and ckpt.get("ema") is not None:
                return path, count
        except Exception as exc:
            print(f"Skipping unreadable checkpoint {path}: {exc}")
    return None


def _valid_wiou_mean(value) -> float | None:
    """Return a positive finite float WIoU running mean, or None if invalid/missing."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) and val > 0 else None


def _save_live(trainer):
    """Write the FP32 model and WIoU running state(s) paired with Adam before EMA serialization."""
    import torch

    from ultralytics.utils.loss import E2ELoss

    if trainer.epoch + 1 == trainer.epochs:
        return
    criterion = getattr(trainer.model, "criterion", None)
    payload: dict = {
        "epoch": trainer.epoch,
        "state": trainer.model.state_dict(),
        "wiou": None,
    }
    if isinstance(criterion, E2ELoss):
        # Save both branches' running means and scheduler update count separately for YOLO26.
        branches = {}
        for name in ("one2many", "one2one"):
            bbox_loss = getattr(criterion, name).bbox_loss
            if bbox_loss.iou_type == "WIoU":
                branches[name] = getattr(bbox_loss, "_wiou_loss_mean", None)
        payload["wiou_branches"] = branches
        payload["e2e_updates"] = int(criterion.updates)
    elif criterion is not None and hasattr(criterion, "bbox_loss") and criterion.bbox_loss.iou_type == "WIoU":
        payload["wiou"] = getattr(criterion.bbox_loss, "_wiou_loss_mean", None)
    path = trainer.wdir / f"live{trainer.epoch}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _restore_live(trainer):
    """Restore live FP32 weights and WIoU running state(s), refusing incomplete/corrupted resume state."""
    import torch

    from ultralytics.utils.loss import E2ELoss

    epoch = trainer.start_epoch - 1
    live_path = trainer.wdir / f"live{epoch}.pt"
    live = torch.load(live_path, map_location="cpu", weights_only=True)
    if live.get("epoch") != epoch:
        raise ValueError(f"Live checkpoint epoch {live.get('epoch')} differs from optimizer checkpoint epoch {epoch}")
    criterion = getattr(trainer.model, "criterion", None)
    if criterion is None:
        criterion = trainer.model.init_criterion()
        trainer.model.criterion = criterion
    # Validate all required WIoU states before mutating model weights or criterion state.
    if isinstance(criterion, E2ELoss):
        expected_updates = trainer.start_epoch
        if "e2e_updates" in live and live["e2e_updates"] != expected_updates:
            raise ValueError(
                f"Live E2ELoss updates {live['e2e_updates']} differs from expected {expected_updates} in {live_path}"
            )
        if criterion.updates != expected_updates:
            raise ValueError(f"Resumed E2ELoss updates {criterion.updates} differs from expected {expected_updates}")
        restored_branches: dict[str, float] = {}
        raw_branches = live.get("wiou_branches")
        for name in ("one2many", "one2one"):
            bbox_loss = getattr(criterion, name).bbox_loss
            if bbox_loss.iou_type == "WIoU":
                if not isinstance(raw_branches, dict) or name not in raw_branches:
                    raise ValueError(f"Missing required WIoU branch state '{name}' in {live_path}; refusing resume")
                val = _valid_wiou_mean(raw_branches[name])
                if val is None:
                    raise ValueError(
                        f"Invalid WIoU running mean for branch '{name}' ({raw_branches[name]!r}) in {live_path}"
                    )
                restored_branches[name] = val
        trainer.model.load_state_dict(live["state"], strict=True)
        for name, val in restored_branches.items():
            getattr(criterion, name).bbox_loss._wiou_loss_mean = val
    elif hasattr(criterion, "bbox_loss"):
        restored_single: float | None = None
        if criterion.bbox_loss.iou_type == "WIoU":
            if "wiou" not in live:
                raise ValueError(f"Missing required WIoU state in {live_path}; refusing resume")
            restored_single = _valid_wiou_mean(live["wiou"])
            if restored_single is None:
                raise ValueError(f"Invalid WIoU running mean ({live['wiou']!r}) in {live_path}; refusing resume")
        trainer.model.load_state_dict(live["state"], strict=True)
        if restored_single is not None:
            criterion.bbox_loss._wiou_loss_mean = restored_single
    else:
        trainer.model.load_state_dict(live["state"], strict=True)


def _publish_mask(path: Path, count: int, score: float):
    from ultralytics.utils.torch_utils import strip_optimizer

    tmp = path.parent / ".best_mask.tmp.pt"
    if not strip_optimizer(path, str(tmp), updates={"mask_epoch": count}):
        raise RuntimeError(f"Failed to read {path} for mask selection")
    tmp.replace(path.parent / "best_mask.pt")
    (path.parent.parent / "best_mask.json").write_text(
        json.dumps({"epoch": count, "mask_map": score}), encoding="utf-8"
    )


def _resume_state(folder, epochs):
    """Roll back CSV rows to the checkpoint, never carry a future best into an earlier epoch."""
    from ultralytics.utils.patches import torch_load

    weights = folder / "weights"
    checkpoint = find_resume(weights, epochs)
    if not checkpoint:
        return None
    path, count = checkpoint
    try:
        if not (weights / f"live{count - 1}.pt").is_file():
            return None
        rows = (folder / "results.csv").read_text(encoding="utf-8").splitlines()
        if len(rows) <= count or int(rows[count].split(",")[0]) != count:
            return None
        # The process may have died between writing last.pt and running the best-mask callback.
        current = torch_load(path, map_location="cpu")
        metrics = current["train_metrics"]
        score = float(metrics[MASK_KEY])
        if not math.isfinite(score):
            return None
        if current["best_fitness"] == metrics["fitness"]:
            shutil.copyfile(path, weights / "best.pt")
        del current
        combined = torch_load(weights / "best.pt", map_location="cpu")
        if combined["epoch"] + 1 > count:
            return None
        del combined
        if count == 1:
            _publish_mask(path, count, score)
        else:
            best = torch_load(weights / "best_mask.pt", map_location="cpu")
            if best["mask_epoch"] > count:
                return None
            if score > best["train_metrics"][MASK_KEY]:
                _publish_mask(path, count, score)
            else:
                score = best["train_metrics"][MASK_KEY]
        (folder / "results.csv").write_text("\n".join(rows[: count + 1]) + "\n", encoding="utf-8")
        return path, score
    except Exception as exc:
        print(f"Inconsistent recovery files: {exc}")
        return None


def train_one(folder: Path, task: dict, config: dict, data: Path):
    """Run one task in its own process with an explicit architecture, source weights and absolute output directory."""
    import torch

    from ultralytics import YOLO
    from ultralytics.models.yolo.segment.train import SegmentationTrainer

    from .pretrained import FCETrainer

    folder = folder.resolve()
    args = config["train"]
    weights = folder / "weights"
    resume = _resume_state(folder, args["epochs"])
    if weights.exists() and not resume:
        # The subprocess log is held by the parent. Keep stale checkpoints out of the new run and archive.
        previous = folder.parents[1] / "_work" / f"{folder.name}-interrupted-{time.time_ns()}"
        previous.mkdir(parents=True)
        weights.rename(previous / "weights")
        print(f"No consistent continuation; retained previous weights at {previous}. Restarting this task.")
    best_score = resume[1] if resume else -1.0

    def save_mask(trainer):
        nonlocal best_score
        score = float(trainer.metrics[MASK_KEY])
        if not math.isfinite(score) or not math.isfinite(float(trainer.fitness)):
            raise ValueError("Non-finite validation metrics")
        if score > best_score:
            _publish_mask(trainer.last, trainer.epoch + 1, score)
            best_score = score
        previous_epoch = trainer.epoch - 1
        if previous_epoch >= 0 and not (weights / f"epoch{previous_epoch}.pt").exists():
            (weights / f"live{previous_epoch}.pt").unlink(missing_ok=True)

    source = Path(config["weights_dir"]) / task["source"]
    fce = "-fce-" in task["model"]
    model = YOLO(str(resume[0]) if resume else task["model"], task="segment")
    model.add_callback("on_train_epoch_start", partial(check_batch, expected=args["batch"]))
    model.add_callback("on_train_epoch_end", _save_live)
    model.add_callback("on_val_start", _validate_fp32)
    model.add_callback("on_model_save", save_mask)
    if resume:
        model.add_callback("on_train_start", _restore_live)
    options = dict(args, seed=task["seed"], fce_augment=task["fce_augment"], iou_type=task["iou_type"])
    if resume:
        options = {"resume": str(resume[0]), "device": args["device"]}
    else:
        options["pretrained"] = str(source)
        if task["model"].startswith("yolo26"):
            options["nms"] = False  # validate and select checkpoints with the native one-to-one head
    start = time.monotonic()
    model.train(trainer=FCETrainer if fce else None, data=str(data), save_dir=str(folder), augmentations=[], **options)
    trainer = model.trainer
    if not isinstance(trainer, SegmentationTrainer):
        raise TypeError("Expected a single segmentation trainer")
    if trainer.epoch + 1 != args["epochs"] or trainer.save_dir != folder:
        raise RuntimeError(f"Unexpected completion after epoch {trainer.epoch + 1} in {trainer.save_dir}")
    for name in ("last.pt", "best.pt", "best_mask.pt"):
        if not (weights / name).is_file():
            raise FileNotFoundError(weights / name)
    stats = {
        "seconds": time.monotonic() - start,
        "peak_cuda_mb": torch.cuda.max_memory_allocated() / 2**20 if trainer.device.type == "cuda" else None,
        "amp": bool(trainer.amp),
        "validation_precision": "fp32",
        "batch": trainer.batch_size,
        "resumed": bool(resume),
        "epochs": trainer.epoch + 1,
    }
    (folder / "training.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
