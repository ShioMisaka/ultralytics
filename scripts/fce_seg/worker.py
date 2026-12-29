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


def _save_live(trainer):
    """Write the FP32 model paired with Adam before upstream serializes the validation EMA."""
    import torch

    if trainer.epoch + 1 == trainer.epochs:
        return
    path = trainer.wdir / f"live{trainer.epoch}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "epoch": trainer.epoch,
            "state": trainer.model.state_dict(),
            # YOLO26's E2ELoss wraps two CIoU criteria and has no top-level bbox_loss.
            "wiou": getattr(getattr(trainer.model.criterion, "bbox_loss", None), "_wiou_loss_mean", None),
        },
        tmp,
    )
    tmp.replace(path)


def _restore_live(trainer):
    """Restore the live weights after the engine has recreated the optimizer and separate EMA."""
    import torch

    epoch = trainer.start_epoch - 1
    live = torch.load(trainer.wdir / f"live{epoch}.pt", map_location="cpu", weights_only=True)
    if live["epoch"] != epoch:
        raise ValueError("Live checkpoint epoch differs from the optimizer checkpoint")
    trainer.model.load_state_dict(live["state"], strict=True)
    if live["wiou"] is not None:
        trainer.model.criterion = trainer.model.init_criterion()
        trainer.model.criterion.bbox_loss._wiou_loss_mean = live["wiou"]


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
