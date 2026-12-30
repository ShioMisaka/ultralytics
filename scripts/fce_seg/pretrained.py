# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Train YOLO11/YOLO26-FCE-seg from a local same-family checkpoint, or resume without remapping."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

from torch import Tensor, nn

from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.modules import BiCoordCrossAtt, C3k2, Conv, Segment, Segment26
from ultralytics.nn.tasks import SegmentationModel, load_checkpoint
from ultralytics.utils import LOGGER, RANK, ROOT, YAML
from ultralytics.utils.ops import make_divisible

_CFG_DIR = ROOT / "cfg" / "models"
_YOLO26 = "yolo26-seg.yaml"
_YOLO26_FCE = "yolo26-fce-seg.yaml"
_STANDARD = "yolo11-seg.yaml"
_FCE = "yolo11-fce-seg.yaml"
_CONFIG_FAMILY = {
    _STANDARD: "11",
    _FCE: "11",
    _YOLO26: "26",
    _YOLO26_FCE: "26",
}


def _local_checkpoint(value: str | Path) -> Path:
    """Require an existing local .pt file before entering Ultralytics' checkpoint loader."""
    path = Path(value).resolve()
    if path.suffix.lower() != ".pt" or not path.is_file():
        raise FileNotFoundError(f"Expected an existing local .pt checkpoint, got {value!r}")
    return path


def _validate_model(model: SegmentationModel, config: str) -> str:
    """Check the checkpoint graph and scaling configuration against the local model YAML."""
    family = _CONFIG_FAMILY[config]
    expected = YAML.load(str(_CFG_DIR / family / config))
    cfg = getattr(model, "yaml", {})
    layers = model.model
    scales = cfg.get("scales") or {}
    scale = cfg.get("scale") or next(iter(scales), None)
    rows = expected["backbone"] + expected["head"]
    # Official YOLO11 and YOLO26 checkpoints can store Upsample.size as the string "None".
    # parse_model resolves it to None; normalize only this argument without mutating the checkpoint.
    head = deepcopy(cfg.get("head") or [])
    for row in head:
        if row == [-1, 1, "nn.Upsample", ["None", 2, "nearest"]]:
            row[3][0] = None
    if (
        not isinstance(layers, nn.Sequential)
        or cfg.get("backbone") != expected["backbone"]
        or head != expected["head"]
        or not isinstance(scale, str)
        or scale not in expected["scales"]
        or scales.get(scale) != expected["scales"][scale]
        or cfg.get("activation")
        or cfg.get("reg_max", 16) != expected.get("reg_max", 16)
        or bool(cfg.get("end2end")) != bool(expected.get("end2end"))
        or len(layers) != len(rows)
        or any(
            type(layer).__name__ != row[2].rsplit(".", 1)[-1] or getattr(layer, "f", None) != row[0]
            for layer, row in zip(layers, rows)
        )
    ):
        raise ValueError(f"Expected the {config} architecture, got {cfg.get('yaml_file', type(model).__name__)}")
    depth, width, max_channels = expected["scales"][scale]
    stem, c3k = cast(Conv, layers[0]), cast(C3k2, layers[2])
    width_ok = stem.conv.out_channels == make_divisible(min(64, max_channels) * width, 8)
    depth_ok = len(c3k.m) == max(round(2 * depth), 1)
    if not (width_ok and depth_ok):
        raise ValueError(f"Checkpoint modules do not match the declared {config} scale ({scale})")
    head_layer = cast(nn.Sequential, layers)[-1]
    if family == "26" and (
        not isinstance(head_layer, Segment26)
        or head_layer.reg_max != 1
        or any(getattr(head_layer, branch, None) is None for branch in ("one2one_cv2", "one2one_cv3", "one2one_cv4"))
    ):
        raise ValueError(f"Expected a dual-head Segment26 (reg_max=1) architecture for {config}")
    if family == "11" and isinstance(head_layer, Segment26):
        raise ValueError(f"Unexpected Segment26 head for {config}")
    return scale


def validate_sources(directory: Path, names: set[str]) -> None:
    """Reject missing, renamed, fused or incompatible source models before launching any job."""
    for name in sorted(names):
        model, _ = load_checkpoint(str(_local_checkpoint(directory / name)))
        if not isinstance(model, SegmentationModel) or model.is_fused() or len(model.names) != 80:
            raise ValueError(f"Expected an unfused COCO segmentation checkpoint: {name}")
        family = "yolo26" if name.startswith("yolo26") else "yolo11"
        scale = _validate_model(model, _YOLO26 if family == "yolo26" else _STANDARD)
        head = cast(nn.Sequential, model.model)[-1]
        if family == "yolo26" and (
            head.reg_max != 1
            or any(getattr(head, branch, None) is None for branch in ("one2one_cv2", "one2one_cv3", "one2one_cv4"))
        ):
            raise ValueError(f"Expected both YOLO26 segmentation heads: {name}")
        if name != f"{family}{scale}-seg.pt":
            raise ValueError(f"Unexpected scale {scale} for {name}")


def _remap_state(source: SegmentationModel, target: SegmentationModel) -> dict[str, Any]:
    """Copy only corresponding layer state; leave FCE additions and changed projections initialized."""
    src_layers, dst_layers = cast(nn.Sequential, source.model), cast(nn.Sequential, target.model)
    copied: dict[str, Tensor] = {}
    skipped = []
    skipped_layers: list[tuple[int | None, int, str]] = [(None, i, "fce_attention") for i in (5, 8)]
    for i, src_layer in enumerate(src_layers):
        j = i if i <= 4 else i + 1 if i <= 6 else i + 2
        dst_layer = dst_layers[j]
        if type(src_layer) is not type(dst_layer):  # Standard Concat -> FCE BiFPN, not interchangeable.
            skipped_layers.append((i, j, "concat_replaced_by_bifpn"))
            continue

        src, dst = src_layer.state_dict(), dst_layer.state_dict()
        new_norms = tuple(
            name.removesuffix("conv.weight") + "bn."
            for name, tensor in src.items()
            if name.endswith("conv.weight") and name in dst and tensor.shape != dst[name].shape
        )
        for name in sorted(src.keys() | dst.keys()):
            src_key = f"model.{i}.{name}" if name in src else None
            dst_key = f"model.{j}.{name}" if name in dst else None
            if src_key is None or dst_key is None:
                reason = "missing_in_source" if src_key is None else "missing_in_target"
            elif i == 23 and name.startswith(
                ("cv3.0.2.", "cv3.1.2.", "cv3.2.2.", "one2one_cv3.0.2.", "one2one_cv3.1.2.", "one2one_cv3.2.2.")
            ):
                reason = "class_logits"  # COCO class indices must not initialize custom class logits.
            elif i == 23 and name.startswith("proto.semseg.2."):
                reason = "semseg_logits"  # COCO semantic classes must not initialize custom semantic logits.
            elif src[name].shape != dst[name].shape:
                reason = "shape_mismatch"
            elif name.startswith(new_norms):
                reason = "paired_with_incompatible_conv"  # Do not reuse BN state of a replaced projection.
            else:
                copied[dst_key] = src[name]
                continue
            skipped.append(
                {
                    "source": src_key,
                    "target": dst_key,
                    "source_shape": list(src[name].shape) if src_key else None,
                    "target_shape": list(dst[name].shape) if dst_key else None,
                    "reason": reason,
                }
            )

    for _, j, reason in skipped_layers:
        skipped.extend(
            {"source": None, "target": f"model.{j}.{name}", "target_shape": list(tensor.shape), "reason": reason}
            for name, tensor in dst_layers[j].state_dict().items()
        )
    target.load_state_dict(copied, strict=False)
    return {
        "transferred": len(copied),
        "target_tensors": len(target.state_dict()),
        "skipped": skipped,
        "skipped_layers": [{"source": i, "target": j, "reason": reason} for i, j, reason in skipped_layers],
    }


class FCETrainer(SegmentationTrainer):
    """Initialize YOLO11/YOLO26-FCE-seg using the same-family, same-scale 80-class model or an exact FCE checkpoint."""

    def save_model(self):
        """Do not serialize last-batch visualization tensors into the EMA model checkpoint."""
        if self.ema is None:
            raise RuntimeError("Missing EMA model during checkpoint save")
        cached = []
        for layer in self.ema.ema.modules():
            if isinstance(layer, BiCoordCrossAtt):
                for key in ("_last_attn_h", "_last_attn_w", "_last_gate_map", "_last_output"):
                    cached.append((layer, key, getattr(layer, key)))
                    setattr(layer, key, None)
        try:
            return super().save_model()
        finally:
            for layer, key, value in cached:
                setattr(layer, key, value)

    def check_resume(self, overrides):
        """Resolve local paths; a missing explicit resume path must not fall back to the latest run."""
        if isinstance(self.args.resume, (str, Path)) and self.args.resume:
            self.args.resume = str(_local_checkpoint(self.args.resume))
        elif not self.args.resume and isinstance(self.args.pretrained, (str, Path)):
            self.args.pretrained = str(_local_checkpoint(self.args.pretrained))
        super().check_resume(overrides)

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Build the dataset-sized FCE model, then select remapped or exact weight loading.

        Args:
            cfg (dict | str): Target FCE model configuration.
            weights (SegmentationModel, optional): Loaded checkpoint model resolved by the upstream trainer.
            verbose (bool): Whether to print the rebuilt model summary.
        """
        model = super().get_model(cfg=deepcopy(cfg), verbose=verbose)
        target_is_26 = isinstance(cast(nn.Sequential, model.model)[-1], Segment26)
        target_cfg = _YOLO26_FCE if target_is_26 else _FCE
        std_cfg = _YOLO26 if target_is_26 else _STANDARD
        family = "yolo26" if target_is_26 else "yolo11"
        scale = _validate_model(model, target_cfg)
        if weights is None:
            if self.resume:
                raise ValueError(f"Resuming requires a {family.upper()}-FCE-seg checkpoint")
            return model

        if not isinstance(weights, SegmentationModel):
            raise TypeError(f"Expected a {family.upper()} segmentation checkpoint")
        source_cfg = getattr(weights, "yaml", {})
        is_fce = self.resume or any(row[2] == "BiCoordCrossAtt" for row in source_cfg.get("backbone", []))
        source_scale = _validate_model(weights, target_cfg if is_fce else std_cfg)
        if source_scale != scale:
            raise ValueError(f"Expected same-scale checkpoint weights ({scale}), got scale {source_scale}")
        source_nc = cast(Segment, cast(nn.Sequential, weights.model)[-1]).nc
        target_nc = self.data["nc"]
        model.pt_path = getattr(weights, "pt_path", None)
        report: dict[str, Any]
        if is_fce:
            if source_nc != target_nc:
                raise ValueError("FCE checkpoint must match the target number of classes for exact loading")
            model.load_state_dict(weights.state_dict(), strict=True)
            if self.resume:  # Keep the original initialization report, and let BaseTrainer restore training state.
                return model
            count = len(model.state_dict())
            report = {
                "mode": "fce_checkpoint",
                "family": family,
                "transferred": count,
                "target_tensors": count,
                "skipped": [],
                "skipped_layers": [],
            }
        else:
            if source_nc != 80 or weights.is_fused():
                raise ValueError(f"Expected an unfused standard {family}-seg checkpoint with 80 classes")
            report = {"mode": "standard_to_fce", "family": family, **_remap_state(weights, model)}

        if RANK in {-1, 0}:
            report.update(source=model.pt_path, scale=scale, source_nc=source_nc, target_nc=target_nc)
            path = self.save_dir / "weight_transfer.json"
            path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            LOGGER.info(f"FCE weights: loaded {report['transferred']}/{report['target_tensors']} tensors ({path})")
        return model
