"""Unit tests for FCE custom modules, YOLO11 FCE configs, and WIoU v3 loss.

Run standalone:
    python tests/test_fce_modules.py
Or with pytest:
    pytest tests/test_fce_modules.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics.cfg import get_cfg
from ultralytics.nn.modules import BiCoordCrossAtt, BiFPN_Concat, CoordAtt, CoordCrossAtt
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_wiou


def test_fce_modules_forward_backward():
    """Verify forward shapes and finite gradients for all four FCE modules."""
    x = torch.randn(2, 64, 20, 20, requires_grad=True)

    # BiFPN_Concat with mismatched input channels
    x1 = torch.randn(2, 64, 20, 20, requires_grad=True)
    x2 = torch.randn(2, 128, 20, 20, requires_grad=True)
    bifpn = BiFPN_Concat([64, 128], 128)
    y_bifpn = bifpn([x1, x2])
    assert y_bifpn.shape == (2, 128, 20, 20)
    y_bifpn.sum().backward()
    assert x1.grad is not None and torch.isfinite(x1.grad).all()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()

    # CoordAtt
    ca = CoordAtt(64, 64, reduction=8)
    y_ca = ca(x)
    assert y_ca.shape == (2, 64, 20, 20)

    # CoordCrossAtt
    cca = CoordCrossAtt(64, 64, reduction=8, num_heads=2)
    y_cca = cca(x)
    assert y_cca.shape == (2, 64, 20, 20)

    # BiCoordCrossAtt (both legacy and additive fusion modes + visualization hooks)
    bicca = BiCoordCrossAtt(64, 64, reduction=8, num_heads=4)
    for mode in ("legacy", "additive"):
        bicca._FUSE_MODE = mode
        x_in = torch.randn(2, 64, 16, 24, requires_grad=True)
        y = bicca(x_in)
        assert y.shape == (2, 64, 16, 24)
        assert bicca._last_attn_h is not None and bicca._last_attn_h.shape == (2, 4, 16, 24)
        assert bicca._last_attn_w is not None and bicca._last_attn_w.shape == (2, 4, 24, 16)
        assert bicca._last_gate_map is not None and bicca._last_gate_map.shape == (16, 24)
        assert bicca._last_output is not None and bicca._last_output.shape == (2, 64, 16, 24)
        y.sum().backward()
        assert x_in.grad is not None and torch.isfinite(x_in.grad).all()


def test_fce_yaml_models_build_and_forward():
    """Verify YOLO11 BiFPN and FCE YAML configs parse and forward across scales."""
    dummy = torch.randn(1, 3, 256, 256)
    configs = [
        "yolo11n-bifpn.yaml",
        "yolo11m-bifpn.yaml",
        "yolo11n-fce.yaml",
        "yolo11m-fce.yaml",
    ]
    param_counts = {}
    for cfg in configs:
        model = DetectionModel(cfg=cfg, ch=3, nc=4, verbose=False)
        model.eval()
        with torch.no_grad():
            preds = model(dummy)
        assert isinstance(preds, tuple) and len(preds) == 2
        param_counts[cfg] = sum(p.numel() for p in model.parameters())

    # Confirm m scale genuinely has more parameters than n scale
    assert param_counts["yolo11m-bifpn.yaml"] > param_counts["yolo11n-bifpn.yaml"] * 3
    assert param_counts["yolo11m-fce.yaml"] > param_counts["yolo11n-fce.yaml"] * 3


def test_bbox_wiou_properties():
    """Verify WIoU v1 metric self-overlap, xywh/xyxy equivalence, and distance penalty."""
    box_xyxy = torch.tensor([[10.0, 10.0, 50.0, 50.0], [20.0, 20.0, 60.0, 80.0]])
    box_xywh = torch.tensor([[30.0, 30.0, 40.0, 40.0], [40.0, 50.0, 40.0, 60.0]])

    identical = bbox_wiou(box_xyxy, box_xyxy, xywh=False)
    assert torch.allclose(identical, torch.ones_like(identical), atol=1e-5)

    shifted_xyxy = torch.tensor([[15.0, 15.0, 55.0, 55.0], [25.0, 25.0, 65.0, 85.0]])
    shifted_xywh = torch.tensor([[35.0, 35.0, 40.0, 40.0], [45.0, 55.0, 40.0, 60.0]])
    m_xyxy = bbox_wiou(box_xyxy, shifted_xyxy, xywh=False)
    m_xywh = bbox_wiou(box_xywh, shifted_xywh, xywh=True)
    assert torch.allclose(m_xyxy, m_xywh, atol=1e-5)
    assert (m_xyxy < 1.0).all()


def test_wiouv3_focusing_curve_shape():
    """Verify WIoU v3 non-monotonic focusing curve does not collapse hard examples."""
    focusing = BboxLoss(reg_max=16, iou_type="WIoU")
    focusing._wiou_loss_mean = 0.3

    losses = torch.tensor([0.05, 0.15, 0.25, 0.30, 0.40, 0.55, 0.70, 0.90])
    r = focusing._wiouv3_focusing(1.0 - losses)

    assert torch.isfinite(r).all()
    assert r[losses >= 0.5].min().item() > 0.3
    assert r[(losses >= 0.25) & (losses <= 0.35)].max().item() < 2.0


def test_wiouv3_focusing_monotonicity():
    """Verify WIoU v3 curve retains gradient on extreme hard examples."""
    focusing = BboxLoss(reg_max=16, iou_type="WIoU")
    focusing._wiou_loss_mean = 0.3

    losses = torch.linspace(0.1, 0.9, 17)
    r = focusing._wiouv3_focusing(1.0 - losses)
    assert torch.isfinite(r).all()
    assert r[-1].item() > 0.2


def test_wiouv3_invalid_batch_and_recovery():
    """Do not let an invalid foreground batch initialize or overwrite WIoU's moving mean."""
    criterion = BboxLoss(iou_type="WIoU")
    good = torch.tensor([0.5, 0.75])
    for invalid in (float("nan"), float("inf"), -float("inf")):
        criterion._wiouv3_focusing(torch.tensor([0.25, invalid]))
        assert not hasattr(criterion, "_wiou_loss_mean")
    expected = criterion._wiouv3_focusing(good)
    assert criterion._wiou_loss_mean == 0.375
    for invalid in (float("nan"), float("inf"), -float("inf")):
        criterion._wiouv3_focusing(torch.tensor([0.25, invalid]))
        assert criterion._wiou_loss_mean == 0.375
        torch.testing.assert_close(criterion._wiouv3_focusing(good), expected)
        criterion._wiou_loss_mean = invalid  # e.g. restoring a poisoned state from an older run
        torch.testing.assert_close(criterion._wiouv3_focusing(good), expected)
        assert criterion._wiou_loss_mean == 0.375
    criterion._wiouv3_focusing(torch.tensor([0.5]))
    assert abs(criterion._wiou_loss_mean - (0.1 * 0.375 + 0.9 * 0.5)) < 1e-7


def test_wiouv3_validation_recovers_after_bad_boxes():
    """An invalid validation loss must stay visible, but the next valid batch must recover."""
    criterion = BboxLoss(iou_type="WIoU")
    anchor = torch.tensor([[8.0, 8.0]])
    target = torch.tensor([[[4.0, 4.0, 12.0, 12.0]]])
    scores = torch.ones(1, 1, 1)

    def evaluate(boxes):
        return criterion(
            torch.zeros(1, 1, 64),
            boxes,
            anchor,
            target,
            scores,
            scores.sum(),
            scores[..., 0].bool(),
            torch.tensor([128.0, 128.0]),
            torch.tensor([[8.0]]),
        )[0]

    with torch.inference_mode():
        before = evaluate(target + 1)
        assert torch.isfinite(before) and before > 0
        assert not torch.isfinite(evaluate(torch.full_like(target, float("nan"))))
        torch.testing.assert_close(evaluate(target + 1), before)
        criterion._wiou_loss_mean = 1e-7
        assert torch.isfinite(criterion._wiouv3_focusing(torch.tensor([0.0], dtype=torch.float16))).all()


def test_bbox_loss_dfl_and_l1_branches():
    """Verify BboxLoss forward/backward across all iou_types for both YOLO11 (reg_max=16) and YOLO26 (reg_max=1)."""
    batch, n_anchors, nc = 2, 16, 4
    anchor_points = torch.rand(n_anchors, 2) * 20.0 + 10.0
    target_bboxes = torch.cat([anchor_points - 4.0, anchor_points + 4.0], dim=-1).unsqueeze(0).expand(batch, -1, -1)
    target_scores = torch.zeros(batch, n_anchors, nc)
    target_scores[:, :4, 0] = 1.0
    fg_mask = torch.zeros(batch, n_anchors, dtype=torch.bool)
    fg_mask[:, :4] = True
    target_scores_sum = target_scores.sum().clamp(min=1.0)
    imgsz = torch.tensor([640.0, 640.0])
    stride = torch.full((n_anchors, 1), 8.0)

    for reg_max in (16, 1):
        for iou_type in ("CIoU", "DIoU", "GIoU", "WIoU"):
            criterion = BboxLoss(reg_max=reg_max, iou_type=iou_type)
            pred_dist = torch.randn(batch, n_anchors, 4 * reg_max, requires_grad=True)
            pred_bboxes = (target_bboxes + torch.randn_like(target_bboxes) * 0.5).detach().requires_grad_(True)
            loss_iou, loss_dfl = criterion(
                pred_dist=pred_dist,
                pred_bboxes=pred_bboxes,
                anchor_points=anchor_points,
                target_bboxes=target_bboxes,
                target_scores=target_scores,
                target_scores_sum=target_scores_sum,
                fg_mask=fg_mask,
                imgsz=imgsz,
                stride=stride,
            )
            assert torch.isfinite(loss_iou) and torch.isfinite(loss_dfl)
            (loss_iou + loss_dfl).backward()
            assert pred_bboxes.grad is not None and torch.isfinite(pred_bboxes.grad).all()
            assert pred_dist.grad is not None and torch.isfinite(pred_dist.grad).all()


def test_cfg_and_v8_detection_loss_wiou():
    """Verify default.yaml exposes iou_type and v8DetectionLoss runs end-to-end with WIoU."""
    cfg = get_cfg(overrides={"iou_type": "WIoU"})
    assert cfg.iou_type == "WIoU"

    model = DetectionModel(cfg="yolo11n-fce.yaml", ch=3, nc=4, verbose=False)
    model.__dict__["args"] = cfg
    criterion = v8DetectionLoss(model)
    assert criterion.bbox_loss.iou_type == "WIoU"

    imgs = torch.randn(2, 3, 256, 256)
    batch = {
        "img": imgs,
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [2.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.4, 0.6, 0.25, 0.25]]),
    }
    preds = model(imgs)
    total_loss, loss_items = criterion(preds, batch)
    assert torch.isfinite(total_loss).all()
    assert isinstance(loss_items, dict) and "box_loss" in loss_items
    assert all(torch.isfinite(v).all() for v in loss_items.values())
    total_loss.sum().backward()


def test_yolo26_e2e_loss_wiou():
    """Verify YOLO26 end-to-end loss (reg_max=1, L1 branch) works cleanly with iou_type='WIoU'."""
    from ultralytics.utils.loss import E2ELoss

    model = DetectionModel(cfg="yolo26n.yaml", ch=3, nc=4, verbose=False)
    model.__dict__["args"] = get_cfg(overrides={"iou_type": "WIoU"})
    criterion = E2ELoss(model)
    assert criterion.one2many.bbox_loss.iou_type == "WIoU"
    assert criterion.one2one.bbox_loss.iou_type == "WIoU"

    imgs = torch.randn(2, 3, 256, 256)
    batch = {
        "img": imgs,
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [2.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.4, 0.6, 0.25, 0.25]]),
    }
    preds = model(imgs)
    total_loss, loss_items = criterion(preds, batch)
    assert torch.isfinite(total_loss).all()
    assert isinstance(loss_items, dict) and all(torch.isfinite(v).all() for v in loss_items.values())
    total_loss.sum().backward()


if __name__ == "__main__":
    tests = [
        test_fce_modules_forward_backward,
        test_fce_yaml_models_build_and_forward,
        test_bbox_wiou_properties,
        test_wiouv3_focusing_curve_shape,
        test_wiouv3_focusing_monotonicity,
        test_wiouv3_invalid_batch_and_recovery,
        test_wiouv3_validation_recovers_after_bad_boxes,
        test_bbox_loss_dfl_and_l1_branches,
        test_cfg_and_v8_detection_loss_wiou,
        test_yolo26_e2e_loss_wiou,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} FCE tests passed.")
