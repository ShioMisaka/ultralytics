# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Unit tests for FCE pre-Mosaic pixel-only training corruptions (Scheme B).

Run standalone:
    python tests/test_fce_augment.py
Or with pytest:
    pytest tests/test_fce_augment.py -v
"""

from __future__ import annotations

import math
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics.cfg import get_cfg
from ultralytics.data import fce_augment
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.fce_augment import BRANCHES, DARK_FLOOR, SMALL_OBJ_SIDE, FCECorrupt
from ultralytics.utils.instance import Instances


def _labels(gray: int = 100, box: tuple[float, float, float, float] = (0.5, 0.5, 0.3, 0.4), normalized: bool = True):
    """Create a label dict matching ``YOLODataset.update_labels_info`` output."""
    img = np.full((240, 320, 3), gray, np.uint8)
    instances = Instances(np.array([box], dtype=np.float32), bbox_format="xywh", normalized=normalized)
    return {"img": img, "instances": instances}


def _forced(branch: str | None):
    """Context manager forcing every draw to return ``branch``."""
    return patch.object(FCECorrupt, "_pick", lambda self: branch)


def test_stage_validation():
    """Valid active stages are accepted; 'none', unknown strings, and None are rejected."""
    for stage in ("lowlight", "radiation", "all"):
        assert FCECorrupt(stage).stage == stage
    for stage in ("none", "bogus", None):
        try:
            FCECorrupt(stage)
        except ValueError:
            continue
        raise AssertionError(f"stage {stage!r} should be rejected")


def test_labels_untouched_and_source_immutable_every_branch():
    """Every branch preserves bboxes/segments byte-for-byte and never mutates input pixels."""
    for normalized in (True, False):
        box = (0.5, 0.5, 0.4, 0.4) if normalized else (160.0, 120.0, 128.0, 96.0)
        for branch in BRANCHES:
            labels = _labels(box=box, normalized=normalized)
            labels["instances"].segments = np.full((1, 8, 2), 0.5 if normalized else 120.0, np.float32)
            orig_img = labels["img"].copy()
            orig_boxes = labels["instances"].bboxes.copy()
            orig_segs = labels["instances"].segments.copy()
            np.random.seed(0)
            with _forced(branch):
                out = FCECorrupt("all")(labels)
            assert out["img"].shape == orig_img.shape and out["img"].dtype == np.uint8, branch
            assert out["instances"] is labels["instances"], branch
            assert out["img"] is not labels["img"] or not np.array_equal(out["img"], orig_img)
            np.testing.assert_array_equal(out["instances"].bboxes, orig_boxes)
            np.testing.assert_array_equal(out["instances"].segments, orig_segs)

    # Specifically confirm RAM-cache safety: input array referenced elsewhere stays unchanged
    for branch in BRANCHES:
        labels = _labels()
        cached_ref = labels["img"]
        snapshot = cached_ref.copy()
        np.random.seed(1)
        with _forced(branch):
            out = FCECorrupt("all")(labels)
        np.testing.assert_array_equal(cached_ref, snapshot, err_msg=f"{branch} mutated input img in place")
        assert out["img"] is not cached_ref, f"{branch} returned input img reference"


def test_passthrough_and_scope():
    """Pass-through draws and unsupported images return labels unchanged."""
    labels = _labels()
    with _forced(None):
        assert FCECorrupt("all")(labels) is labels
    for img in (labels["img"].astype(np.float32), labels["img"][..., 0], None):
        labels["img"] = img
        with _forced("dim"):
            out = FCECorrupt("all")(labels)
        assert out["img"] is img


def test_branch_frequencies():
    """Branch draw frequencies match BRANCHES within sampling noise for every stage."""
    assert math.isclose(sum(p for _, p in BRANCHES.values()), 0.70, abs_tol=1e-12)
    n, labels = 6000, _labels()
    original = dict(fce_augment.BRANCH_FN)
    for stage in ("lowlight", "radiation", "all"):
        counts: Counter[str] = Counter()

        def record(name, counts=counts):
            def fn(img, boxes):
                counts[name] += 1
                return original[name](img, boxes)

            return fn

        np.random.seed(0)
        pristine = labels["img"].copy()
        with patch.dict(fce_augment.BRANCH_FN, {name: record(name) for name in original}):
            corrupt = FCECorrupt(stage)
            for _ in range(n):
                labels["img"] = pristine
                corrupt(labels)
        expected = {name: p if stage in ("all", group) else 0.0 for name, (group, p) in BRANCHES.items()}
        expected["passthrough"] = 1.0 - sum(expected.values())
        for name, p in expected.items():
            seen = counts[name] if name != "passthrough" else n - sum(counts.values())
            assert abs(seen - n * p) <= 5 * math.sqrt(n * p * (1 - p)) + 3, (stage, name, seen, n * p)


def test_tone_ranges_and_dark_floor():
    """Brighten lifts gray cleanly; dim/dark stay in uint8 range; dark yields to dim below DARK_FLOOR."""
    for branch, lo, hi in (("brighten", 128, 152), ("dim", 66, 86), ("dark", 40, 56)):
        np.random.seed(0)
        with _forced(branch):
            out = FCECorrupt("all")(_labels(gray=100))
        assert lo <= out["img"].min() and out["img"].max() <= hi, (branch, out["img"].min(), out["img"].max())

    dark = _labels(gray=60, box=(0.5, 0.5, 0.3, 0.4), normalized=True)
    dark["img"][72:168, 112:208] = 10  # object mean gray 10 < DARK_FLOOR
    np.random.seed(0)
    with _forced("dark"):
        out = FCECorrupt("all")(dark)
    assert out["img"][120, 160].min() >= 5  # heavy dimming would drop gray 10 to <= 3
    assert DARK_FLOOR == 25.0


def test_full_noise_spots():
    """Bright spots are single pixels in [90, 255]; untouched pixels remain exact when sigma is 0."""
    img = np.full((48, 64, 3), 100, np.uint8)
    np.random.seed(0)
    out = fce_augment._full_noise(img, sigma=0, impulse=0.02)
    changed = np.any(out != 100, axis=2)
    assert 50 <= changed.sum() <= 61
    assert out[changed].min() >= 90 and (out[changed] == out[changed][:, :1]).all()
    assert (out[~changed] == 100).all()


def test_bar_geometry_and_small_object_fallback():
    """Bars stay in bounds, scale with height, and switch to thin lines on small instances (<130 px at 720p)."""
    box = np.array([[500.0, 250.0, 780.0, 550.0]], dtype=np.float32)  # 280x300
    small_cap = np.array([[100.0, 100.0, 140.0, 140.0]], dtype=np.float32)  # 40x40
    for cross, boxes, thick, span, t_max in (
        (True, box, (6, 14), (0.15, 0.4), 14),
        (False, box, (6, 14), (0.15, 0.4), 14),
        (True, box, (1, 3), (0.6, 1.0), 3),
        (True, small_cap, (6, 14), (0.15, 0.4), 4),
    ):
        for seed in range(20):
            np.random.seed(seed)
            img = np.zeros((720, 1280, 3), np.uint8)
            spec = fce_augment._bar(img, boxes, thick, span, cross)
            x, y, w, h = spec["xywh"]
            assert 0 <= x and 0 <= y and x + w <= 1280 and y + h <= 720, spec
            assert (img[y : y + h, x : x + w] == spec["value"]).all()
            img[y : y + h, x : x + w] = 0
            assert not img.any(), spec
            assert 1 <= spec["thickness"] <= t_max, spec
            lo, hi = span
            along = 1280 if spec["horizontal"] else 720
            assert along * lo - 1 <= spec["length"] <= along * hi + 1, spec
            if cross:
                assert x < boxes[0, 2] and x + w > boxes[0, 0] and y < boxes[0, 3] and y + h > boxes[0, 1], spec

    # Small object (<130 px at 720p) must delegate _bars_branch to _lines_branch
    assert SMALL_OBJ_SIDE == 130.0
    small_720 = np.array([[500.0, 300.0, 580.0, 380.0]], dtype=np.float32)  # 80x80 < 130
    blank = np.zeros((720, 1280, 3), np.uint8)
    with patch.object(fce_augment, "_lines_branch", wraps=fce_augment._lines_branch) as spy:
        out = fce_augment._bars_branch(blank, small_720)
        assert spy.call_count == 1
        assert out.any()

    # Large object (>=130 px at 720p) draws thick bars, not _lines_branch
    with patch.object(fce_augment, "_lines_branch", wraps=fce_augment._lines_branch) as spy:
        out = fce_augment._bars_branch(blank, box)
        assert spy.call_count == 0
        assert out.any()

    # Height scaling at 360p: threshold halves to 65 px
    med_360 = np.array([[200.0, 100.0, 260.0, 160.0]], dtype=np.float32)  # 60 < 65 -> lines
    with patch.object(fce_augment, "_lines_branch", wraps=fce_augment._lines_branch) as spy:
        fce_augment._bars_branch(np.zeros((360, 640, 3), np.uint8), med_360)
        assert spy.call_count == 1


def test_pre_mosaic_hook_and_segmentation():
    """Corruption runs once per source image before Mosaic, keeps val/none clean, and survives close_mosaic."""
    with tempfile.TemporaryDirectory() as tmp:
        img_dir = Path(tmp) / "images"
        lbl_dir = Path(tmp) / "labels"
        img_dir.mkdir()
        lbl_dir.mkdir()
        for i in range(4):
            img = np.full((64, 96, 3), 80, np.uint8)
            cv2.rectangle(img, (24, 16), (72, 48), (200, 200, 200), -1)
            cv2.imwrite(str(img_dir / f"s{i}.png"), img)
            # Polygon outer contour for segmentation dataset
            (lbl_dir / f"s{i}.txt").write_text("0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n")

        data = {"names": {0: "square"}, "nc": 1}
        base = {
            "task": "segment",
            "imgsz": 64,
            "mosaic": 1.0,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.0,
            "scale": 0.0,
            "fliplr": 0.0,
        }

        # Disabled stage and validation mode must leave _fce_corrupt as None
        cfg_none = get_cfg(overrides={**base, "fce_augment": "none"})
        ds_none = build_yolo_dataset(cfg_none, str(img_dir), 2, data, mode="train")
        assert ds_none._fce_corrupt is None

        cfg_all = get_cfg(overrides={**base, "fce_augment": "all"})
        ds_val = build_yolo_dataset(cfg_all, str(img_dir), 2, data, mode="val")
        assert ds_val._fce_corrupt is None

        # Active stages hook before Mosaic (not inside ds.transforms)
        for stage in ("lowlight", "radiation", "all"):
            cfg = get_cfg(overrides={**base, "fce_augment": stage})
            ds = build_yolo_dataset(cfg, str(img_dir), 2, data, mode="train")
            assert isinstance(ds._fce_corrupt, FCECorrupt) and ds._fce_corrupt.stage == stage
            assert all(not isinstance(t, FCECorrupt) for t in ds.transforms.transforms)

            # One __getitem__ with mosaic=1.0 must invoke _fce_corrupt independently for all 4 source images
            with patch.object(ds._fce_corrupt, "apply_image", wraps=ds._fce_corrupt.apply_image) as spy:
                sample = ds[0]
            assert spy.call_count == 4, (stage, spy.call_count)
            assert tuple(sample["img"].shape) == (3, 64, 64)
            assert "masks" in sample and sample["masks"].ndim == 3

            # After close_mosaic, hook survives and runs exactly once per single image
            ds.close_mosaic(cfg)
            assert isinstance(ds._fce_corrupt, FCECorrupt) and ds._fce_corrupt.stage == stage
            with patch.object(ds._fce_corrupt, "apply_image", wraps=ds._fce_corrupt.apply_image) as spy:
                single = ds[0]
            assert spy.call_count == 1, (stage, spy.call_count)
            assert tuple(single["img"].shape) == (3, 64, 64)

        # Verify border padding stays clean gray (114) when full_noise fires BEFORE Mosaic/LetterBox
        cfg_pad = get_cfg(overrides={**base, "fce_augment": "all", "mosaic": 0.0})
        ds_pad = build_yolo_dataset(cfg_pad, str(img_dir), 2, data, mode="train")
        with _forced("full_noise"):
            sample = ds_pad[0]
        # 96x64 letterboxed into 64x64 puts clean gray bars at top and bottom rows
        img_chw = sample["img"].numpy()
        assert (img_chw[:, 0, :] == 114).all() and (img_chw[:, -1, :] == 114).all()


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:
                failed += 1
                print(f"FAIL {name}: {e!r}")
    print(f"\n{'FAILED' if failed else 'PASSED'}: {failed} failure(s)")
    sys.exit(1 if failed else 0)
