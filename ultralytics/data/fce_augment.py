# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Pixel-only training corruptions for FCE-YOLO: lighting, sensor noise, and radiation-like artifacts.

``FCECorrupt`` draws one branch per single source image before Mosaic stitching (hooked in
``YOLODataset.update_labels_info``), updates ``labels["img"]`` without mutating the input array, and leaves bounding
boxes, polygons, and masks untouched so detection and segmentation share zero-drift labels.

Branches and per-image probabilities (Scheme B, agreed 2026-12-28):

- ``lowlight`` group (40%): ``brighten`` 4% (gain 1.10-1.22, gamma 0.80-0.90), ``dim`` 9% (gain 0.78-0.88,
  gamma 1.05-1.15), ``dark`` 9% (gain 0.60-0.70, gamma 1.26-1.38; downgraded to ``dim`` when object mean gray is
  below ``DARK_FLOOR``), ``shadow`` 9% (mild dimming times a smooth random shadow), and ``sensor_noise`` 9% (dimming
  plus Poisson-Gaussian noise).
- ``radiation`` group (30%): ``full_noise`` 25% (per-channel Gaussian grain sigma 15-35 plus 1%-3% single-pixel
  bright spots in [90, 255]), ``lines`` 5%/3 (3 thin saturated bars), ``bars`` 5%/3 (2 thick saturated bars;
  switches to ``lines`` when the smallest instance side is below ``SMALL_OBJ_SIDE`` scaled to image height), and
  ``dark_noise`` 5%/3 (dimming, sensor noise, then medium per-channel grain).

``all`` enables both groups (30% pass-through). Pixel dimensions are defined at ``REFERENCE_HEIGHT`` and scale with
the image height. Random draws use the global NumPy RNG so training seeds reproduce the augmentation.
"""

from __future__ import annotations

import cv2
import numpy as np

from ultralytics.data.augment import BaseTransform
from ultralytics.utils.instance import Instances

__all__ = ("FCECorrupt",)

STAGES = ("none", "lowlight", "radiation", "all")
# branch name: (group, probability per training image)
BRANCHES: dict[str, tuple[str, float]] = {
    "brighten": ("lowlight", 0.04),
    "dim": ("lowlight", 0.09),
    "dark": ("lowlight", 0.09),
    "shadow": ("lowlight", 0.09),
    "sensor_noise": ("lowlight", 0.09),
    "full_noise": ("radiation", 0.25),
    "lines": ("radiation", 0.05 / 3),
    "bars": ("radiation", 0.05 / 3),
    "dark_noise": ("radiation", 0.05 / 3),
}
DARK_FLOOR = 25.0  # mean gray of instances below which heavy dimming is downgraded to mild dimming
SMALL_OBJ_SIDE = 130.0  # shortest instance side (at REFERENCE_HEIGHT) below which thick bars switch to thin lines
REFERENCE_HEIGHT = 720  # image height at which pixel-sized parameters were calibrated


def _to_u8(img: np.ndarray) -> np.ndarray:
    """Scale a float image in [0, 1] back to uint8."""
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def _tone(img: np.ndarray, gain: float, gamma: float) -> np.ndarray:
    """Apply gain and gamma uniformly across channels in [0, 1] float32 space."""
    return gain * (img.astype(np.float32) / 255.0) ** gamma


def _boxes_xyxy(instances: Instances, w: int, h: int) -> np.ndarray:
    """Copy instance boxes as pixel xyxy without modifying ``instances``."""
    raw = np.asarray(instances.bboxes, dtype=np.float32).reshape(-1, 4).copy()
    if len(raw) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    boxes = Instances(raw, bbox_format="xywh", normalized=instances.normalized)
    boxes.denormalize(w, h)
    boxes.convert_bbox("xyxy")
    return boxes.bboxes


def _object_gray(img: np.ndarray, boxes: np.ndarray) -> float:
    """Return mean grayscale value inside instance boxes, or across the whole image if empty."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=bool)
    for x0, y0, x1, y1 in np.rint(boxes).astype(int):
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return float(gray[mask].mean() if mask.any() else gray.mean())


def _sensor_noise(img: np.ndarray, gain: float, gamma: float) -> np.ndarray:
    """Dim image and add Poisson-Gaussian sensor noise in [0, 1] float32 space."""
    z = _tone(img, gain, gamma)
    gray = np.clip(cv2.cvtColor(z, cv2.COLOR_BGR2GRAY), 0.0, None)
    noise = np.random.poisson(gray * 650.0) / 650.0 - gray + np.random.normal(0.0, 1.6 / 255.0, gray.shape)
    return z + noise[..., None].astype(np.float32)


def _full_noise(img: np.ndarray, sigma: float | None = None, impulse: float | None = None) -> np.ndarray:
    """Add per-channel Gaussian grain and single-pixel bright spots to a uint8 image."""
    sigma = float(np.random.uniform(15.0, 35.0)) if sigma is None else float(sigma)
    impulse = float(np.random.uniform(0.01, 0.03)) if impulse is None else float(impulse)
    out = np.clip(np.rint(img.astype(np.float32) + np.random.normal(0.0, sigma, img.shape)), 0, 255).astype(np.uint8)
    n = round(impulse * out.shape[0] * out.shape[1])
    if n > 0:
        ys = np.random.randint(0, out.shape[0], n)
        xs = np.random.randint(0, out.shape[1], n)
        out[ys, xs] = np.random.randint(90, 256, (n, 1))
    return out


def _bar(
    img: np.ndarray,
    boxes: np.ndarray,
    thick: tuple[float, float],
    span: tuple[float, float],
    cross: bool,
) -> dict:
    """Draw one saturated bar into ``img`` in place and return its geometry dict.

    Args:
        img (np.ndarray): uint8 image modified in place.
        boxes (np.ndarray): Instance boxes in pixel xyxy, shape (N, 4).
        thick (tuple[float, float]): Bar thickness range in pixels at ``REFERENCE_HEIGHT``.
        span (tuple[float, float]): Bar length range as a fraction of width or height.
        cross (bool): If True and instances exist, force the bar to intersect a random instance.

    Returns:
        (dict): Bar parameters (``horizontal``, ``thickness``, ``length``, ``xywh``, ``value``).
    """
    h, w = img.shape[:2]
    sides = float((boxes[:, 2:4] - boxes[:, :2]).min()) if len(boxes) else float(h)
    cap = max(1, int(0.1 * sides))
    horizontal = bool(np.random.random() < 0.7)
    along, across = (w, h) if horizontal else (h, w)
    t = max(1, min(round(np.random.uniform(*thick) * h / REFERENCE_HEIGHT), cap, across))
    length = max(1, min(along, int(np.random.uniform(*span) * along)))
    if cross and len(boxes):
        x0, y0, x1, y1 = boxes[np.random.randint(len(boxes))]
        a0, a1, b0, b1 = (x0, x1, y0, y1) if horizontal else (y0, y1, x0, x1)
        center = np.random.uniform(b0, b1)
        start = int(np.clip((a0 + a1) / 2.0 - np.random.uniform(0.35, 0.65) * length, 0, along - length))
    else:
        center = np.random.uniform(t / 2.0, across - t / 2.0)
        start = int(np.random.randint(0, along - length + 1))
    offset = int(np.clip(np.rint(center - t / 2.0), 0, across - t))
    value = int(np.random.randint(235, 256))
    if horizontal:
        img[offset : offset + t, start : start + length] = value
        rect = (start, offset, length, t)
    else:
        img[start : start + length, offset : offset + t] = value
        rect = (offset, start, t, length)
    return {"horizontal": horizontal, "thickness": t, "length": length, "xywh": rect, "value": value}


def _brighten_branch(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Apply mild brightening to cover brighter or mildly overexposed scenes."""
    return _to_u8(_tone(img, np.random.uniform(1.10, 1.22), np.random.uniform(0.80, 0.90)))


def _dim_branch(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Apply mild dimming uniformly across channels."""
    return _to_u8(_tone(img, np.random.uniform(0.78, 0.88), np.random.uniform(1.05, 1.15)))


def _dark_branch(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Apply heavy dimming uniformly across channels."""
    return _to_u8(_tone(img, np.random.uniform(0.60, 0.70), np.random.uniform(1.26, 1.38)))


def _shadow_branch(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Apply mild dimming multiplied by a smooth Gaussian shadow field."""
    h, w = img.shape[:2]
    s = h / REFERENCE_HEIGHT
    x = (np.arange(w, dtype=np.float32) - np.random.uniform(0.25 * w, 0.75 * w)) / (330.0 * s)
    y = (np.arange(h, dtype=np.float32) - np.random.uniform(0.30 * h, 0.70 * h)) / (270.0 * s)
    field = 1.0 - np.random.uniform(0.35, 0.55) * np.exp(-(x[None] ** 2 + y[:, None] ** 2) / 2.0)
    return _to_u8(_tone(img, 0.90, 1.06) * field[..., None])


def _sensor_noise_branch(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Apply dimming followed by Poisson-Gaussian sensor noise."""
    return _to_u8(_sensor_noise(img, np.random.uniform(0.74, 0.82), np.random.uniform(1.08, 1.16)))


def _lines_branch(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Draw 3 thin saturated lines, the first crossing a random instance."""
    out = img.copy()
    for i in range(3):
        _bar(out, boxes, (1.0, 3.0), (0.6, 1.0), cross=(i == 0))
    return out


def _bars_branch(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Draw 2 thick saturated bars, falling back to thin lines for small objects."""
    if len(boxes):
        min_side = float((boxes[:, 2:4] - boxes[:, :2]).min())
        if min_side < SMALL_OBJ_SIDE * img.shape[0] / REFERENCE_HEIGHT:
            return _lines_branch(img, boxes)
    out = img.copy()
    for i in range(2):
        _bar(out, boxes, (6.0, 14.0), (0.15, 0.4), cross=(i == 0))
    return out


def _dark_noise_branch(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Apply dimming, sensor noise, and medium per-channel grain with bright pixels."""
    grain = _to_u8(_sensor_noise(img, 0.75, 1.15))
    return _full_noise(grain, np.random.uniform(20.0, 30.0), np.random.uniform(0.015, 0.025))


def _full_noise_branch(img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Apply full-frame per-channel Gaussian grain and single-pixel bright spots."""
    return _full_noise(img)


# branch name: pure function taking (uint8 BGR img, pixel xyxy boxes) -> new uint8 img
BRANCH_FN = {
    "brighten": _brighten_branch,
    "dim": _dim_branch,
    "dark": _dark_branch,
    "shadow": _shadow_branch,
    "sensor_noise": _sensor_noise_branch,
    "lines": _lines_branch,
    "bars": _bars_branch,
    "dark_noise": _dark_noise_branch,
    "full_noise": _full_noise_branch,
}


class FCECorrupt(BaseTransform):
    """Apply one pixel-only corruption per single source image before Mosaic stitching.

    Attributes:
        stage (str): Active branch group: ``lowlight``, ``radiation``, or ``all``.

    Methods:
        apply_image: Pick and apply a branch to ``labels["img"]`` without mutating the source array or labels.
    """

    def __init__(self, stage: str = "all") -> None:
        """Initialize the corruption transform.

        Args:
            stage (str): Branch group to enable: ``lowlight``, ``radiation``, or ``all``.

        Raises:
            ValueError: If ``stage`` is not a valid active stage name.
        """
        if stage not in STAGES[1:]:
            raise ValueError(f"Invalid fce_augment stage '{stage}'. Valid options are {STAGES[1:]}")
        self.stage = stage

    def apply_image(self, labels: dict, params: dict | None = None) -> dict:
        """Pick and apply one corruption branch to ``labels["img"]``.

        Args:
            labels (dict): Sample dictionary containing ``"img"`` and optionally ``"instances"``.
            params (dict | None): Unused, kept for the ``BaseTransform`` interface.

        Returns:
            (dict): Updated ``labels`` dictionary with ``"img"`` replaced when a branch is applied.
        """
        img = labels.get("img")
        if img is None or img.ndim != 3 or img.shape[-1] != 3 or img.dtype != np.uint8:
            return labels
        branch = self._pick()
        if branch is None:
            return labels
        h, w = img.shape[:2]
        instances = labels.get("instances")
        boxes = _boxes_xyxy(instances, w, h) if instances is not None else np.zeros((0, 4), dtype=np.float32)
        if branch == "dark" and _object_gray(img, boxes) < DARK_FLOOR:
            branch = "dim"
        labels["img"] = BRANCH_FN[branch](img, boxes)
        return labels

    def _pick(self) -> str | None:
        """Draw one branch name according to ``BRANCHES`` probabilities, or None to pass through."""
        r, cumulative = float(np.random.random()), 0.0
        for name, (group, p) in BRANCHES.items():
            if self.stage in ("all", group):
                cumulative += p
                if r < cumulative:
                    return name
        return None
