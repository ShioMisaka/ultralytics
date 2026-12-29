# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Offline evaluation of single-target FCE instance segmentation on a held-out split."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import partial
from hashlib import blake2s
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import TYPE_CHECKING, Any, NamedTuple, cast
from unittest.mock import patch

import cv2
import numpy as np

if TYPE_CHECKING:
    from ultralytics.engine.results import Results

CONF = 0.25
MATCH_IOU = 0.50
BOUNDARY_PX = 2
SEED = 20261228
WARMUP, REPEATS = 5, 20
SCENARIOS = ("dark", "shadow", "full_noise_medium", "full_noise_heavy", "lines", "bars", "dark_noise")
AP_FIELDS = tuple(f"{kind}_{metric}" for kind in ("box", "mask") for metric in ("precision", "recall", "map50", "map"))
MASK_FIELDS = ("mask_iou", "dice", "boundary_f1")
SUMMARY_FIELDS = (
    "n_images",
    "n_matched",
    "n_missed",
    "n_predictions",
    "n_false_positives",
    "n_images_with_fp",
    "recall",
    "miss_rate",
    "precision",
    "fp_per_image",
    "fp_image_rate",
    *MASK_FIELDS,
    *(f"{key}_matched" for key in MASK_FIELDS),
)
IMAGE_FIELDS = (
    "stem",
    "split",
    "scenario",
    "class_id",
    "short_side",
    "size_bin",
    "seed",
    "params",
    "matched",
    "missed",
    "n_predictions",
    "n_false_positives",
    "match_conf",
    "best_same_class_iou",
    *MASK_FIELDS,
    "failure_reason",
    "prediction_path",
    "failure_path",
)


class Sample(NamedTuple):
    """Source JPEG and its single normalized exterior polygon, with manifest metadata."""

    path: Path
    class_id: int
    short_side: float
    polygon: np.ndarray

    @property
    def size_bin(self) -> str:
        """Return the split protocol's scale bin from the rounded original short side."""
        side = round(self.short_side)
        return "small" if side < 130 else "medium" if side < 250 else "large"


def _samples(root: Path, manifest: Path, split: str) -> list[Sample]:
    """Join the manifest and JPEGs one-to-one and validate the YOLO polygons."""
    images = {p.stem: p for p in sorted((root / "images" / split).glob("*.jpg")) if p.is_file()}
    meta = {}
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"stem", "split", "short_side", "class_id"}.issubset(rows.fieldnames or []):
            raise ValueError(f"Missing required manifest columns: {manifest}")
        for row in rows:
            if row["split"] != split:
                continue
            stem = row["stem"]
            if not stem or stem in meta:
                raise ValueError(f"Empty or duplicate stem in {split} manifest: {stem!r}")
            side, cls = float(row["short_side"]), int(row["class_id"])
            if not np.isfinite(side) or side <= 0 or cls < 0:
                raise ValueError(f"Invalid short_side or class_id for {stem}")
            meta[stem] = cls, side
    if not images or images.keys() != meta.keys():
        raise ValueError(
            f"{split} JPEG/manifest mismatch: no manifest={sorted(images.keys() - meta.keys())}, "
            f"no JPEG={sorted(meta.keys() - images.keys())}, JPEG count={len(images)}"
        )

    samples = []
    for stem, path in images.items():
        label = root / "labels" / split / f"{stem}.txt"
        lines = [line.split() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(lines) != 1 or len(lines[0]) < 7 or len(lines[0]) % 2 != 1:
            raise ValueError(f"Expected exactly one YOLO segmentation polygon: {label}")
        (cls, side), (label_cls, *coords) = meta[stem], lines[0]
        polygon = np.array(coords, dtype=np.float64).reshape(-1, 2)
        if float(label_cls) != cls or not np.all((0 <= polygon) & (polygon <= 1)):
            raise ValueError(f"Label class disagrees with manifest or coordinates are not normalized: {label}")
        if cv2.contourArea(polygon.astype(np.float32)) <= 0:
            raise ValueError(f"Degenerate polygon: {label}")
        samples.append(Sample(path, cls, side, polygon))
    return samples


def _target(sample: Sample, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize the exterior at original resolution and return the float pixel bounding box."""
    h, w = shape
    polygon = sample.polygon * (w, h)
    box = np.concatenate((polygon.min(axis=0), polygon.max(axis=0))).astype(np.float32)[None, :]
    points = np.clip(np.rint(polygon), 0, (w - 1, h - 1)).astype(np.int32)
    mask = cv2.fillPoly(np.zeros(shape, np.uint8), [points], 1)
    return mask, box


def _exterior(mask: np.ndarray) -> np.ndarray:
    """Fill holes without dropping any disconnected exterior components."""
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros(mask.shape, np.uint8), contours, -1, 1, cv2.FILLED)


def _boundary_f1(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute symmetric boundary F1 using an inclusive two-pixel Euclidean tolerance."""
    kernel = np.ones((3, 3), np.uint8)
    a, b = [mask - cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) for mask in (pred, target)]
    if not a.any() or not b.any():
        return 0.0
    da, db = [cv2.distanceTransform(1 - edge, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) for edge in (a, b)]
    precision = float(np.mean(db[a != 0] <= BOUNDARY_PX))
    recall = float(np.mean(da[b != 0] <= BOUNDARY_PX))
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _score(result, target: np.ndarray, class_id: int) -> dict:
    """Match one same-class exterior by highest mask IoU, breaking ties by confidence."""
    n = len(result.boxes)
    row: dict[str, Any] = dict.fromkeys(MASK_FIELDS, 0.0)
    row.update(matched=0, missed=1, n_predictions=n, n_false_positives=n, match_conf=None, best_same_class_iou=None)
    if not n or result.masks is None:
        return row
    cls = result.boxes.cls.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    best = None
    target_area = int(target.sum())
    for i in np.flatnonzero(cls == class_id):
        raw = result.masks.data[i].cpu().numpy()
        if raw.shape != target.shape:
            raise ValueError(f"Expected source-size retina mask {target.shape}, got {raw.shape}")
        mask = _exterior(raw)
        intersection = int(np.count_nonzero(mask & target))
        area = int(mask.sum()) + target_area
        iou = intersection / (area - intersection)
        rank = iou, float(conf[i])
        if best is None or rank > best[0]:
            best = rank, mask, 2 * intersection / area
    if best is not None:
        (iou, confidence), mask, dice = best
        row["best_same_class_iou"] = iou
        if iou >= MATCH_IOU:
            row.update(
                matched=1,
                missed=0,
                n_false_positives=n - 1,
                match_conf=confidence,
                mask_iou=iou,
                dice=dice,
                boundary_f1=_boundary_f1(mask, target),
            )
    return row


def _summarize(rows: list[dict]) -> dict:
    """Report all-sample and conditional-on-match means with explicit denominators."""
    n, matched = len(rows), [row for row in rows if row["matched"]]
    m = len(matched)
    predictions = sum(row["n_predictions"] for row in rows)
    fp = predictions - m
    fp_images = sum(row["n_false_positives"] > 0 for row in rows)
    return {
        "n_images": n,
        "n_matched": m,
        "n_missed": n - m,
        "n_predictions": predictions,
        "n_false_positives": fp,
        "n_images_with_fp": fp_images,
        "recall": m / n,
        "miss_rate": (n - m) / n,
        "precision": m / predictions if predictions else None,
        "fp_per_image": fp / n,
        "fp_image_rate": fp_images / n,
        **{key: mean(row[key] for row in rows) for key in MASK_FIELDS},
        **{f"{key}_matched": mean(row[key] for row in matched) if matched else None for key in MASK_FIELDS},
    }


def _degrade(img: np.ndarray, box: np.ndarray, stem: str, scenario: str) -> tuple[np.ndarray, int, dict]:
    """Apply the existing pixel primitives using an independent stable seed for each stem/scenario."""
    from ultralytics.data import fce_augment as aug

    seed = int.from_bytes(blake2s(f"{SEED}:{scenario}:{stem}".encode(), digest_size=4).digest(), "little")
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        params: dict[str, Any] = {"applied": scenario}
        if scenario == "dark":
            gray = aug._object_gray(img, box)
            dim = gray < aug.DARK_FLOOR
            gain_range, gamma_range = ((0.78, 0.88), (1.05, 1.15)) if dim else ((0.60, 0.70), (1.26, 1.38))
            gain = float(np.random.uniform(*gain_range))
            gamma = float(np.random.uniform(*gamma_range))
            params.update(applied="dim" if dim else "dark", gain=gain, gamma=gamma, object_gray=gray)
            out = aug._to_u8(aug._tone(img, gain, gamma))
        elif scenario == "shadow":
            h, w = img.shape[:2]
            # The branch accepts no parameters; replay its three draws on an independent RNG for the audit trail.
            rng = np.random.RandomState(seed)
            params.update(
                gain=0.90,
                gamma=1.06,
                center_x=rng.uniform(0.25 * w, 0.75 * w),
                center_y=rng.uniform(0.30 * h, 0.70 * h),
                depth=rng.uniform(0.35, 0.55),
                sigma_x=330 * h / aug.REFERENCE_HEIGHT,
                sigma_y=270 * h / aug.REFERENCE_HEIGHT,
            )
            out = aug.BRANCH_FN["shadow"](img, box)
        elif scenario in ("lines", "bars"):
            small = float((box[:, 2:] - box[:, :2]).min()) < aug.SMALL_OBJ_SIDE * img.shape[0] / aug.REFERENCE_HEIGHT
            lines = scenario == "lines" or small
            count, thick, span = (3, (1.0, 3.0), (0.6, 1.0)) if lines else (2, (6.0, 14.0), (0.15, 0.4))
            out = img.copy()
            params.update(
                applied="lines" if lines else "bars",
                artifacts=[aug._bar(out, box, thick, span, cross=i == 0) for i in range(count)],
            )
        else:
            if scenario == "dark_noise":
                out = aug._to_u8(aug._sensor_noise(img, 0.75, 1.15))
                sigma, impulse = float(np.random.uniform(20, 30)), float(np.random.uniform(0.015, 0.025))
                params.update(gain=0.75, gamma=1.15, poisson_scale=650, read_sigma=1.6)
            else:
                sigma, impulse = {"full_noise_medium": (25.0, 0.02), "full_noise_heavy": (45.0, 0.05)}[scenario]
                out = img
            params.update(sigma=sigma, impulse=impulse, impulse_value_range=[90, 255])
            out = aug._full_noise(out, sigma, impulse)
        return out, seed, params
    finally:
        np.random.set_state(state)


def _write_csv(path: Path, fields: tuple, rows: list[dict]) -> None:
    """Write a CSV with a stable header and empty cells for undefined values."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: dict) -> None:
    """Write strict JSON without non-finite float values."""
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _write_image(path: Path, image: np.ndarray) -> None:
    """Write the illustration, including on Windows paths with non-ASCII characters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, pixels = cv2.imencode(".jpg", image)
    if not ok:
        raise OSError(f"Could not encode {path}")
    path.write_bytes(pixels.tobytes())


def _clean_val(model, data: Path, samples: list[Sample], out: Path, split: str, imgsz: int, device: str, batch: int):
    """Run the standard segmentation validator on the exact JPEG set without downloads or source writes."""
    from ultralytics.data import dataset, utils
    from ultralytics.data.base import BaseDataset
    from ultralytics.engine import validator
    from ultralytics.models.yolo.detect import val as detect_val
    from ultralytics.utils import plotting
    from ultralytics.utils.patches import imread

    paths = [str(sample.path) for sample in samples]
    counts = Counter(sample.class_id for sample in samples)

    def local_dataset(path, split=""):
        config = utils.check_det_dataset(path, autodownload=False, split=split)
        if config["channels"] != 3 or config["names"] != model.names or not counts.keys() <= config["names"].keys():
            raise ValueError("Expected a three-channel dataset with class IDs/names matching the checkpoint")
        config[split] = paths  # only the same JPEGs used for predict; do not enumerate unrelated files
        return config

    def read_jpeg(ds, i):
        # Bypass preexisting .npy image caches; upstream may rewrite or unlink them on a cache error.
        source = ds.im_files[i]
        if (img := imread(source, flags=ds.cv2_flag)) is None:
            raise ValueError(f"Cannot decode {source}")
        return img

    def keep_cache_in_memory(_prefix, _path, cache, version):
        cache["version"] = version  # save_dataset_cache_file also sets this key for the in-memory caller

    sync_plot = partial(cast(Any, plotting.plot_images), threaded=False)
    with ExitStack() as stack:
        for override in (
            patch.object(validator, "check_det_dataset", local_dataset),
            patch.object(utils, "check_font", _local_font),
            patch.object(plotting, "plot_images", sync_plot),
            patch.object(detect_val, "plot_images", sync_plot),
            patch.object(dataset, "load_dataset_cache_file", side_effect=FileNotFoundError),
            patch.object(dataset, "save_dataset_cache_file", keep_cache_in_memory),
            patch.object(BaseDataset, "_load_source", read_jpeg),
        ):
            stack.enter_context(override)
        metrics = model.val(
            data=str(data),
            split=split,
            imgsz=imgsz,
            batch=batch,
            device=device,
            workers=0,
            plots=True,
            project=str(out),
            name="plots",
            exist_ok=True,
            conf=0.001,
            iou=0.7,
            quantize=None,
            cache=False,
            tile=False,
            augment=False,
            save_json=False,
            save_txt=False,
        )
    if list(metrics.nt_per_class) != [counts[c] for c in range(len(model.names))]:
        raise ValueError("Clean validation did not score the same labeled split as the manifest")
    ap = dict(zip(AP_FIELDS, map(float, metrics.mean_results())))
    by_class = {
        int(c): dict(zip(AP_FIELDS, map(float, metrics.class_result(i)))) for i, c in enumerate(metrics.ap_class_index)
    }
    _write_csv(
        out / "per_class.csv",
        ("class_id", "class_name", "n_images", *AP_FIELDS),
        [
            {
                "class_id": c,
                "class_name": name,
                "n_images": counts[c],
                **by_class.get(c, dict.fromkeys(AP_FIELDS, 0.0 if counts[c] else None)),
            }
            for c, name in model.names.items()
        ],
    )
    return ap


def _predict(model, image: np.ndarray, imgsz: int, device: str) -> Results:
    """Use the same batch-one predictor settings for scoring and timing."""
    results = model.predict(
        image,
        imgsz=imgsz,
        device=device,
        batch=1,
        conf=CONF,
        retina_masks=True,
        rect=False,
        quantize=None,
        tile=False,
        augment=False,
        save=False,
        verbose=False,
    )
    return cast("Results", results[0])


def _speed(model, image: np.ndarray, imgsz: int, device: str, params: int, gflops: float | None) -> dict:
    """Time batch-one FP32 on the requested device only, including separate processing stages."""
    import torch

    from ultralytics.utils.torch_utils import get_cpu_info, select_device

    selected = select_device(device, verbose=False)
    cuda = selected.type == "cuda"
    for _ in range(WARMUP):
        _predict(model, image, imgsz, device)
    if cuda:
        torch.cuda.synchronize(selected)
    stages = defaultdict(list)
    for _ in range(REPEATS):
        start = perf_counter()
        result = _predict(model, image, imgsz, device)
        if cuda:
            torch.cuda.synchronize(selected)
        stages["predict_ms"].append((perf_counter() - start) * 1_000)
        for stage in ("preprocess", "inference", "postprocess"):
            elapsed = result.speed.get(stage)
            if elapsed is None:
                raise RuntimeError(f"Missing {stage} timing")
            stages[f"{stage}_ms"].append(float(elapsed))
    timing = {key: mean(values) for key, values in stages.items()}
    timing["hardware"] = torch.cuda.get_device_name(selected) if cuda else get_cpu_info()
    return {
        "batch": 1,
        "imgsz": imgsz,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "precision": "fp32",
        "device": str(selected),
        "inference_ms": timing["inference_ms"],
        "params": params,
        "gflops": gflops,
        "cpu_threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
        "gpu": timing if cuda else None,
        "cpu": None if cuda else timing,
    }


def _local_font(_name):
    """Use Matplotlib's bundled font without consulting an asset server."""
    from matplotlib import font_manager

    return font_manager.findfont("DejaVu Sans")


def _read_image(path: Path) -> np.ndarray:
    """Read an upright JPEG, failing instead of silently dropping the sample."""
    from ultralytics.utils.patches import imread

    image = imread(path)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def _score_image(
    model, sample: Sample, image: np.ndarray, out: Path, split: str, imgsz: int, device: str, scenarios: tuple[str, ...]
) -> list[dict]:
    """Collect one set of paired scores and visualizations for a source image."""
    target, box = _target(sample, image.shape[:2])
    rows = []
    for scenario in scenarios:
        clean = scenario == "clean"
        degraded, seed, spec = (image, None, {}) if clean else _degrade(image, box, sample.path.stem, scenario)
        result = _predict(model, degraded, imgsz, device)
        row = _score(result, target, sample.class_id)
        reasons = [
            name
            for name, condition in (
                ("miss", row["missed"]),
                ("fp", row["n_false_positives"]),
                ("low_iou", row["matched"] and row["mask_iou"] < 0.75),
            )
            if condition
        ]
        prediction = Path("predictions") / sample.path.name if clean else None
        failure = Path("failures") / scenario / sample.path.name if reasons else None
        if prediction or failure:
            plotted = result.plot()
            if prediction:
                _write_image(out / prediction, plotted)
            if failure:
                contours, _ = cv2.findContours(target, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(plotted, contours, -1, (0, 255, 0), 2)
                _write_image(out / failure, plotted)
        rows.append(
            dict(
                stem=sample.path.stem,
                split=split,
                scenario=scenario,
                class_id=sample.class_id,
                short_side=sample.short_side,
                size_bin=sample.size_bin,
                seed=seed,
                params=json.dumps(spec, sort_keys=True),
                failure_reason="+".join(reasons),
                prediction_path=prediction.as_posix() if prediction else None,
                failure_path=failure.as_posix() if failure else None,
                **row,
            )
        )
    return rows


def _evaluate(
    weights: Path,
    data: Path,
    samples: list[Sample],
    out: Path,
    split: str,
    imgsz: int,
    device: str,
    batch: int,
    robustness: bool,
) -> dict:
    """Run evaluation after local paths and labels have been checked."""
    from ultralytics import YOLO
    from ultralytics.utils import checks, plotting
    from ultralytics.utils.events import events
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    with ExitStack() as stack:
        stack.enter_context(patch.object(events, "enabled", False))
        stack.enter_context(patch.object(checks, "AUTOINSTALL", False))
        stack.enter_context(patch.object(plotting, "check_font", _local_font))
        model = YOLO(str(weights))
        if model.task != "segment":
            raise ValueError(f"Expected an instance-segmentation checkpoint: {weights}")
        # This fork defaults to external NMS. Keep both val and predict on YOLO26's native one-to-one head.
        nms_free = bool(getattr(model.model, "yaml", {}).get("end2end"))
        if nms_free:
            model.overrides["nms"] = False
        params = get_num_params(model.model)
        gflops = float(get_flops(model.model, imgsz)) or None  # upstream reports 0 if profiling is unavailable
        ap = _clean_val(model, data, samples, out, split, imgsz, device, batch)
        scenarios = ("clean", *SCENARIOS) if robustness else ("clean",)
        rows = []
        speed_image = _read_image(samples[0].path)
        for i, sample in enumerate(samples):
            image = _read_image(sample.path) if i else speed_image
            rows.extend(_score_image(model, sample, image, out, split, imgsz, device, scenarios))
        speed = _speed(model, speed_image, imgsz, device, params, gflops)

    grouped, strata = defaultdict(list), defaultdict(list)
    for row in rows:
        scenario, cls, size = (row[key] for key in ("scenario", "class_id", "size_bin"))
        grouped[scenario].append(row)
        for key in ((cls, "all"), ("all", size), (cls, size)):
            strata[(scenario, *key)].append(row)
    _write_csv(out / "per_image.csv", IMAGE_FIELDS, rows)
    _write_csv(
        out / "robustness.csv",
        ("scenario", *SUMMARY_FIELDS),
        [{"scenario": scenario, **_summarize(part)} for scenario, part in grouped.items()],
    )
    _write_csv(
        out / "by_class_size.csv",
        ("scenario", "class_id", "size_bin", *SUMMARY_FIELDS),
        [
            {"scenario": scenario, "class_id": cls, "size_bin": size, **_summarize(part)}
            for (scenario, cls, size), part in strata.items()
        ],
    )
    _write_json(out / "speed.json", {**speed, "stem": samples[0].path.stem})
    metrics = {
        "split": split,
        "conf": CONF,
        "match_iou": MATCH_IOU,
        "boundary_tolerance_px": BOUNDARY_PX,
        "robustness": robustness,
        "robustness_base_seed": SEED,
        "weight_bytes": weights.stat().st_size,
        "nms_free": nms_free,
        **ap,
        **_summarize(grouped["clean"]),
        **{key: speed[key] for key in ("params", "gflops", "inference_ms", "device", "imgsz")},
    }
    _write_json(out / "metrics.json", metrics)
    return metrics


def _dataset_root(data: Path, split: str) -> Path:
    """Use the sibling layout or the training queue's explicitly absolute dataset view."""
    if (data.parent / "images" / split).is_dir():
        return data.parent
    import yaml

    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    root = config.get("path") if isinstance(config, dict) else None
    return Path(root) if isinstance(root, str) and Path(root).is_absolute() else data.parent


def evaluate(
    weights: Path,
    data: Path,
    manifest: Path,
    out: Path,
    split: str,
    imgsz: int,
    device: str,
    batch: int,
    robustness: bool = True,
) -> dict:
    """Evaluate a local segmentation checkpoint and write one val or test report.

    Mask matching uses the highest same-class exterior IoU at conf >= .25 and IoU >= .50. Every unmatched prediction
    counts as a false positive. Misses score zero in all-sample mask means; conditional means are undefined (JSON null,
    blank CSV) when nothing matches. This fixed-confidence protocol is distinct from clean Ultralytics AP.

    Args:
        weights (Path): Existing local segmentation checkpoint (.pt).
        data (Path): Absolute local data.yaml, next to images/ and labels/.
        manifest (Path): CSV containing stem, split, short_side (pixels), and class_id.
        out (Path): Output directory for this specific task and split; use a fresh directory per run.
        split (str): Either 'val' or 'test'.
        imgsz (int): Model image size.
        device (str): Ultralytics evaluation device.
        batch (int): Batch size for clean validation; fixed-confidence prediction and timing use batch one.
        robustness (bool): Evaluate the same samples under each seeded synthetic condition when true.

    Returns:
        (dict): Flat clean metrics plus metadata and benchmark results, also saved as metrics.json.
    """
    if split not in {"val", "test"} or imgsz < 1 or batch < 1:
        raise ValueError("Expected split='val' or 'test' and positive imgsz and batch")
    weights = weights.resolve()
    if not weights.is_file() or weights.suffix.lower() != ".pt":
        raise FileNotFoundError(f"Expected local .pt checkpoint: {weights}")
    if not data.is_absolute() or data.suffix.lower() not in {".yaml", ".yml"} or not data.is_file():
        raise ValueError(f"Expected an existing absolute path to data.yaml: {data}")
    out, root = out.resolve(), _dataset_root(data, split)
    if out == root.resolve() or any(out.is_relative_to((root / name).resolve()) for name in ("images", "labels")):
        raise ValueError("The report directory must not overwrite the dataset")
    samples = _samples(root, manifest, split)
    out.mkdir(parents=True, exist_ok=True)
    # Set offline mode before the first Ultralytics import (initialization otherwise checks DNS).
    with patch.dict(os.environ, YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false"):
        return _evaluate(weights, data, samples, out, split, imgsz, device, batch, robustness)
