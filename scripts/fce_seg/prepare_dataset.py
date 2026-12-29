# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Frozen 250126 outer-contour split. Never pass the annotation master to a training loader."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

# Candidate trajectory groups, NOT confirmed stereo synchronization. Keep near-identical square 6/32 together.
# Tuples give the inclusive end index in the first half, group ID and assignment. The second half inherits it.
GROUPS = {
    "circle": (
        (14, "center", "train"),
        (18, "center", "train"),
        (23, "offset", "test"),
        (28, "upper", "val"),
        (30, "lower", "train"),
        (33, "left", "train"),
        (35, "right", "train"),
    ),
    "square": (
        (11, "center", "train"),
        (15, "left", "train"),
        (21, "offset", "test"),
        (25, "upper", "val"),
        (29, "lower", "train"),
        (32, "center", "train"),
    ),
}
FINGERPRINT = "b8bef64d263a17cb8e792325c378762866b9d8b0b1ebec46d98509646786d967"


def _assignments():
    for class_id, (label, groups) in enumerate(GROUPS.items()):
        half = groups[-1][0]
        for index in range(1, 2 * half + 1):
            stem = f"{label}_{index:04d}"
            if stem == "square_0013":
                continue
            pos = (index - 1) % half + 1
            group, split = next((g, s) for end, g, s in groups if pos <= end)
            yield stem, class_id, group, split


def _inspect(origin: Path):
    rows, thumbs, seen = [], {}, set()
    digest = hashlib.sha256()
    for stem, class_id, group, split in _assignments():
        jpg = origin / "images" / f"{stem}.jpg"
        polygon = origin / "labels_yolo_seg" / f"{stem}.txt"
        box = origin / "labels_labelme" / f"{stem}.json"
        hashes = [hashlib.sha256(path.read_bytes()).digest() for path in (jpg, polygon, box)]
        digest.update(b"".join(hashes))
        image = cv2.imread(str(jpg), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (720, 1280) or hashes[0] in seen:
            raise ValueError(f"Unreadable, wrong resolution or duplicate: {jpg}")
        seen.add(hashes[0])
        thumbs[stem] = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
        (line,) = polygon.read_text(encoding="utf-8").strip().splitlines()
        cls, *coords = line.split()
        points = np.asarray(coords, dtype=np.float32).reshape(-1, 2)
        if int(cls) != class_id or len(points) < 3 or not ((0 <= points) & (points <= 1)).all():
            raise ValueError(f"Invalid segmentation polygon: {polygon}")
        try:
            (shape,) = json.loads(box.read_text(encoding="utf-8-sig"))["shapes"]
            short = round(float(np.ptp(shape["points"], axis=0).min()))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid LabelMe box: {box}") from exc
        rows.append(
            {
                "stem": stem,
                "class_id": class_id,
                "short_side": short,
                "size": "small" if short < 130 else "medium" if short < 250 else "large",
                "group": group,
                "split": split,
                "image_sha256": hashes[0].hex(),
                "polygon_sha256": hashes[1].hex(),
                "box_sha256": hashes[2].hex(),
            }
        )
    if digest.hexdigest() != FINGERPRINT:
        raise ValueError("250126 master differs from the reviewed batch (check file bytes and line endings)")
    for folder, suffix in (("images", "jpg"), ("labels_yolo_seg", "txt")):
        if {p.stem for p in (origin / folder).glob(f"*.{suffix}")} != set(thumbs):
            raise ValueError(f"Unexpected files in {folder}; do not mix source batches")
    return rows, thumbs


def _csv(rows: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def prepare(origin: Path, work: Path, meta: Path):
    """Verify source bytes, freeze the assignment and rebuild a disposable private YOLO dataset view."""
    rows, thumbs = _inspect(origin)
    manifest = meta / "split_manifest.csv"
    frozen = _csv(rows)
    if manifest.exists() and manifest.read_text(encoding="utf-8") != frozen:
        raise ValueError("Frozen split differs from the source; refusing to resume")
    manifest.write_text(frozen, encoding="utf-8")
    counts = Counter(row["split"] for row in rows)
    stats = {
        "fingerprint": FINGERPRINT,
        "split": counts,
        "strata": Counter(f"{r['split']}/{r['class_id']}/{r['size']}" for r in rows),
        "method": "fixed candidate trajectories and corresponding frames, not confirmed stereo pairs",
    }
    (meta / "dataset_statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    pairs = []
    for i, row in enumerate(rows):
        for other in rows[i + 1 :]:
            if row["split"] != other["split"] and row["class_id"] == other["class_id"]:
                a, b = row["stem"], other["stem"]
                pairs.append({"a": a, "b": b, "mae_160x90": float(cv2.absdiff(thumbs[a], thumbs[b]).mean())})
    pairs.sort(key=lambda pair: pair["mae_160x90"])
    (meta / "closest_pairs.csv").write_text(_csv(pairs[:20]), encoding="utf-8")
    view = work
    view.mkdir(parents=True, exist_ok=True)
    for row in rows:
        for src, dst, ext in (("images", "images", ".jpg"), ("labels_yolo_seg", "labels", ".txt")):
            name = row["stem"] + ext
            folder = view / dst / row["split"]
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin / src / name, folder / name)
    for split, count in counts.items():
        for folder in ("images", "labels"):
            if len(list((view / folder / split).iterdir())) != count:
                raise ValueError(f"Extra files in training view: {folder}/{split}")
        (view / "labels" / f"{split}.cache").unlink(missing_ok=True)
    data = {"path": str(view.resolve()), "names": list(GROUPS), **{s: f"images/{s}" for s in counts}}
    (work / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    print(f"Frozen source frames: {dict(counts)}; closest same-class cross-split pair: {pairs[0]}")
