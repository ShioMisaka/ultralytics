# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Summarize a local FCE segmentation batch and archive its selected artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import stat
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from itertools import count
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

SPLITS = ("val", "test")
DIMENSIONS = ("experiment", "model", "fce_augment", "iou_type", "scale", "seed")
META = ("task", "split", *DIMENSIONS, "status", "seconds")
WEIGHTS = {"best.pt", "best_mask.pt", "last.pt"}
TIERS = ("analysis", "visuals", "weights")
PACK_MODES = (*TIERS, "split", "results", "all")
SUMMARY_FILES = (
    "RUN_SUMMARY.txt",
    "summary.csv",
    "summary.json",
    "summary.xlsx",
    "comparison.csv",
    "robustness.csv",
    "augmentation_ablation.csv",
    "model_comparison.csv",
    "scale_comparison.csv",
    "fce26_seed_rows.csv",
    "fce26_contrasts.csv",
)
EXPECTED_SEEDS = (42, 123, 2026)
LOWER_IS_BETTER = {
    "miss_rate",
    "n_missed",
    "n_false_positives",
    "n_images_with_fp",
    "fp_per_image",
    "fp_image_rate",
    "inference_ms",
    "predict_ms",
    "preprocess_ms",
    "postprocess_ms",
    "seconds",
    "weight_bytes",
    "params",
    "gflops",
}
NEUTRAL_METRICS = {"n_images", "n_matched", "n_predictions"}
CONTRAST_SPECS = (
    ("structure_fce_ciou_vs_off_ciou", "structure", "E15-E10", (("E15", 1), ("E10", -1))),
    ("structure_fce_wiou_vs_off_wiou", "structure", "E13-E16", (("E13", 1), ("E16", -1))),
    ("loss_off_wiou_vs_off_ciou", "loss", "E16-E10", (("E16", 1), ("E10", -1))),
    ("loss_fce_wiou_vs_fce_ciou", "loss", "E13-E15", (("E13", 1), ("E15", -1))),
    ("interaction_2x2", "interaction", "(E13-E15)-(E16-E10)", (("E13", 1), ("E15", -1), ("E16", -1), ("E10", 1))),
    ("augment_fce26m_all_vs_none", "augmentation", "E13-E12", (("E13", 1), ("E12", -1))),
    ("cross_gen_m_fce26_vs_fce11", "cross_gen", "E13-E06", (("E13", 1), ("E06", -1))),
    ("cross_gen_s_fce26_vs_fce11", "cross_gen", "E14-E08", (("E14", 1), ("E08", -1))),
    ("cross_gen_m_none_fce26_vs_yolo26", "cross_gen", "E12-E09", (("E12", 1), ("E09", -1))),
    ("cross_gen_m_all_fce26_vs_yolo26", "cross_gen", "E13-E10", (("E13", 1), ("E10", -1))),
    ("cross_gen_s_all_fce26_vs_yolo26", "cross_gen", "E14-E11", (("E14", 1), ("E11", -1))),
)
REPORTS = (*SUMMARY_FILES, "config.json", "status.json", "pipeline.log")
ENVIRONMENT = ("environment.txt", "git_info.json", "gpu_info.txt", "pip_freeze.txt")
REPRODUCIBILITY = (
    *ENVIRONMENT,
    "closest_pairs.csv",
    "code_hashes.json",
    "dataset_statistics.json",
    "experiments.yaml",
    "plan.json",
    "pretrained_hashes.json",
    "resolved_config.yaml",
    "split_manifest.csv",
)
TASK_REPORTS = ("args.yaml", "best_mask.json", "results.csv", "train.log", "training.json", "weight_transfer.json")
SPLIT_REPORTS = ("by_class_size.csv", "metrics.json", "per_class.csv", "per_image.csv", "robustness.csv", "speed.json")
FINAL_PLOTS = (
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    *(f"{kind}{metric}_curve.png" for kind in ("Box", "Mask") for metric in ("P", "R", "PR", "F1")),
)
MAX_RESULT_BYTES = 32 * 1024**2  # Bound result artifacts; selected weights are exempt.
MANIFEST = "MANIFEST.sha256"
WEIGHT_INDEX = "weights_index.json"


def _visible(path: Path):
    """Return lstat metadata only for visible, non-linked paths."""
    name = path.name
    if not name or name.startswith((".", "~")) or name.endswith((".", " ", "~")):
        return None
    if any(ord(c) < 32 or c in '\\:<>"|?*' for c in name):
        return None
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    attrs = getattr(info, "st_file_attributes", 0)
    hidden_or_reparse = stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_REPARSE_POINT
    if stat.S_ISLNK(info.st_mode) or attrs & hidden_or_reparse:
        return None
    return info


def _local_file(run: Path, *parts: str) -> Path | None:
    """Find a regular file without traversing links or hidden directories inside the run."""
    path = run
    for part in parts[:-1]:
        path /= part
        info = _visible(path)
        if info is None or not stat.S_ISDIR(info.st_mode):
            return None
    path /= parts[-1]
    info = _visible(path)
    return path if info and stat.S_ISREG(info.st_mode) and info.st_nlink == 1 else None


def _status(run: Path) -> tuple[str, dict]:
    """Read batch identity and validate the user-supplied names used as path components."""
    info = _visible(run)
    if not info or not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(run)
    status = _local_file(run, "status.json")
    if status is None:
        raise FileNotFoundError(run / "status.json")
    try:
        data = json.loads(status.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unreadable batch status: {status}") from exc
    batch, tasks = data["batch_id"], data["tasks"]
    safe_name = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
    if not isinstance(batch, str) or not safe_name.fullmatch(batch) or batch.endswith("."):
        raise ValueError(f"Invalid batch_id: {batch!r}")
    if not isinstance(tasks, dict) or any(
        not safe_name.fullmatch(task) or task.endswith(".") or not isinstance(meta, dict)
        for task, meta in tasks.items()
    ):
        raise ValueError("status.json contains invalid task names or metadata")
    return batch, tasks


def _dump(data) -> str:
    """Serialize a machine-readable report without nonstandard JSON numbers."""
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _run_summary(batch: str, tasks: dict) -> str:
    """Render status counts and a readable per-task inventory."""
    counts = Counter(str(meta.get("status", "UNKNOWN")) for meta in tasks.values())
    lines = [f"Batch: {batch}", f"Tasks: {len(tasks)}", *(f"{key}: {counts[key]}" for key in sorted(counts)), ""]
    for task, meta in sorted(tasks.items()):
        seconds = meta.get("seconds")
        elapsed = f" ({seconds:g} s)" if isinstance(seconds, (int, float)) else ""
        lines.append(f"{task}: {meta.get('status', 'UNKNOWN')}{elapsed}")
    lines.extend(("", "Comparisons use completed tasks only; validation and test are reported separately."))
    return "\n".join(lines) + "\n"


def _cell(value):
    """Keep scalar metrics; treat non-finite values as missing."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if value is None or isinstance(value, (str, int, float)) else _dump(value).strip()


def _collect(run: Path, tasks: dict) -> tuple[list[dict], list[dict]]:
    """Read split metrics and scenario rows while preserving status for incomplete tasks."""
    rows, scenarios = [], []
    for task, meta in sorted(tasks.items()):
        base = {key: _cell(meta.get(key)) for key in (*DIMENSIONS, "status", "seconds")}
        base["status"] = base["status"] or "UNKNOWN"
        scale = re.search(
            r"(?:y(?:olo)?\d+(?:[-_](?:fce|bifpn|seg))?[-_]?|rtdetr[-_]?)([nslmxt])(?=[_.-]|$)",
            f"{task} {base['model']}",
            re.IGNORECASE,
        )
        if not base["scale"] and scale:
            base["scale"] = scale[1].lower()
        has_metrics = False
        for split in SPLITS:
            context = {"task": task, "split": split, **base}
            metrics = _local_file(run, "experiments", task, split, "metrics.json")
            if metrics is not None:
                try:
                    values = json.loads(metrics.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    if base["status"] == "COMPLETED":
                        raise
                    continue  # An interrupted worker may have left a partial metrics file.
                rows.append({**{key: _cell(value) for key, value in values.items()}, **context})
                has_metrics = True
            robustness = _local_file(run, "experiments", task, split, "robustness.csv")
            if robustness is not None:
                with robustness.open(encoding="utf-8-sig", newline="") as f:
                    reader = csv.DictReader(f)
                    if "scenario" not in (reader.fieldnames or ()):
                        if base["status"] != "COMPLETED":
                            continue
                        raise ValueError(f"Missing scenario column: {robustness}")
                    scenarios.extend(
                        {
                            **{key: _csv_value(value) for key, value in row.items() if key and key != "scenario"},
                            **context,
                            "scenario": row["scenario"],
                        }
                        for row in reader
                        if row.get("scenario")
                    )
        if not has_metrics:
            rows.append({"task": task, "split": None, **base})
    return rows, scenarios


def _csv_value(value: str | None):
    """Keep robustness metrics numeric in Excel without changing scenario labels."""
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return _cell(float(value))
        except ValueError:
            return value


def _comparisons(rows: list[dict]) -> list[dict]:
    """Calculate per-split counts, means and sample standard deviations."""
    groups = defaultdict(list)
    for row in rows:
        if row["status"] != "COMPLETED" or row["split"] not in SPLITS:
            continue
        # Never pool different architectures, losses or augmentations into a reported seed mean.
        for key, value in row.items():
            if key not in META and type(value) in (int, float):
                groups[row["split"], "experiment", str(row["experiment"]), key].append(value)
    return [
        {
            "split": split,
            "group": group,
            "value": value,
            "metric": key,
            "n": len(samples),
            "mean": mean(samples),
            "std": stdev(samples) if len(samples) > 1 else None,
        }
        for (split, group, value, key), samples in sorted(groups.items())
    ]


def _table(path: Path, rows: list[dict], first: tuple[str, ...]) -> tuple[str, ...]:
    """Write a CSV with stable leading columns and all remaining observed fields."""
    fields = (*first, *sorted({k for row in rows for k in row if k is not None} - set(first)))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return fields


def _chart(path: Path, split: str, comparisons: list[dict]) -> None:
    """Draw a standalone per-experiment mask mAP comparison without plotting dependencies."""
    values = [r for r in comparisons if (r["split"], r["group"], r["metric"]) == (split, "experiment", "mask_map")]
    height = max(90, len(values) * 28 + 58)
    max_value = max(1, *(r["mean"] for r in values)) if values else 1
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="700" height="{height}" viewBox="0 0 700 {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="14" fill="#172941">',
        f'<text x="12" y="25" font-weight="bold">{split}: mean mask_map by experiment</text>',
    ]
    for i, row in enumerate(values):
        y = 44 + i * 28
        width = max(0, row["mean"]) / max_value * 390
        svg.extend(
            (
                f'<text x="12" y="{y + 14}">{escape(row["value"])}</text>',
                f'<rect x="150" y="{y}" width="{width:.2f}" height="17" fill="#3274a1"/>',
                f'<text x="{155 + width:.2f}" y="{y + 14}">{row["mean"]:.4f} (n={row["n"]})</text>',
            )
        )
    if not values:
        svg.append('<text x="12" y="60">No completed metrics</text>')
    path.write_text("\n".join([*svg, "</g></svg>"]), encoding="utf-8")


def _metric_direction(metric: str) -> str:
    """Annotate optimization direction so counts and latencies are not misread."""
    if metric in LOWER_IS_BETTER:
        return "lower_is_better"
    if metric in NEUTRAL_METRICS:
        return "neutral"
    return "higher_is_better"


def _seed_rows(batch: str, rows: list[dict], robustness: list[dict]) -> list[dict]:
    """Build one normalized row per (task, split, scenario) across all seeds for offline pairing."""
    merged: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        split = row.get("split")
        if split not in SPLITS:
            continue
        model = str(row.get("model") or "")
        key = (str(row["task"]), split, "clean")
        merged[key] = {
            **row,
            "batch_id": batch,
            "architecture": "fce" if "-fce-" in model else "official",
            "scenario": "clean",
        }
    for row in robustness:
        split = row.get("split")
        scenario = str(row.get("scenario") or "")
        if split not in SPLITS or not scenario:
            continue
        model = str(row.get("model") or "")
        key = (str(row["task"]), split, scenario)
        base = merged.get(key, {})
        # Keep metrics.json clean AP/speed fields on the merged clean row while adding scenario metrics.
        merged[key] = {
            **row,
            **{k: v for k, v in base.items() if k not in row or row[k] is None},
            "batch_id": batch,
            "architecture": "fce" if "-fce-" in model else "official",
            "scenario": scenario,
        }
    return [merged[key] for key in sorted(merged)]


def _fce26_contrasts(batch: str, tasks: dict, seed_rows: list[dict]) -> list[dict]:
    """Compute paired three-seed contrasts for completed tasks; mark absent historical terms explicitly."""
    present_experiments = {str(meta.get("experiment")) for meta in tasks.values()}
    fce26_experiments = {f"E{i:02d}" for i in range(12, 17)}
    if not (present_experiments & fce26_experiments):
        return []
    indexed: dict[tuple[str, int, str, str], dict] = {}
    observed_metrics: dict[tuple[str, str], set[str]] = defaultdict(set)
    observed_seeds: set[int] = set(EXPECTED_SEEDS)
    skip_cols = set(META) | {
        "batch_id",
        "architecture",
        "scenario",
        "robustness_base_seed",
        "imgsz",
        "match_iou",
        "conf",
        "boundary_tolerance_px",
    }
    for row in seed_rows:
        if row.get("status") != "COMPLETED" or row.get("split") not in SPLITS:
            continue
        seed = row.get("seed")
        if type(seed) is not int:
            continue
        observed_seeds.add(seed)
        split, scenario = row["split"], row["scenario"]
        indexed[(str(row["experiment"]), seed, split, scenario)] = row
        for key, value in row.items():
            if key not in skip_cols and type(value) in (int, float):
                observed_metrics[(split, scenario)].add(key)

    seeds = tuple(sorted(observed_seeds))
    out: list[dict] = []
    for name, kind, formula, terms in CONTRAST_SPECS:
        absent = [exp for exp, _ in terms if exp not in present_experiments]
        if absent:
            # Never fill zeros or fabricate numbers when historical reference experiments are not in this batch.
            for split, scenario in sorted(observed_metrics):
                for metric in sorted(observed_metrics[(split, scenario)]):
                    out.append(
                        {
                            "batch_id": batch,
                            "contrast": name,
                            "kind": kind,
                            "formula": formula,
                            "split": split,
                            "scenario": scenario,
                            "metric": metric,
                            "direction": _metric_direction(metric),
                            "row_type": "summary",
                            "seed": "all",
                            "n_valid": 0,
                            "n_expected": len(seeds),
                            "diff": None,
                            "mean": None,
                            "std": None,
                            "status": "awaiting_history",
                            "missing_experiments": ",".join(absent),
                        }
                    )
            continue
        for split, scenario in sorted(observed_metrics):
            for metric in sorted(observed_metrics[(split, scenario)]):
                paired: list[tuple[int, float]] = []
                for seed in seeds:
                    values = []
                    for exp, sign in terms:
                        row = indexed.get((exp, seed, split, scenario))
                        val = row.get(metric) if row is not None else None
                        if isinstance(val, bool) or not isinstance(val, (int, float)):
                            values = []
                            break
                        values.append(sign * float(val))
                    if values:
                        diff = sum(values)
                        paired.append((seed, diff))
                        out.append(
                            {
                                "batch_id": batch,
                                "contrast": name,
                                "kind": kind,
                                "formula": formula,
                                "split": split,
                                "scenario": scenario,
                                "metric": metric,
                                "direction": _metric_direction(metric),
                                "row_type": "paired_seed",
                                "seed": seed,
                                "n_valid": 1,
                                "n_expected": len(seeds),
                                "diff": diff,
                                "mean": None,
                                "std": None,
                                "status": "ok",
                                "missing_experiments": "",
                            }
                        )
                diffs = [d for _, d in paired]
                status = "ok" if len(diffs) == len(seeds) else "partial" if diffs else "missing"
                out.append(
                    {
                        "batch_id": batch,
                        "contrast": name,
                        "kind": kind,
                        "formula": formula,
                        "split": split,
                        "scenario": scenario,
                        "metric": metric,
                        "direction": _metric_direction(metric),
                        "row_type": "summary",
                        "seed": "all",
                        "n_valid": len(diffs),
                        "n_expected": len(seeds),
                        "diff": None,
                        "mean": mean(diffs) if diffs else None,
                        "std": stdev(diffs) if len(diffs) > 1 else None,
                        "status": status,
                        "missing_experiments": "",
                    }
                )
    return out


def summarize(run: Path) -> None:
    """Write batch tables, split comparisons, basic plots and a readable status report.

    Args:
        run (Path): Batch directory containing status.json and the experiments tree.

    Raises:
        RuntimeError: openpyxl is unavailable; no outputs are written.
    """
    try:
        from openpyxl import Workbook
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise RuntimeError(
            "summary.xlsx requires openpyxl; install it in the Python environment running summarize."
        ) from exc

    run = Path(os.path.abspath(run))
    batch, tasks = _status(run)
    rows, robustness = _collect(run, tasks)
    comparison = _comparisons(rows)
    tables = {
        "summary": (rows, META),
        "comparison": (comparison, ("split", "group", "value", "metric", "n", "mean", "std")),
        "robustness": (robustness, (*META, "scenario")),
    }
    with TemporaryDirectory(prefix=".fce-summary-", dir=run) as directory:
        stage = Path(directory)
        book = Workbook()
        del book["Sheet"]
        for name, (records, first) in tables.items():
            fields = _table(stage / f"{name}.csv", records, first)
            sheet = book.create_sheet(name)
            sheet.append(fields)
            for row in records:
                sheet.append([row.get(key) for key in fields])
            for column in sheet.iter_cols():
                for cell in column:
                    if isinstance(cell.value, str):
                        cell.data_type = "s"
                sheet.column_dimensions[get_column_letter(column[0].column)].width = min(
                    48, max(12, *(len(str(cell.value)) + 2 for cell in column if cell.value is not None))
                )
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
        book.save(stage / "summary.xlsx")
        # Matched-seed views for the primary contrasts, distinct from the across-seed mean above.
        for filename, experiments in (
            ("model_comparison", {"E01", "E02", "E03", "E06", "E09", "E10"}),
            ("augmentation_ablation", {"E03", "E04", "E05", "E06"}),
            ("scale_comparison", {"E02", "E06", "E07", "E08", "E10", "E11"}),
        ):
            view = [
                row
                for row in rows
                if row["experiment"] in experiments and row["status"] == "COMPLETED" and row["seed"] == 42
            ]
            _table(stage / f"{filename}.csv", view, META)
        seed_rows = _seed_rows(batch, rows, robustness)
        _table(
            stage / "fce26_seed_rows.csv",
            seed_rows,
            (
                "batch_id",
                "task",
                "split",
                "scenario",
                "experiment",
                "model",
                "architecture",
                "fce_augment",
                "iou_type",
                "scale",
                "seed",
                "status",
            ),
        )
        contrasts = _fce26_contrasts(batch, tasks, seed_rows)
        _table(
            stage / "fce26_contrasts.csv",
            contrasts,
            (
                "batch_id",
                "contrast",
                "kind",
                "formula",
                "split",
                "scenario",
                "metric",
                "direction",
                "row_type",
                "seed",
                "n_valid",
                "n_expected",
                "diff",
                "mean",
                "std",
                "status",
                "missing_experiments",
            ),
        )
        (stage / "summary.json").write_text(_dump({"batch_id": batch, "rows": rows}), encoding="utf-8")
        (stage / "RUN_SUMMARY.txt").write_text(_run_summary(batch, tasks), encoding="utf-8")
        for split in SPLITS:
            _chart(stage / f"comparison_{split}.svg", split, comparison)
        for path in sorted(stage.iterdir()):
            path.replace(run / path.name)


def summary_ready(run: Path) -> bool:
    """Reuse existing completed reports only if the full set postdates the last task state change."""
    updated = (run / "status.json").stat().st_mtime_ns
    outputs = (*SUMMARY_FILES, *(f"comparison_{split}.svg" for split in SPLITS))
    return all((path := _local_file(run, name)) is not None and path.stat().st_mtime_ns >= updated for name in outputs)


def _visual_paths(run: Path, base: tuple[str, ...]):
    """Include only final evaluation plots and overlays referenced by the current per-image report."""
    for name in FINAL_PLOTS:
        yield (*base, "plots", name)
    report = _local_file(run, *base, "per_image.csv")
    if report is None:
        return
    with report.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            for key in ("prediction_path", "failure_path"):
                name = row.get(key) or ""
                if re.fullmatch(r"(?:predictions|failures/[\w-]+)/[\w-]+\.jpe?g", name):
                    yield (*base, *name.split("/"))


def _batch_paths(tier: str):
    """Select batch-level reports and snapshots, never scratch or preflight directories."""
    if tier == "analysis":
        for name in REPORTS:
            yield (name,)
        for name in REPRODUCIBILITY:
            yield ("reproducibility", name)
        for name in ENVIRONMENT:
            yield ("reproducibility", "resume", name)
        for name in ("yolo11-seg.yaml", "yolo11-fce-seg.yaml", "yolo26-seg.yaml", "yolo26-fce-seg.yaml"):
            yield ("reproducibility", "model_configs", name)
    elif tier == "visuals":
        for split in SPLITS:
            yield (f"comparison_{split}.svg",)


def _artifact_paths(run: Path, tasks: dict, tier: str):
    """Enumerate only artifacts of tasks declared in the batch status."""
    yield from _batch_paths(tier)
    for task in sorted(tasks):
        base = ("experiments", task)
        if tier == "weights":
            for name in sorted(WEIGHTS):
                yield (*base, "weights", name)
        elif tier == "analysis":
            for name in TASK_REPORTS:
                yield (*base, name)
            for split in SPLITS:
                for name in SPLIT_REPORTS:
                    yield (*base, split, name)
        else:
            yield (*base, "results.png")
            for split in SPLITS:
                yield from _visual_paths(run, (*base, split))


def _artifacts(run: Path, tasks: dict, tier: str) -> list[Path]:
    """Resolve only the requested tier, rejecting links, duplicates and oversized report files."""
    files = []
    for parts in sorted(set(_artifact_paths(run, tasks, tier))):
        file = _local_file(run, *parts)
        if file is not None and (tier == "weights" or file.stat().st_size <= MAX_RESULT_BYTES):
            files.append(file)
    return files


def _digest(stream) -> tuple[str, int]:
    """Hash a stream and count its bytes."""
    sha, size = hashlib.sha256(), 0
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        sha.update(block)
        size += len(block)
    return sha.hexdigest(), size


def _verify_tar(path: Path, expected: dict[str, tuple[str, int]]) -> None:
    """Re-read all members sequentially without extracting files."""
    actual = {}
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            stream = archive.extractfile(entry)
            if stream is None or not entry.isfile() or entry.name in actual:
                raise ValueError(f"Unexpected archive member: {entry.name}")
            with stream:
                actual[entry.name] = _digest(stream)
    if actual != expected:
        raise ValueError(f"Archive member verification failed: {path}")


def _make_tar(path: Path, run: Path, files: list[Path], tasks: dict, index: bool) -> None:
    """Build one gzip tarball with an internal manifest and optional weight index."""
    expected, checkpoints = {}, []
    with tarfile.open(path, "w:gz", compresslevel=3) as archive:

        def add_payload(name, payload):
            entry = tarfile.TarInfo(name)
            entry.size = len(payload)
            archive.addfile(entry, BytesIO(payload))
            expected[name] = (hashlib.sha256(payload).hexdigest(), len(payload))

        for file in files:
            relative = file.relative_to(run)
            name = relative.as_posix()
            source = _local_file(run, *relative.parts)
            if source is None:
                raise OSError(f"Run artifact disappeared or became a link: {file}")
            with source.open("rb") as stream:
                digest, size = _digest(stream)
            archive.add(source, arcname=name, recursive=False)
            expected[name] = (digest, size)
            if relative.parts[-1] in WEIGHTS:
                task = relative.parts[1]
                checkpoints.append(
                    {
                        "task": task,
                        "status": tasks[task].get("status"),
                        "path": name,
                        "bytes": size,
                        "sha256": digest,
                    }
                )
        if index:
            add_payload(WEIGHT_INDEX, _dump(checkpoints).encode("utf-8"))
        manifest = "".join(f"{expected[name][0]}  {name}\n" for name in sorted(expected)).encode("utf-8")
        add_payload(MANIFEST, manifest)
    _verify_tar(path, expected)


def _publish(stage: Path, dest: Path) -> None:
    """Atomically publish verified files without exposing placeholders or clobbering existing files."""
    published = []
    try:
        for source in sorted(stage.iterdir()):
            path = dest / source.name
            # Windows rename refuses existing targets; a same-filesystem link does so on POSIX.
            if os.name == "nt":
                source.rename(path)
            else:
                os.link(source, path)
            published.append(path)
    except BaseException:
        for path in published:
            path.unlink(missing_ok=True)
        raise


def _output_names(dest: Path, batch: str, mode: str, kinds: tuple[str, ...]) -> tuple[list[str], str]:
    """Choose one batch revision for all outputs, avoiding existing files and links."""
    for revision in count(1):
        stem = f"{batch}_r{revision:02d}" if revision > 1 else batch
        archives = [f"{stem}_{kind}.tar.gz" for kind in kinds]
        summary = f"{stem}_{mode}_RUN_SUMMARY.txt"
        if not any(os.path.lexists(dest / name) for name in [*archives, *(f"{z}.sha256" for z in archives), summary]):
            return archives, summary
    raise AssertionError("unreachable")


def package(run: Path, dest: Path, mode: str = "analysis") -> list[Path]:
    """Archive existing run artifacts; call summarize first to include its reports.

    Args:
        run (Path): Batch directory containing status.json and the experiments tree.
        dest (Path): Destination directory. Collisions create a new revision rather than overwrite files.
        mode (str): One tier, ``split`` for three archives, or legacy combined ``results``/``all``.

    Returns:
        (list[Path]): Published archives in tier order. Sidecars are written but not returned.
    """
    if mode not in PACK_MODES:
        raise ValueError(f"Unknown package mode: {mode!r}")
    run, dest = Path(os.path.abspath(run)), dest.resolve()
    batch, tasks = _status(run)
    run = run.resolve()  # Normalize Windows short paths after checking the root is not a link.
    kinds = TIERS if mode == "split" else (mode,)
    dest.mkdir(parents=True, exist_ok=True)
    names, summary = _output_names(dest, batch, mode, kinds)
    with TemporaryDirectory(prefix=".fce-package-", dir=dest) as directory:
        stage = Path(directory)
        for kind, name in zip(kinds, names):
            path = stage / name
            tiers = {"results": TIERS[:2], "all": TIERS}.get(kind, (kind,))
            files = [file for tier in tiers for file in _artifacts(run, tasks, tier)]
            _make_tar(path, run, files, tasks, index="weights" in tiers)
            with path.open("rb") as stream:
                digest, _ = _digest(stream)
            path.with_suffix(".gz.sha256").write_text(f"{digest}  {name}\n", encoding="utf-8")
        (stage / summary).write_text(_run_summary(batch, tasks), encoding="utf-8")
        _publish(stage, dest)
    return [dest / name for name in names]
