# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Single-device, resumable YOLO11/FCE and YOLO26 segmentation queue. See README.md for server setup."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import distributions, version
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = HERE / "experiments.yaml"
sys.path.insert(0, str(ROOT))


SUITE_EXPERIMENTS = {
    "smoke": {"E06"},
    "core": {f"E{i:02d}" for i in range(1, 7)},
    "standard": {f"E{i:02d}" for i in range(1, 12)},
    "full": {f"E{i:02d}" for i in range(1, 12)},
    "fce26": {f"E{i:02d}" for i in range(12, 17)},
    "all": {f"E{i:02d}" for i in range(1, 17)},
}
VALID_IOU_TYPES = {"CIoU", "DIoU", "GIoU", "WIoU"}


def build_plan(suite: str) -> dict:
    """Expand the fixed experiment matrix in deterministic order without duplicating seed 42."""
    if suite not in SUITE_EXPERIMENTS:
        raise ValueError(f"Unknown suite {suite!r}; expected one of {tuple(SUITE_EXPERIMENTS)}")
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    tasks = {}
    subset = SUITE_EXPERIMENTS[suite]
    seeds = spec["seeds"] if suite in {"full", "fce26", "all"} else spec["seeds"][:1]
    for seed in seeds:
        for code, entry in spec["experiments"].items():
            if code not in subset:
                continue
            if len(entry) == 2:
                model, stage = entry
                iou_type = "WIoU" if "-fce-" in model else "CIoU"
            elif len(entry) == 3:
                model, stage, iou_type = entry
            else:
                raise ValueError(f"Invalid experiment spec for {code}: {entry!r}")
            if iou_type not in VALID_IOU_TYPES:
                raise ValueError(f"Invalid iou_type {iou_type!r} for {code}")
            name = f"{code}_{model.replace('-', '_')}_{stage}_seed{seed}"
            tasks[name] = {
                "experiment": code,
                "model": f"{model}.yaml",
                "source": model.replace("-fce", "") + ".pt",
                "seed": seed,
                "iou_type": iou_type,
                "fce_augment": stage,
                "status": "PENDING",
            }
    return tasks


def _save(path: Path, obj: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read required batch file {path}: {exc}") from exc


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _settings(args) -> dict:
    train = yaml.safe_load(SPEC.read_text(encoding="utf-8"))["train"]
    for key in ("batch", "imgsz", "workers", "epochs"):
        value = getattr(args, key)
        if value is not None:
            train[key] = value
    train["device"] = args.device
    if train["batch"] < 1 or train["epochs"] < 1 or train["workers"] < 0:
        raise ValueError("Expected positive batch and epochs, non-negative workers")
    if train["imgsz"] < 64 or train["imgsz"] % 32:
        raise ValueError("imgsz must be a multiple of 32 and at least 64")
    if args.suite == "smoke":
        train.update(epochs=1, close_mosaic=0, save_period=-1)
    elif train["epochs"] <= train["close_mosaic"]:
        raise ValueError("Formal runs require more epochs than close_mosaic; use --suite smoke for a short check")
    return {
        "suite": args.suite,
        "train": train,
        "weights_dir": str(args.weights_dir.resolve()),
        "data_root": str(args.data_root.resolve()),
        "pack": args.pack or (None if args.suite == "smoke" else "analysis"),
        "test": args.suite != "smoke" and not args.val_only,
        "fuse_mode": "legacy",
    }


def _log(run: Path, message: str):
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    with (run / "pipeline.log").open("a", encoding="utf-8") as stream:
        print(line, file=stream)


def _environment(meta: Path, device: str):
    import torch

    import ultralytics

    if Path(ultralytics.__file__).resolve().parent != ROOT / "ultralytics":
        raise RuntimeError("Not using this fork")
    if device != "cpu" and (not device.isdecimal() or int(device) >= torch.cuda.device_count()):
        raise ValueError(f"No such CUDA device {device}; specify one GPU index or cpu")
    try:
        version("openpyxl")
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install openpyxl in the training environment before starting the queue") from exc
    info = [
        platform.platform(),
        sys.version,
        f"torch={torch.__version__} CUDA={torch.version.cuda}",
        ultralytics.__file__,
    ]
    (meta / "environment.txt").write_text("\n".join(info), encoding="utf-8")
    packages = sorted(f"{d.name}=={d.version}" for d in distributions())
    (meta / "pip_freeze.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
    gpu = str(torch.cuda.get_device_properties(int(device))) if device != "cpu" else "CPU"
    (meta / "gpu_info.txt").write_text(gpu, encoding="utf-8")
    git = {}
    if shutil.which("git"):
        for name, command in (("commit", "rev-parse HEAD"), ("status", "status -sb")):
            git[name] = subprocess.run(
                ["git", *command.split()], cwd=ROOT, capture_output=True, text=True, check=False
            ).stdout.strip()
    _save(meta / "git_info.json", git)


def _prepare(run: Path, config: dict, state: dict, resume: bool):
    from scripts.fce_seg.prepare_dataset import prepare

    meta = run / "reproducibility"
    meta.mkdir(exist_ok=True)
    env_dir = meta / "resume" if resume else meta
    env_dir.mkdir(exist_ok=True)
    _environment(env_dir, config["train"]["device"])
    files = [*HERE.glob("*.py"), SPEC, *ROOT.glob("ultralytics/**/*.py"), run / "config.json"]
    configs = [
        ROOT / "ultralytics/cfg/models/11/yolo11-seg.yaml",
        ROOT / "ultralytics/cfg/models/11/yolo11-fce-seg.yaml",
        ROOT / "ultralytics/cfg/models/26/yolo26-seg.yaml",
        ROOT / "ultralytics/cfg/models/26/yolo26-fce-seg.yaml",
    ]
    files.extend(configs)
    files.append(ROOT / "ultralytics/cfg/default.yaml")
    code = {p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name: _hash(p) for p in files}
    plan = build_plan(config["suite"])
    if plan.keys() != state["tasks"].keys() or any(
        state["tasks"][name].get(k) != v for name, task in plan.items() for k, v in task.items() if k != "status"
    ):
        raise ValueError("Unexpected experiment plan in status.json")
    sources = {task["source"] for task in plan.values()}
    weights = {name: _hash(Path(config["weights_dir"]) / name) for name in sorted(sources)}
    for name, values in (("code_hashes", code), ("pretrained_hashes", weights)):
        path = meta / f"{name}.json"
        if resume and _load(path) != values:
            raise ValueError(f"{name} changed; start a new run")
        _save(path, values)
    from scripts.fce_seg.pretrained import validate_sources

    validate_sources(Path(config["weights_dir"]), sources)
    shutil.copyfile(SPEC, meta / SPEC.name)
    models = meta / "model_configs"
    models.mkdir(exist_ok=True)
    for path in configs:
        shutil.copyfile(path, models / path.name)
    prepare(Path(config["data_root"]), run / "_work", meta)
    if not resume:
        _save(meta / "plan.json", plan)
    elif plan != _load(meta / "plan.json"):
        raise ValueError("Run plan mismatch")
    (meta / "resolved_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _child(run: Path, name: str, phase: str):
    config = _load(run / "config.json")
    task = _load(run / "status.json")["tasks"][name]
    data = run / "_work/data.yaml"
    folder = run / "experiments" / name
    if phase == "train":
        from scripts.fce_seg.worker import train_one

        train_one(folder, task, config, data)
    else:
        from scripts.fce_seg.evaluate import evaluate

        args = config["train"]
        evaluate(
            folder / "weights/best_mask.pt",
            data,
            run / "reproducibility/split_manifest.csv",
            folder / phase,
            phase,
            args["imgsz"],
            args["device"],
            args["batch"],
            robustness=config["suite"] != "smoke",
        )


def _launch(run: Path, name: str, phase: str, *, lock_fds: tuple[int, ...]):
    folder = run / "experiments" / name
    folder.mkdir(parents=True, exist_ok=True)
    _log(run, f"{name} {phase} -> {folder / 'train.log'}")
    cmd = [sys.executable, "-u", str(HERE / "train.py"), "--child", str(run), name, phase]
    with (folder / "train.log").open("a", encoding="utf-8") as log:
        print(f"\n--- {datetime.now().isoformat()} {phase} ---", file=log, flush=True)
        subprocess.run(cmd, cwd=run / "_work", stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=lock_fds)
    if phase != "train":
        metrics = _load(folder / phase / "metrics.json")
        if metrics.get("split") != phase or not {"mask_map", "box_map", "n_images"} <= metrics.keys():
            raise ValueError(f"Missing {phase} metrics")


def _queue(run: Path, config: dict, state: dict, lock_fds: tuple[int, ...] = ()):
    tasks = state["tasks"]
    # Exercise the key model/loss paths at the requested resolution before starting the long queue.
    if config["suite"] != "smoke" and not state.get("smoke_passed"):
        smoke = run / "_work/smoke"
        smoke.mkdir(exist_ok=True)
        probe_ids = (
            {"E06", "E10", "E13", "E14", "E16"}
            if config["suite"] == "all"
            else {"E13", "E14", "E16"}
            if config["suite"] == "fce26"
            else {"E06", "E10"}
        )
        probes = {name: task for name, task in tasks.items() if task["experiment"] in probe_ids and task["seed"] == 42}
        if not probes:
            raise ValueError(f"No preflight probes matched suite {config['suite']!r} ({sorted(probe_ids)})")
        _save(smoke / "status.json", {"tasks": probes})
        quick = dict(config, suite="smoke", train=dict(config["train"], epochs=1, close_mosaic=0, save_period=-1))
        _save(smoke / "config.json", quick)
        (smoke / "_work").mkdir(exist_ok=True)
        shutil.copyfile(run / "_work/data.yaml", smoke / "_work/data.yaml")
        _log(run, f"Preflight training: {smoke}")
        for name in probes:
            _launch(smoke, name, "train", lock_fds=lock_fds)
        state["smoke_passed"] = True
        _save(run / "status.json", state)
    phases = [("train", "TRAINED"), ("val", "EVALUATED")]
    if config["test"]:
        phases.append(("test", "COMPLETED"))
    else:
        phases[-1] = ("val", "COMPLETED")
    failed = set()
    for stage in (phases[:2], phases[2:]):
        for name, task in tasks.items():
            if name in failed or task["status"] == "COMPLETED":
                continue
            for phase, result in stage:
                if phase in task.get("done", []):
                    continue
                if shutil.disk_usage(run).free < 1024**3:
                    _log(run, "Less than 1 GiB free; stopping the queue")
                    raise OSError("Free disk space before resuming or running --pack-only")
                task.update(status="RUNNING", phase=phase)
                task.pop("error", None)
                _save(run / "status.json", state)
                start = time.monotonic()
                try:
                    _launch(run, name, phase, lock_fds=lock_fds)
                    task.setdefault("done", []).append(phase)
                    task["status"] = result
                except (subprocess.CalledProcessError, OSError, ValueError) as exc:
                    task.update(status="FAILED", error=str(exc))
                    failed.add(name)
                    _log(run, f"FAILED {name} {phase}: {exc}")
                finally:
                    task["seconds"] = round(task.get("seconds", 0) + time.monotonic() - start, 2)
                    _save(run / "status.json", state)
                if name in failed:
                    break


@contextmanager
def _exclusive(run: Path):
    # flock is released by Linux even after a killed process or reboot.
    with (run / ".lock").open("a") as lock:
        if os.name == "posix":
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A surviving child must keep the same open file description locked if the parent is killed.
        yield (lock.fileno(),) if os.name == "posix" else ()


def _finish(run: Path, state: dict, mode: str | None, repack: bool) -> int:
    """Refresh missing reports and publish requested tiers without appending to historical logs."""
    from scripts.fce_seg.package import package, summarize, summary_ready

    tasks = state["tasks"]
    complete = sum(t["status"] == "COMPLETED" for t in tasks.values())
    if not repack:
        _log(run, f"Completed {complete}/{len(tasks)}; " + ("building archives" if mode else "no archive"))
    if not repack or (mode != "weights" and not summary_ready(run)):
        summarize(run)
    if mode:
        for path in package(run, run.parent.parent / "packages", mode):
            if repack:
                print(path)
            else:
                _log(run, str(path))
    return int(complete != len(tasks))


def _run(args) -> int:

    existing = args.resume_run or args.pack_only
    if existing:
        run = existing.resolve()
        config = _load(run / "config.json")
    else:
        if not args.data_root or not args.weights_dir:
            raise ValueError("New run requires --data-root and --weights-dir")
        config = _settings(args)
        run = args.output_root.resolve() / datetime.now().strftime("fce_seg_%Y%m%d_%H%M%S")
        if run.is_relative_to(ROOT) or run.is_relative_to(args.data_root.resolve()):
            raise ValueError("Choose an output root outside the fork and source dataset")
        run.mkdir(parents=True)
        _save(run / "config.json", config)
        _save(run / "status.json", {"batch_id": run.name, "tasks": build_plan(args.suite)})
    with _exclusive(run) as lock_fds:
        state = _load(run / "status.json")
        if not args.pack_only:
            _log(run, f"Batch {run} ({len(state['tasks'])} tasks)")
            _prepare(run, config, state, bool(existing))
            if args.prepare_only:
                _log(run, "Prepared only. Inspect reproducibility/, then use --resume-run with this directory.")
                return 0
            if not state.get("smoke_passed") and config["suite"] != "smoke":
                # The upstream trainer retains Adam moments in FP32 in periodic checkpoints.
                periods = (config["train"]["epochs"] - 1) // config["train"]["save_period"] + 1
                required = sum(
                    (Path(config["weights_dir"]) / t["source"]).stat().st_size * (periods * 7 + 16)
                    for t in state["tasks"].values()
                )
                _log(run, f"Estimated model storage (including packages): {required / 2**30:.1f} GiB plus plots/logs")
                if shutil.disk_usage(run).free < required + 2 * 1024**3:
                    raise OSError("Insufficient disk space for the scheduled checkpoints and archives")
            _queue(run, config, state, lock_fds)
        # Repacking an older batch must not implicitly reuse its frozen pack=split.
        mode = args.pack or ("analysis" if args.pack_only else config["pack"])
        return _finish(run, state, mode, bool(args.pack_only))


def main() -> int:
    """Parse the public CLI or dispatch an isolated internal worker."""
    from scripts.fce_seg.package import PACK_MODES

    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume-run", type=Path)
    action.add_argument("--pack-only", type=Path)
    action.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--val-only", action="store_true", help="Do not open the held-out test set")
    parser.add_argument("--suite", choices=("smoke", "core", "standard", "full", "fce26", "all"), default="full")
    parser.add_argument("--data-root", type=Path, help="250126_dataset/origin")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path.home() / "fce-workspace/runs")
    parser.add_argument("--device", default="0", help="One CUDA index or cpu")
    for key in ("batch", "workers", "epochs", "imgsz"):
        parser.add_argument(f"--{key}", type=int)
    parser.add_argument(
        "--pack",
        choices=PACK_MODES,
        help="Default: analysis only, no archive for standalone smoke; split creates three archives",
    )
    args = parser.parse_args()
    os.environ.update(FCE_FUSE_MODE="legacy", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", MPLBACKEND="Agg")
    if (args.resume_run or args.pack_only) and any(
        token.split("=")[0]
        in {
            "--device",
            "--batch",
            "--imgsz",
            "--workers",
            "--epochs",
            "--suite",
            "--val-only",
            "--weights-dir",
            "--output-root",
            "--data-root",
        }
        for token in sys.argv[1:]
    ):
        parser.error("Resume and repack use the frozen configuration; only --pack can change")
    if args.child:
        _child(Path(args.child[0]), *args.child[1:])
        return 0
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
