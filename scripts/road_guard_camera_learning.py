"""Watch for new labeled grayscale camera datasets and run bounded development updates."""
from __future__ import annotations

import argparse
import json
import msvcrt
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
from uuid import uuid4

import psutil

from background_training import CONTROL, ROOT, atomic_json, launch, live, lock, now, read
from run_grayscale_improvement import digest, install_job, journal, wait_for_worker

sys.path.insert(0, str(ROOT))

QUEUE = ROOT / "datasets/road_guard_camera_gray/batches"
AUDIT = ROOT / "evidence/camera_learning"
STOP = AUDIT / "STOP.json"
STATE = AUDIT / "watcher_state.json"
DATA_STATE = AUDIT / "dataset_state.json"
ORIGINAL = ROOT / "models/yolo26n.pt"
ORIGINAL_HASH = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
EXTENDED = CLASSES + ["pole", "signboard", "bollard", "ebike"]
SCAN_SECONDS = 30


def validate_batch(batch, previous):
    import cv2
    from roadguard import label_for

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", batch.name) or batch.is_symlink() or batch.is_junction():
        raise ValueError("Use a regular batch directory with a short ASCII ID.")
    manifest = read(batch / "READY.json")
    if manifest.get("capture_mode") != "native_grayscale_camera":
        raise ValueError("Preserve provenance and declare native grayscale camera capture.")
    for field in ("source", "rights"):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f"Supply the recording source and permission provenance: {field}.")
    names = manifest.get("classes")
    if names not in (CLASSES, EXTENDED):
        raise ValueError("Class names/order must match traffic6 or custom10.")
    expected_paths = {}
    sessions = {"train": set(), "val": set()}
    frames = {"train": {}, "val": {}}
    seen_digests = set()
    for frame in manifest["frames"]:
        relative = Path(frame["image"])
        parts = relative.parts
        if (len(parts) != 3 or parts[0] != "images" or parts[1] not in frames or relative.suffix != ".png"
                or not re.fullmatch(r"[A-Za-z0-9_-]+[.]png", relative.name)):
            raise ValueError(f"Expected images/train or images/val with an ASCII PNG filename: {relative}")
        split = parts[1]
        session = frame["session_id"]
        if not isinstance(session, str) or not session.strip():
            raise ValueError("Each PNG requires its original recording session ID.")
        image = batch / relative
        label = label_for(image)
        if image in expected_paths or image.resolve().parent != batch.resolve() / "images" / split:
            raise ValueError(f"Repeated path or link outside the batch: {image}")
        if not image.is_file() or not label.is_file() or label.resolve().parent != batch.resolve() / "labels" / split:
            raise ValueError(f"Missing local PNG or YOLO label: {image}")
        pixels = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if pixels is None or pixels.ndim != 2 or pixels.dtype.name != "uint8":
            raise ValueError(f"Expected a readable 8-bit single-channel PNG: {image}")
        image_hash = digest(image)
        if image_hash in seen_digests:
            raise ValueError(f"Duplicate image bytes in the train/validation set: {image}")
        seen_digests.add(image_hash)
        sessions[split].add(session)
        frames[split][image_hash] = {"session_id": session, "label_sha256": digest(label)}
        expected_paths[image] = split

    for split in frames:
        directory = batch / "images" / split
        if not directory.is_dir() or set(directory.iterdir()) != {p for p, s in expected_paths.items() if s == split}:
            raise ValueError(f"READY.json and the actual image folder differ: {directory}")
        if len(sessions[split]) < 2:
            raise ValueError(f"At least two distinct recordings are required for {split} development data.")
    if sessions["train"] & sessions["val"]:
        raise ValueError("A recording session appears in both train and validation.")
    if previous:
        if names != previous["classes"] or frames["val"] != previous["frames"]["val"]:
            raise ValueError("Keep the committed class schema and camera developer validation frames fixed.")
        old_train = previous["frames"]["train"]
        if any(frames["train"].get(key) != value for key, value in old_train.items()):
            raise ValueError("Supply cumulative training frames with the committed prior images/labels.")
        if not frames["train"].keys() - old_train.keys():
            raise ValueError("No new camera training frames.")
    return {"classes": names, "frames": frames, "ready_sha256": digest(batch / "READY.json"),
            "recording_counts": {key: len(value) for key, value in sessions.items()}}


def process_batch(batch, attempt, update):
    import yaml
    from roadguard import inspect_data

    previous = read(DATA_STATE)
    if previous.get("batch") == batch.name:
        atomic_json(attempt / "result.json", previous["last_result"])
        return previous["last_result"]["status"]
    document = validate_batch(batch, previous)
    validation_json = attempt / "dataset_receipt.json"
    if validation_json.exists() and read(validation_json) != document:
        raise ValueError("A previously started input batch has changed.")
    atomic_json(validation_json, document)
    data = attempt / "camera_gray.yaml"
    yaml_data = {"path": str(batch), "train": "images/train", "val": "images/val",
                 "channels": 1, "names": dict(enumerate(document["classes"]))}
    if not data.exists():
        data.write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    elif yaml.safe_load(data.read_text(encoding="utf-8")) != yaml_data:
        raise ValueError("The prepared dataset specification changed.")
    checked = inspect_data(data)
    if any(item["missing_classes"] for item in checked["splits"].values()):
        raise ValueError("Train and development data must cover every declared class.")
    if any(not item["negative_images"] for item in checked["splits"].values()):
        raise ValueError("Include explicitly labeled target-free frames in both development splits.")
    atomic_json(attempt / "label_checks.json", checked)
    incumbent = previous.get("incumbent") or {"weights": str(ORIGINAL), "sha256": ORIGINAL_HASH}
    existing_job = read(attempt / "job.json")
    if existing_job and incumbent["sha256"] != existing_job["initial_weights_sha256"]:
        raise ValueError("The pending batch has a different incumbent.")
    if existing_job:
        incumbent = {"weights": existing_job["model"], "sha256": existing_job["initial_weights_sha256"]}
    if digest(incumbent["weights"]) != incumbent["sha256"]:
        raise ValueError("The selected initialization weights changed.")
    run = ROOT / "runs/train" / f"traffic6_camera_gray_{batch.name}"
    job = existing_job or {"created_at": now(), "model": incumbent["weights"],
                           "initial_weights_sha256": incumbent["sha256"], "data": str(data),
                           "run_dir": str(run), "imgsz": 640, "batch": 8, "workers": 2,
                           "device": "0", "epochs": 7, "patience": 3, "seed": 20261117,
                           "lr0": 0.00002, "freeze": list(range(2, 11)), "warmup_epochs": 1, "close_mosaic": 0,
                           "quality_guard": {"absolute_floor": 0.0, "max_drop_from_peak": 0.02,
                                             "consecutive": 2, "first_checked_epoch": 2}}
    if not existing_job:
        atomic_json(attempt / "job.json", job)
        journal("camera_learning_batch_prepared",
                f"Codex AI 自动检查相机灰度训练/开发批次 {batch.name}。真实来源/许可由数据提交者记录，"
                f"按录像场次隔离、目录/哈希/单通道/标签检查通过。训练最多7轮，配置在 {attempt}。")

    if STOP.exists() or (CONTROL / "STOP.json").exists():
        return "paused"
    if read(CONTROL / "job.json").get("run_dir") != str(run):
        if run.exists() or not install_job(job, AUDIT, attempt):
            return "paused"
    update("training", batch=batch.name, run=str(run))
    if STOP.exists() or (CONTROL / "STOP.json").exists():
        return "paused"
    state = read(CONTROL / "state.json")
    if not state:
        launch(clear_stop=False)
        if not (CONTROL / "state.json").exists():
            return "paused"
    state = wait_for_worker(run)
    atomic_json(attempt / "worker_state.json", state)
    shutil.copyfile(CONTROL / "console.log", attempt / "training_console.log")
    if state["status"] == "paused" or STOP.exists() or (CONTROL / "STOP.json").exists():
        return "paused"
    if state["status"] != "finished":
        raise RuntimeError(f"Camera training stopped unexpectedly: {state.get('error')}")

    update("evaluating", batch=batch.name, run=str(run))
    candidate = run / "weights/best.pt"
    if Path(state["best_weights"]) != candidate:
        raise ValueError("Worker reported different best weights.")
    result_file = attempt / "verified_candidate.json"
    if result_file.exists():
        comparison = read(result_file)
    else:
        eval_folder = attempt / ("evaluation_" + uuid4().hex[:12])
        command = [sys.executable, str(ROOT / "scripts/evaluate_camera_models.py"), "--batch", str(batch),
                   "--baseline", incumbent["weights"], "--candidate", str(candidate), "--out", str(eval_folder)]
        atomic_json(attempt / "evaluation_command.json", {"argv": command})
        with (attempt / f"{eval_folder.name}_actual.log").open("xb") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        comparison = read(eval_folder / "comparison.json")
        atomic_json(result_file, comparison)
    if (STOP.exists() or (CONTROL / "STOP.json").exists()):
        return "paused"
    if (validate_batch(batch, previous) != document or comparison["candidate_sha256"] != digest(candidate)
            or comparison["baseline_sha256"] != incumbent["sha256"]):
        raise ValueError("Input provenance or model hashes changed during the run.")
    accepted = comparison["accepted"] and state.get("stop_reason") != "validation_drop"
    if accepted:
        incumbent = {"weights": str(candidate), "sha256": comparison["candidate_sha256"],
                     "status": "development_candidate_only", "batch": batch.name,
                     "comparison": str(result_file), "updated_at": now()}
    status = "accepted_as_development_candidate" if accepted else "rejected_on_development"
    receipt = {"status": status, "at": now(), "epochs": state["epoch_saved"], "comparison": str(result_file)}
    atomic_json(DATA_STATE, {**document, "batch": batch.name, "incumbent": incumbent, "last_result": receipt})
    atomic_json(attempt / "result.json", receipt)
    journal("camera_learning_batch_complete",
            f"Codex AI 自动完成相机灰度批次 {batch.name}，保存 {state['epoch_saved']} 轮。"
            f"同样误报预算的开发结果：{status}，证据在 {attempt}。未运行独立道路验收。")
    return status


def watch():
    process = psutil.Process()
    identity = {"pid": process.pid, "created": process.create_time()}

    def update(status, **extra):
        atomic_json(STATE, {**identity, "status": status, "updated_at": now(), **extra})

    with lock(AUDIT / "watcher.lock"):
        update("waiting_for_labeled_camera_data")
        while not STOP.exists():
            control_state = read(CONTROL / "state.json")
            if (CONTROL / "STOP.json").exists():
                update("paused_by_stop_button")
                return
            control_run = control_state.get("run_dir", "")
            candidates = sorted(p for p in QUEUE.iterdir() if p.is_dir() and (p / "READY.json").is_file())
            status = "waiting_for_labeled_camera_data"
            for batch in candidates:
                attempt = AUDIT / "batches" / batch.name
                if (attempt / "result.json").exists():
                    continue
                owns_run = read(attempt / "job.json").get("run_dir") == control_run
                if not owns_run and (control_state.get("status") != "finished" or live(control_state)):
                    status = "waiting_for_other_training"
                    break
                attempt.mkdir(parents=True, exist_ok=True)
                try:
                    outcome = process_batch(batch, attempt, update)
                except (ValueError, KeyError, TypeError) as failure:
                    atomic_json(attempt / "result.json", {"status": "input_or_evaluation_rejected", "at": now(),
                                                          "error": str(failure)})
                    journal("camera_learning_batch_rejected",
                            f"相机灰度批次 {batch.name} 未通过检查。原始原因已写入 {attempt / 'result.json'}。")
                    break
                except Exception:
                    atomic_json(attempt / "execution_failure.json", {"at": now(), "error": traceback.format_exc()})
                    update("execution_failed", batch=batch.name, failure=str(attempt / "execution_failure.json"))
                    journal("camera_learning_failure", f"灰度改进出错，实际异常见 {attempt / 'execution_failure.json'}。")
                    return
                if outcome == "paused":
                    update("paused")
                    return
                break
            update(status)
            for _ in range(SCAN_SECONDS):
                if STOP.exists():
                    break
                time.sleep(1)
        update("stopped")


def watcher_alive():
    try:
        handle = (AUDIT / "watcher.lock").open("rb")
    except FileNotFoundError:
        return False
    with handle:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError:
            # A restricted shell can still see the Windows file lock held by the background process.
            return True
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "status", "stop", "watch"))
    command = parser.parse_args().command
    AUDIT.mkdir(parents=True, exist_ok=True)
    QUEUE.mkdir(parents=True, exist_ok=True)
    if command == "status":
        print(json.dumps({**read(STATE), "watcher_alive": watcher_alive(), "queue": str(QUEUE)},
                         indent=2, ensure_ascii=False))
    elif command == "stop":
        atomic_json(STOP, {"requested_at": now()})
        state = read(STATE)
        if state.get("status") == "training" and state.get("run") == read(CONTROL / "job.json").get("run_dir"):
            atomic_json(CONTROL / "STOP.json", {"requested_at": now(), "source": "camera_learning_watcher"})
        print("Requested watcher stop. Active camera training saves at the epoch boundary.")
    elif command == "watch":
        watch()
    else:
        with lock(AUDIT / "watcher_launch.lock"):
            if watcher_alive():
                print("Camera learning watcher is already active.")
                return
            STOP.unlink(missing_ok=True)
            args = [sys.executable, str(Path(__file__).resolve()), "watch"]
            env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
            with (AUDIT / "watcher_console.log").open("ab", buffering=0) as log:
                process = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                                           env=env)
            print(f"Camera learning watcher launch requested (PID {process.pid}).")


if __name__ == "__main__":
    main()
