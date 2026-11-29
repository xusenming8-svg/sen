"""Run a bounded sequence of Road Guard single-channel fine-tuning trials."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from background_training import CONTROL, MAP_KEY, ROOT, atomic_json, launch, live, lock, now, read

CLASSES = {"car": 2, "bus": 4}
STAGES = (
    {"name": "frozen_backbone", "freeze": 11, "lr0": 0.00005, "epochs": 7},
    {"name": "gray_stem_and_head", "freeze": list(range(2, 11)), "lr0": 0.00002, "epochs": 7},
)
MIN_GAIN = 0.002
MAX_DROP = 0.010
GUARD_MARGIN = 0.015
GUARD_STREAK = 2
FIRST_CHECKED_EPOCH = 2
PROTOCOL_KEYS = ("protocol", "dataset_manifest_sha256", "grayscale_config_sha256",
                 "matching_iou", "fixed_conf_thresholds")


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def journal(kind, summary):
    command = [sys.executable, str(ROOT / "scripts/record_step.py"), "--kind", kind, "--summary", summary]
    subprocess.run(command, cwd=ROOT, check=True)


def load_matching(reference):
    spec = importlib.util.spec_from_file_location("gray_fp_reference", reference / "compare_gray_matched_fp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sweep, module.read_predictions


def check_reference(reference):
    report = read(reference / "baseline/comparison.json")
    model, = (entry for entry in report["models"] if entry["label"] == "original_n_gray")
    data = reference / "data_gray.yaml"
    if model["weights_sha256"] != digest(model["weights"]) or report["grayscale_config_sha256"] != digest(data):
        raise ValueError("Reference weights or grayscale dataset specification changed.")
    if model["channels"] != 1 or model["images"] != 300 or report["protocol"]["split"] != "val":
        raise ValueError("Unexpected reference validation protocol.")
    manifest = ROOT / "datasets/traffic6_random5000_v1/manifest.json"
    if report["dataset_manifest_sha256"] != digest(manifest):
        raise ValueError("Dataset manifest changed after the recorded baseline.")
    return report, model, data


def install_job(job, audit, stage):
    control_root = CONTROL.parent.resolve(strict=True)
    archive = control_root / f"background_training_before_{audit.name}_{stage.name}"
    staging = control_root / f"background_training_staging_{audit.name}_{stage.name}"
    for path in (CONTROL, archive, staging):
        if path.is_symlink() or path.is_junction() or path.resolve().parent != control_root:
            raise ValueError(f"Unexpected control path: {path}")
    state = read(CONTROL / "state.json")
    if live(state) or state.get("status") != "finished":
        raise RuntimeError(f"The previous training job is not safely finished: {state.get('status')}")
    if (CONTROL / "STOP.json").exists():
        return False

    old_state = digest(CONTROL / "state.json")
    mapping = {"source": str(CONTROL), "archive": str(archive), "old_state_sha256": old_state}
    atomic_json(stage / "control_archive_plan.json", mapping)
    if archive.exists() or staging.exists():
        raise FileExistsError("A prior archive/staging path already exists.")
    staging.mkdir()
    atomic_json(staging / "job.json", job)
    CONTROL.rename(archive)
    try:
        staging.rename(CONTROL)
    except OSError:
        archive.rename(CONTROL)
        raise

    if old_state != digest(archive / "state.json"):
        raise ValueError("Archived control changed during the switch.")
    atomic_json(stage / "control_archive_mapping.json", {**mapping, "completed_at": now()})
    # A stop that landed just before the prior directory was archived still applies to this campaign.
    if (archive / "STOP.json").exists():
        atomic_json(CONTROL / "STOP.json", read(archive / "STOP.json"))
    return not (CONTROL / "STOP.json").exists()


def wait_for_worker(run):
    while True:
        state = read(CONTROL / "state.json")
        status = state.get("status")
        if state.get("run_dir") != str(run):
            raise ValueError("Training control points at a different run.")
        if status in {"finished", "paused", "failed"} and not live(state):
            return state
        if status == "starting" and time.time() - state["launch_time"] > 60:
            raise RuntimeError("Training worker did not start within 60 seconds.")
        if status not in {"starting", "finished", "paused", "failed"} and not live(state):
            raise RuntimeError(f"Training worker disappeared while {status}.")
        time.sleep(3)


def compare(reference_report, baseline, stage, best_weights, incumbent, sweep, read_predictions,
            baseline_predictions):
    report = read(stage / "evaluation/comparison.json")
    for field in PROTOCOL_KEYS:
        if reference_report[field] != report[field]:
            raise ValueError(f"Validation protocol changed: {field}")
    item, = report["models"]
    if item["source_channels"] != 1 or item["images"] != 300 or item["weights_sha256"] != digest(best_weights):
        raise ValueError("Expected the evaluated best weight to be a native one-channel checkpoint.")
    rows = read_predictions(stage / "evaluation/finetuned_n_gray_predictions.jsonl")
    truth = {row["image"]: row["ground_truth"] for row in rows}
    if len(rows) != 300 or truth != {row["image"]: row["ground_truth"] for row in baseline_predictions}:
        raise ValueError("Evaluation images or labels changed.")
    matched = {}
    for name, class_id in CLASSES.items():
        budget = baseline["counts"]["0.25"][name]["fp"]
        curve = list(sweep(rows, class_id))
        fixed = next(point for point in reversed(curve)
                     if point["threshold"] is None or point["threshold"] >= 0.25)
        if any(fixed[key] != item["counts"]["0.25"][name][key] for key in ("tp", "fp")):
            raise ValueError(f"Prediction sweep and fixed-threshold evaluation disagree for {name}.")
        matched[name] = next(point for point in reversed(curve) if point["fp"] <= budget)

    score = float(item["metrics"][MAP_KEY])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid validation mAP: {score}")
    gain = score - incumbent["map"]
    vehicle_safe = all(matched[name]["tp"] >= incumbent["matched_fp"][name]["tp"] for name in CLASSES)
    return {
        "weights": str(best_weights), "sha256": item["weights_sha256"], "map": score, "map_gain": gain,
        "counts_at_conf_025": item["counts"]["0.25"], "matched_fp": matched,
        "accepted": gain >= MIN_GAIN and vehicle_safe, "stop_due_to_drop": gain < -MAX_DROP,
        "vehicle_counts_maintained": vehicle_safe,
    }


def run_campaign(audit, reference, progress):
    reference_report, baseline, data = check_reference(reference)
    sweep, read_predictions = load_matching(reference)
    baseline_predictions = read_predictions(reference / "baseline/original_n_gray_predictions.jsonl")
    incumbent = {"weights": baseline["weights"], "sha256": baseline["weights_sha256"],
                 "map": baseline["metrics"][MAP_KEY],
                 "matched_fp": {name: baseline["counts"]["0.25"][name] for name in CLASSES}}
    policy = {"hard_epoch_budget": sum(stage["epochs"] for stage in STAGES), "stages": STAGES,
              "per_stage_patience": 3, "min_map_gain": MIN_GAIN, "max_map_drop_vs_incumbent": MAX_DROP,
              "epoch_guard": {"absolute_margin_vs_incumbent": GUARD_MARGIN, "max_drop_from_peak": MAX_DROP,
                              "consecutive": GUARD_STREAK, "first_checked_epoch": FIRST_CHECKED_EPOCH},
              "initial_baseline": incumbent, "data": str(data),
              "vehicle_policy": "Both car and bus TP must meet the current best at the original n FP budgets.",
              "development_scope": reference_report["scope"]}
    atomic_json(audit / "policy.json", policy)
    journal("grayscale_improvement_start",
            f"用户授权继续灰度专项微调，Codex AI 固定对照、指标和停止阈值于 {audit / 'policy.json'}。"
            "计划最多两阶段、共14轮，每阶段 patience=3。在本阶段下限以内才继续下一阶段。")
    status = "max_stages"
    results = []
    for index, spec in enumerate(STAGES, 1):
        stage = audit / f"{index}_{spec['name']}"
        stage.mkdir()
        run = ROOT / "runs/train" / f"traffic6_yolo26n_gray_{audit.name}_{index}"
        if run.exists():
            raise FileExistsError(run)
        if digest(incumbent["weights"]) != incumbent["sha256"]:
            raise ValueError("The selected starting weights have changed.")

        job = {
            "created_at": now(), "model": incumbent["weights"], "data": str(data), "run_dir": str(run),
            "initial_weights_sha256": incumbent["sha256"], "imgsz": 640, "batch": 8, "workers": 2,
            "device": "0", "seed": 20261117, "patience": 3, "warmup_epochs": 1, "close_mosaic": 0,
            "quality_guard": {"absolute_floor": incumbent["map"] - GUARD_MARGIN,
                              "max_drop_from_peak": MAX_DROP, "consecutive": GUARD_STREAK,
                              "first_checked_epoch": FIRST_CHECKED_EPOCH},
            **spec,
        }
        atomic_json(stage / "job.json", job)
        if not install_job(job, audit, stage):
            status = "user_stop_requested"
            break
        progress(status="training", stage=index, trial=str(stage), run=str(run), results=results)
        launch(clear_stop=False)
        if not (CONTROL / "state.json").exists() and (CONTROL / "STOP.json").exists():
            status = "user_stop_requested"
            break
        state = wait_for_worker(run)
        atomic_json(stage / "worker_state.json", state)
        shutil.copyfile(CONTROL / "console.log", stage / "training_console.log")
        if state["status"] == "failed":
            raise RuntimeError(f"Training worker failed: {state.get('error')}")
        if state["status"] == "paused" or (CONTROL / "STOP.json").exists():
            status = "user_stop_requested"
            break

        best_weights = run / "weights/best.pt"
        if Path(state["best_weights"]) != best_weights:
            raise ValueError("Worker reported different best weights.")
        progress(status="evaluating", stage=index, trial=str(stage), run=str(run), results=results)
        command = [sys.executable, str(ROOT / "scripts/evaluate_grayscale.py"), "--out", str(stage / "evaluation"),
                   "--data", str(data), "--candidate", str(best_weights)]
        atomic_json(stage / "evaluation_command.json", {"argv": command})
        with (stage / "evaluation_actual.log").open("xb") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)

        result = compare(reference_report, baseline, stage, best_weights, incumbent, sweep, read_predictions,
                         baseline_predictions)
        result.update(stage=index, name=spec["name"], epochs=state["epoch_saved"],
                      training_best_fitness=state["best_fitness"], worker_stop_reason=state.get("stop_reason"))
        results.append(result)
        atomic_json(stage / "result.json", result)
        if result["accepted"]:
            incumbent = result
            atomic_json(audit / "accepted_grayscale_candidate.json", incumbent)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        journal("grayscale_improvement_stage",
                f"阶段 {index} 完成 {state['epoch_saved']} 轮，验证复测 {result['map']:.6f}，"
                f"相对当前参考变化 {result['map_gain']:+.6f}，采用={result['accepted']}。"
                f"训练、匹配结果、权重哈希和原始评估保存在 {stage}。")
        if (CONTROL / "STOP.json").exists():
            status = "user_stop_requested"
            break
        if result["stop_due_to_drop"] or state.get("stop_reason") == "validation_drop":
            status = "validation_drop"
            break
    return {"status": status, "results": results, "best_development_reference": incumbent,
            "completed_at": now(), "total_epochs_evaluated": sum(item["epochs"] for item in results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    audit = args.out.resolve()
    with lock(CONTROL.parent / "grayscale_improvement.lock"):
        audit.mkdir(parents=True, exist_ok=True)
        if (audit / "campaign_state.json").exists():
            raise FileExistsError("This campaign has already been started.")

        def progress(**info):
            atomic_json(audit / "campaign_state.json", {"updated_at": now(), **info})

        progress(status="preparing")
        try:
            outcome = run_campaign(audit, args.reference.resolve(strict=True), progress)
            atomic_json(audit / "campaign_result.json", outcome)
            progress(**outcome)
            journal("grayscale_improvement_complete",
                    f"按已记录的规则结束本次有界单通道灰度迭代。停止原因 {outcome['status']}，"
                    f"共复测 {len(outcome['results'])} 个候选，证据和模型选择见 {audit / 'campaign_result.json'}。"
                    "历史彩色参考权重指针保留，未使用测试集或真实摄像头视频。")
        except Exception:
            error = traceback.format_exc()
            progress(status="failed", error=error)
            journal("grayscale_improvement_failure",
                    f"有界灰度迭代执行异常，实际异常已保存在 {audit / 'campaign_state.json'}；已有产物保留。")
            raise


if __name__ == "__main__":
    main()
