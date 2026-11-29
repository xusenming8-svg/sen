"""Compare Road Guard models on the fixed six-class development validation split."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import gc
import hashlib
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadguard import configure, load_dataset

configure()

import torch
import yaml
from ultralytics import YOLO, __version__ as ultralytics_version
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.nn.tasks import DetectionModel

from compare_vehicle_operating_points import NAMES, counts

THRESHOLDS = (0.10, 0.25)
MATCH_OUTCOMES = ("tp", "fp", "fn")
PROTOCOL = dict(split="val", imgsz=640, batch=2, device="0", workers=0, rect=False,
                conf=0.001, iou=0.7, max_det=300, quantize=None, plots=False, save_json=False)


def now():
    return datetime.now(ZoneInfo("America/Tijuana")).isoformat(timespec="seconds")


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=lambda x: x.item()) + "\n",
                    encoding="utf-8")


class TrafficValidator(DetectionValidator):
    def __init__(self, *, expected_channels, output, **kwargs):
        super().__init__(**kwargs)
        self.expected_channels = expected_channels
        self.output = output
        self.fixed_counts = {threshold: torch.zeros((3, len(NAMES)), dtype=torch.int64)
                             for threshold in THRESHOLDS}

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        shape = tuple(batch["img"].shape)
        if shape != (2, self.expected_channels, 640, 640):
            raise ValueError(f"Unexpected validation input shape: {shape}")
        return batch

    def init_metrics(self, model):
        super().init_metrics(model)
        by_name = {name: class_id for class_id, name in model.names.items()}
        original_ids = [by_name[name] for name in NAMES]
        # Set the prediction filter after data loading so six-class ground truth is never filtered by COCO IDs.
        self.args.classes = original_ids
        self.class_lookup = torch.full((len(model.names),), -1, device=self.device, dtype=torch.long)
        self.class_lookup[original_ids] = torch.arange(len(NAMES), device=self.device)
        self.names = dict(enumerate(NAMES))
        self.metrics.names = self.names

    def postprocess(self, preds):
        outputs = super().postprocess(preds)
        for item in outputs:
            item["cls"] = self.class_lookup[item["cls"].long()].float()
        return outputs

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for index, pred in enumerate(preds):
            target = self._prepare_batch(index, batch)
            labels = [{"class_id": int(c), "xyxy": box}
                      for c, box in zip(target["cls"].tolist(), target["bboxes"].tolist())]
            selected = pred["conf"] >= min(THRESHOLDS)
            boxes = pred["bboxes"][selected].tolist()
            class_ids = pred["cls"][selected].tolist()
            scores = pred["conf"][selected].tolist()
            predictions = [{"class_id": int(c), "confidence": score, "xyxy": box}
                           for c, score, box in zip(class_ids, scores, boxes)]
            for threshold in THRESHOLDS:
                self.fixed_counts[threshold] += torch.tensor(counts(predictions, labels, threshold))
            self.output.write(json.dumps({"image": Path(target["im_file"]).name, "ground_truth": labels,
                                          "predictions_at_conf_gte_0.10": predictions}) + "\n")


def convert_to_gray(model):
    converted = DetectionModel(deepcopy(model.yaml), ch=1, verbose=False)
    converted.load(model)
    before, after = model.state_dict(), converted.state_dict()
    first = "model.0.conv.weight"
    torch.testing.assert_close(after[first], before[first].sum(dim=1, keepdim=True), rtol=0, atol=0)
    if set(before) != set(after):
        raise ValueError("Model layers changed during grayscale conversion.")
    for key in before.keys() - {first}:
        if not torch.equal(before[key], after[key]):
            raise ValueError(f"Pretrained tensor was not carried over: {key}")
    converted.names = dict(model.names)
    return converted


def evaluate(label, weights, channels, data, out):
    print(f"{now()} | {label} | {channels} input channel(s) | {weights}", flush=True)
    wrapper = YOLO(str(weights))
    source_channels = wrapper.model.model[0].conv.in_channels
    if channels == 1 and source_channels == 3:
        wrapper.model = convert_to_gray(wrapper.model)
    if wrapper.model.model[0].conv.in_channels != channels:
        raise ValueError("Checkpoint/model channels do not match validation input.")
    validators = []
    with (out / f"{label}_predictions.jsonl").open("x", encoding="utf-8") as output:
        def validator_factory(**kwargs):
            validator = TrafficValidator(expected_channels=channels, output=output, **kwargs)
            validators.append(validator)
            return validator

        metrics = wrapper.val(validator=validator_factory, data=str(data), project=str(out), name=label, **PROTOCOL)
    validator, = validators
    if validator.seen != 300:
        raise ValueError(f"Expected 300 validation images, evaluated {validator.seen}")
    operating_points = {}
    for threshold, totals in validator.fixed_counts.items():
        operating_points[str(threshold)] = {
            name: dict(zip(MATCH_OUTCOMES, totals[:, index].tolist()))
            for index, name in enumerate(NAMES)
        }
    if any(sum(operating_points["0.25"][name][key] for key in ("tp", "fn")) != expected
           for name, expected in {"car": 275, "bus": 33}.items()):
        raise ValueError("Validation ground-truth counts changed.")
    result = dict(completed_at=now(), label=label, weights=str(weights), weights_sha256=sha256(weights),
                  channels=channels, source_channels=source_channels, data=str(data), images=validator.seen,
                  metrics=metrics.results_dict, per_class=metrics.summary(), counts=operating_points,
                  mean_stage_ms=metrics.speed)
    write_json(out / f"{label}.json", result)
    print(f"{label} mAP50-95={metrics.box.map:.6f} | conf=0.25 {operating_points['0.25']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    config, dataset = load_dataset(args.data)
    if config.get("channels") != 1 or config.get("test"):
        raise ValueError("This experiment expects a single-channel train/validation-only YAML.")
    cfg_color = out / "rgb_eval.yaml"
    if not args.candidate:
        cfg_color.write_text(yaml.safe_dump(dict(config, channels=3), sort_keys=False), encoding="utf-8")
        retained = json.loads((ROOT / "evidence/current_development_candidate.json").read_text(encoding="utf-8"))
        retained_weights = Path(retained["weights"])
        if sha256(retained_weights) != retained["sha256"]:
            raise ValueError("Retained reference checkpoint hash mismatch.")
        checkpoints = [("original_n", ROOT / "models/yolo26n.pt"),
                       ("original_s", ROOT / "models/yolo26s.pt"),
                       ("retained_s", retained_weights)]
        jobs = [(f"{name}_{mode}", weights, channels, config_path)
                for name, weights in checkpoints
                for mode, channels, config_path in (("rgb", 3, cfg_color), ("gray", 1, args.data))]
    else:
        jobs = [("finetuned_n_gray", args.candidate, 1, args.data)]
    report = dict(started_at=now(), protocol=PROTOCOL, matching_iou=0.50, matching="same-class greedy",
                  fixed_conf_thresholds=THRESHOLDS, bbox_coordinates="640x640 model input space",
                  dataset_manifest_sha256=sha256(dataset / "manifest.json"),
                  grayscale_config_sha256=sha256(args.data), gpu=torch.cuda.get_device_name(0),
                  torch=torch.__version__, ultralytics=ultralytics_version,
                  scope="Existing 300 COCO development images. No test split or native camera footage.",
                  models=[])
    for job in jobs:
        report["models"].append(evaluate(*job, out))
        gc.collect()
        torch.cuda.empty_cache()
        write_json(out / "comparison.json", report)
    report["completed_at"] = now()
    write_json(out / "comparison.json", report)


if __name__ == "__main__":
    main()
