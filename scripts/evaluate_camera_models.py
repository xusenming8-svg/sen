"""Compare two gray detectors on labeled, session-separated camera development frames."""
import argparse
import json
from pathlib import Path

from background_training import ROOT, atomic_json, now, read
from run_grayscale_improvement import digest, load_matching

REFERENCE = ROOT / "evidence/grayscale_finetune/20261117_213133"


def labels_for(path, shape):
    parts = list(path.parts)
    parts[-3] = "labels"
    height, width = shape
    labels = []
    for line in Path(*parts).with_suffix(".txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cid, x, y, w, h = map(float, line.split())
        labels.append({"class_id": int(cid),
                       "xyxy": [(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]})
    return labels


def predict(label, weights, dataset, names, out):
    from evaluate_grayscale import YOLO, convert_to_gray

    model = YOLO(str(weights))
    if model.model.model[0].conv.in_channels == 3:
        model.model = convert_to_gray(model.model)
    if model.model.model[0].conv.in_channels != 1:
        raise ValueError("Expected a native single-channel input.")
    lookup = {cid: names.index(name) for cid, name in model.names.items() if name in names}
    if not lookup:
        raise ValueError("Checkpoint has no shared classes.")
    if label == "candidate" and len(lookup) != len(names):
        raise ValueError("Candidate did not learn the declared class set.")

    rows = []
    expected = set(dataset.glob("*.png"))
    with (out / f"{label}_predictions.jsonl").open("x", encoding="utf-8") as log:
        for result in model.predict(source=str(dataset), stream=True, imgsz=640, batch=2, rect=False, device=0,
                                    conf=0.10, iou=0.7, max_det=300, classes=list(lookup), verbose=False, save=False):
            path = Path(result.path).resolve()
            expected.remove(path)
            if model.predictor.model.channels != 1 or model.predictor.dataset.bs != 2:
                raise ValueError("Predictor input channels or requested batch changed.")
            row = {"image": path.name, "ground_truth": labels_for(path, result.orig_shape),
                   "predictions_at_conf_gte_0.10": [
                       {"class_id": lookup[int(cid)], "confidence": confidence, "xyxy": box}
                       for cid, confidence, box in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                                       result.boxes.xyxy.tolist())]}
            log.write(json.dumps(row) + "\n")
            rows.append(row)
    if expected:
        raise ValueError("Prediction did not cover the complete development set.")
    return rows


def decide_comparison(baseline, candidate, names, sweep, required):
    results = {}
    for cid, name in enumerate(names):
        base_curve = list(sweep(baseline, cid))
        fixed = next(point for point in reversed(base_curve)
                     if point["threshold"] is None or point["threshold"] >= 0.25)
        curve = list(sweep(candidate, cid))
        within = next(point for point in reversed(curve) if point["fp"] <= fixed["fp"])
        ground_truth = sum(g["class_id"] == cid for row in baseline for g in row["ground_truth"])
        results[name] = {"ground_truth_boxes": ground_truth, "baseline": fixed, "candidate": within,
                         "delta_detected": within["tp"] - fixed["tp"]}
    deltas = [results[name]["delta_detected"] for name in required]
    return results, bool(deltas and min(deltas) >= 0 and sum(deltas) >= 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = read(args.batch / "READY.json")
    names = data["classes"]
    required = [name for name in ("car", "bus", "pole", "signboard", "bollard", "ebike") if name in names]
    sweep, _ = load_matching(REFERENCE)
    rows = [predict(label, weight, (args.batch / "images/val").resolve(), names, args.out)
            for label, weight in (("baseline", args.baseline), ("candidate", args.candidate))]
    reference_truth = [{row["image"]: row["ground_truth"] for row in result} for result in rows]
    if reference_truth[0] != reference_truth[1]:
        raise ValueError("Development images/labels changed during comparison.")
    results, accepted = decide_comparison(*rows, names, sweep, required)
    comparison = {"completed_at": now(), "accepted": accepted, "results": results, "required_classes": required,
                  "dev_images": len(rows[0]), "minimum_stored_conf": 0.10, "match_iou": 0.50,
                  "candidate": str(args.candidate), "candidate_sha256": digest(args.candidate),
                  "baseline": str(args.baseline), "baseline_sha256": digest(args.baseline),
                  "scope": "Camera frame-level development screening. Thresholds selected on development data."}
    atomic_json(args.out / "comparison.json", comparison)
    print(json.dumps(comparison, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
