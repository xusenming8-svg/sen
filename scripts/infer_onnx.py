"""Run single-image Road Guard inference with ONNX Runtime on a CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps

LABELS = ("person", "bicycle", "car", "motorcycle", "bus", "truck")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional annotated image")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    if model_input.shape not in ([1, 1, 640, 640], [1, 3, 640, 640]):
        parser.error("Expected a Road Guard ONNX model with 640 x 640 input")
    _, channels, height, width = model_input.shape

    with Image.open(args.source) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
    scale = min(width / original.width, height / original.height)
    resized = (max(1, round(original.width * scale)), max(1, round(original.height * scale)))
    left, top = (width - resized[0]) // 2, (height - resized[1]) // 2
    mode, padding = ("L", 114) if channels == 1 else ("RGB", (114, 114, 114))
    canvas = Image.new(mode, (width, height), padding)
    canvas.paste(original.convert(mode).resize(resized, Image.Resampling.BILINEAR), (left, top))
    batch = np.asarray(canvas, dtype=np.float32).reshape(height, width, channels)
    batch = np.ascontiguousarray(batch.transpose(2, 0, 1)[None] / 255)

    (output,) = session.run(None, {model_input.name: batch})
    if output.shape != (1, 300, 6) or not np.isfinite(output).all():
        raise ValueError("Unexpected Road Guard detection output")

    detections = []
    for x1, y1, x2, y2, score, category in output[0][output[0, :, 4] >= args.conf]:
        label = LABELS[int(category)]
        coords = (
            min(max((x1 - left) / scale, 0), original.width),
            min(max((y1 - top) / scale, 0), original.height),
            min(max((x2 - left) / scale, 0), original.width),
            min(max((y2 - top) / scale, 0), original.height),
        )
        detections.append({"name": label, "confidence": float(score), "xyxy": list(map(float, coords))})

    if args.output:
        draw = ImageDraw.Draw(original)
        for detection in detections:
            box = detection["xyxy"]
            draw.rectangle(box, outline="lime", width=3)
            draw.text((box[0], max(0, box[1] - 13)), detection["name"], fill="lime")
        original.save(args.output)

    print(json.dumps(detections, ensure_ascii=False))


if __name__ == "__main__":
    main()
