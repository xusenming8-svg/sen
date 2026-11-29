"""Package a trusted Ultralytics detection checkpoint for local inference."""

import argparse
from pathlib import Path

import torch
from ultralytics.utils.patches import torch_load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Trusted local training checkpoint")
    parser.add_argument("destination", type=Path, help="New inference checkpoint")
    args = parser.parse_args()

    checkpoint = torch_load(args.source, map_location="cpu")
    model = checkpoint.get("ema") or checkpoint["model"]
    inference_args = {"task": "detect", "imgsz": checkpoint["train_args"]["imgsz"]}
    model.args = inference_args
    model.pt_path = args.destination.name
    model.criterion = None
    model.eval()
    model.requires_grad_(False)

    metadata = {key: checkpoint[key] for key in ("date", "version", "license", "docs")}
    with args.destination.open("xb") as destination:
        torch.save({**metadata, "model": model, "train_args": inference_args}, destination)


if __name__ == "__main__":
    main()
