"""Exercise the CLI with generated markers. Run with `python tests/smoke.py`."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw
import yaml

from yolov8_acu.data import FLIP_INDEX, KEYPOINTS


def make_split(root, split, count):
    images = root / "images" / split
    annotations = root / "annotations" / split
    images.mkdir(parents=True)
    annotations.mkdir(parents=True)
    for index in range(count):
        stem = f"sample_{index}"
        shift = index % 4 - 2
        image = Image.new("RGB", (64, 64), "#294354")
        drawing = ImageDraw.Draw(image)
        drawing.rectangle((9 + shift, 7, 55 + shift, 57), outline="white", width=2)
        shapes = [{"label": "face", "shape_type": "rectangle", "points": [[9 + shift, 7], [55 + shift, 57]]}]
        for row in range(len(KEYPOINTS) // 2):
            y = 12 + 4 * row
            for column, x in enumerate((20 + shift, 44 + shift)):
                drawing.point((x, y), fill="orange")
                shapes.append({"label": str(2 * row + column + 1), "shape_type": "point", "points": [[x, y]]})
        image.save(images / f"{stem}.png")
        annotation = {"imagePath": f"{stem}.png", "imageWidth": 64, "imageHeight": 64, "shapes": shapes}
        (annotations / f"{stem}.json").write_text(json.dumps(annotation), encoding="utf-8")


def exercise(root):
    environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")

    def run(*arguments, capture=False):
        command = [sys.executable, "-m", "yolov8_acu.cli", *map(str, arguments)]
        return subprocess.run(command, cwd=root, env=environment, check=True, text=True, capture_output=capture)

    for split, count in (("train", 8), ("val", 4), ("test", 4)):
        make_split(root, split, count)
        run("convert-labelme", root / "annotations" / split, root / "labels" / split)
    settings = {
        "path": str(root), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {0: "face"}, "kpt_shape": [len(KEYPOINTS), 3], "flip_idx": list(FLIP_INDEX),
    }
    data = root / "data.yaml"
    data.write_text(yaml.safe_dump(settings), encoding="utf-8")
    weights = root / "runs" / "pose" / "acu" / "weights" / "best.pt"

    run("train", "--data", data, "--imgsz", "64", "--epochs", "1")
    run("val", "--data", data, "--weights", weights, "--split", "test", "--imgsz", "64")
    result = run(
        "predict", "--weights", weights, "--source", root / "images" / "test" / "sample_0.png",
        "--imgsz", "64", "--conf", "0", capture=True,
    )
    output = json.loads(result.stdout.strip().splitlines()[-1])
    if not output["detections"] or tuple(output["detections"][0]["keypoints"]) != KEYPOINTS:
        raise RuntimeError("Expected a prediction with 22 named keypoints")
    print("Smoke test passed: conversion, one CPU training epoch, test evaluation, and prediction.")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="yolov8-acu-smoke-") as directory:
        exercise(Path(directory))
