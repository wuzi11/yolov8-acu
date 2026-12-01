"""YOLOv8-ACU commands for annotation conversion, training, evaluation and inference."""

import argparse
import json
from pathlib import Path

from .data import KEYPOINTS, convert_directory


def _with_runtime_options(parser):
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu", help="cpu or a CUDA device index")
    parser.add_argument("--batch", type=int, default=4)


def main():
    parser = argparse.ArgumentParser(prog="yolov8-acu", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert-labelme", help="Convert LabelMe annotations to pose labels")
    convert.add_argument("source", help="Directory containing LabelMe JSON files")
    convert.add_argument("output", help="Destination for YOLO label text files")

    train = commands.add_parser("train", help="Train the ACU model from scratch")
    _with_runtime_options(train)
    train.add_argument("--data", required=True, help="Path to the dataset YAML")
    train.add_argument("--epochs", type=int, default=75)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--project", default="runs/pose")
    train.add_argument("--name", default="acu")

    evaluate = commands.add_parser("val", help="Evaluate a trained checkpoint")
    _with_runtime_options(evaluate)
    evaluate.add_argument("--weights", required=True)
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--split", choices=("val", "test"), default="val")

    predict = commands.add_parser("predict", help="Emit per-image detections as JSON lines")
    _with_runtime_options(predict)
    predict.add_argument("--weights", required=True)
    predict.add_argument("--source", required=True)
    predict.add_argument("--conf", type=float, default=0.25)
    predict.add_argument("--save", action="store_true", help="Also save annotated images")

    args = parser.parse_args()
    if args.command == "convert-labelme":
        try:
            total = convert_directory(args.source, args.output)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"Converted {total} annotation files.")
        return

    if args.command == "train":
        from .model import ACUTrainer, MODEL_CONFIG

        trainer = ACUTrainer(overrides={
            "model": str(MODEL_CONFIG),
            "data": args.data,
            "epochs": args.epochs,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "device": args.device,
            "workers": args.workers,
            "seed": args.seed,
            "project": args.project,
            "name": args.name,
            "optimizer": "AdamW",
            "lr0": 0.01,
            "momentum": 0.937,
            "pretrained": False,
            "amp": False,
            "plots": False,
        })
        trainer.train()
        return

    from ultralytics import YOLO

    from .model import KEYPOINT_SHAPE

    weights = Path(args.weights)
    if weights.suffix != ".pt" or not weights.is_file():
        parser.error("--weights must point to a local, trusted .pt checkpoint")
    model = YOLO(weights, task="pose")
    if tuple(getattr(model.model.model[-1], "kpt_shape", ())) != KEYPOINT_SHAPE:
        parser.error(f"Expected an ACU checkpoint with {len(KEYPOINTS)} keypoints")
    if args.command == "val":
        metrics = model.val(
            data=args.data, split=args.split, batch=args.batch, imgsz=args.imgsz,
            device=args.device, workers=0, plots=False,
        )
        print(json.dumps({key: float(value) for key, value in metrics.results_dict.items()}, indent=2))
        return

    for result in model.predict(
        args.source, stream=True, batch=args.batch, imgsz=args.imgsz, device=args.device,
        conf=args.conf, save=args.save, verbose=False,
    ):
        detections = []
        for box, score, points in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.keypoints.data.tolist()):
            detections.append({"box_xyxy": box, "score": score, "keypoints": dict(zip(KEYPOINTS, points))})
        print(json.dumps({"image": result.path, "detections": detections}))


if __name__ == "__main__":
    main()
