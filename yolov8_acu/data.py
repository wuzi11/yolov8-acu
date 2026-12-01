"""Figure 5 keypoint order and LabelMe conversion for one face per image."""

import json
import math
from pathlib import Path


# The printed codes and left-to-right numbering follow Figure 5, which is
# the annotation convention for this reproduction.
POINT_TYPES = ("BL2", "EX-HN4", "EX-HN5", "ST2", "ST7", "SI18", "LI20", "LI19", "ST6", "ST4", "EX-HN19")
KEYPOINTS = tuple(f"{code}_{side}" for code in POINT_TYPES for side in ("image_left", "image_right"))
FLIP_INDEX = tuple(index ^ 1 for index in range(len(KEYPOINTS)))


def _normalized_point(point, width, height):
    x, y = point
    if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= width and 0 <= y <= height):
        raise ValueError(f"Point lies outside the image: {point}")
    return x / width, y / height


def labelme_to_pose(annotation):
    """Return one YOLO pose row from a LabelMe rectangle and named point shapes."""
    width = annotation["imageWidth"]
    height = annotation["imageHeight"]
    if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
        raise ValueError("imageWidth and imageHeight must be positive")

    shapes = annotation["shapes"]
    boxes = [shape for shape in shapes if shape["label"] == "face" and shape["shape_type"] == "rectangle"]
    if len(boxes) != 1 or len(boxes[0]["points"]) != 2:
        raise ValueError("Expected exactly one face rectangle with two corner points")

    first, second = (_normalized_point(point, width, height) for point in boxes[0]["points"])
    x1, x2 = sorted((first[0], second[0]))
    y1, y2 = sorted((first[1], second[1]))
    if x1 == x2 or y1 == y2:
        raise ValueError("The face rectangle must have positive width and height")

    keypoints = {}
    for shape in shapes:
        if shape["shape_type"] != "point":
            continue
        name = shape["label"].strip()
        if name.isdecimal() and 1 <= int(name) <= len(KEYPOINTS):
            name = KEYPOINTS[int(name) - 1]
        if name not in KEYPOINTS or name in keypoints or len(shape["points"]) != 1:
            raise ValueError(f"Unknown, duplicate, or invalid keypoint: {name}")
        x, y = _normalized_point(shape["points"][0], width, height)
        visibility = 1 if (shape.get("flags") or {}).get("occluded") else 2
        keypoints[name] = (x, y, visibility)
    if not keypoints:
        raise ValueError("The annotation must contain at least one labeled keypoint")

    values = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
    for name in KEYPOINTS:
        values.extend(keypoints.get(name, (0, 0, 0)))
    return "0 " + " ".join(f"{value:.8g}" for value in values)


def convert_directory(source, output):
    """Validate all inputs before writing one label per annotation."""
    files = sorted(Path(source).glob("*.json"))
    if not files:
        raise ValueError(f"No LabelMe JSON files found in {source}")
    labels = {}
    for path in files:
        try:
            annotation = json.loads(path.read_text(encoding="utf-8"))
            image = Path(annotation.get("imagePath") or path.name)
            name = image.stem + ".txt"
            if name in labels:
                raise ValueError(f"Duplicate image stem: {image.stem}")
            labels[name] = labelme_to_pose(annotation) + "\n"
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path.name}: {error}") from error

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, label in labels.items():
        (output / name).write_text(label, encoding="utf-8")
    return len(labels)
