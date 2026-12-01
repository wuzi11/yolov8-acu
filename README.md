# YOLOv8-ACU reproduction

An independent implementation of [YOLOv8-ACU](https://doi.org/10.3389/fnbot.2024.1355857), the facial keypoint detection model described by Yuan and colleagues in *Frontiers in Neurorobotics* (2024). It uses the paper's YOLOv8n pose graph, ECA after SPPF, GSConv and VoV-GSCSP in the neck, and GIoU for bounding-box regression. The other YOLOv8 pose loss terms are inherited from Ultralytics.

## Install

Use Python 3.10 through 3.12. The commands default to CPU. Use `--device 0` on a machine with a supported CUDA installation.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

## Prepare annotations

Copy `configs/acupoints.example.yaml` and set its `path` to the dataset root. Put images in `images/train`, `images/val`, and optionally `images/test`, with corresponding YOLO pose labels in `labels/train`, `labels/val`, and `labels/test`.

Each label has one face class, a normalized `cx cy w h` box, and 22 normalized `x y visibility` triples. Figure 5 shows 11 point types on both sides. The order below follows the figure's numbering and printed codes. The first item in each pair refers to the left of the image as displayed.

| Slots (1-based) | Code in Figure 5 |
| --- | --- |
| 1–2 | BL2 |
| 3–4 | EX-HN4 |
| 5–6 | EX-HN5 |
| 7–8 | ST2 |
| 9–10 | ST7 |
| 11–12 | SI18 |
| 13–14 | LI20 |
| 15–16 | LI19 |
| 17–18 | ST6 |
| 19–20 | ST4 |
| 21–22 | EX-HN19 |

For LabelMe JSON, use one rectangle labeled `face` with point shapes named `1` through `22` or `<code>_image_left` and `<code>_image_right`. An absent point has visibility `0`, a point flagged `occluded` has `1`, and other labeled points have `2`. Keep each split separate during conversion.

```sh
yolov8-acu convert-labelme annotations/train datasets/acupoints/labels/train
yolov8-acu convert-labelme annotations/val datasets/acupoints/labels/val
```

Acupoint-I in the paper uses an 80/20 training and validation split of 608 annotated frontal images selected from WIDER Face. Acupoint-II is a separate test set of 236 images. This repository contains the implementation and dataset format. The authors' original annotations, split manifests, and weights are needed to reproduce their reported results.

## Train, evaluate, and predict

```sh
yolov8-acu train --data acupoints.yaml --device 0
yolov8-acu val --data acupoints.yaml --weights runs/pose/acu/weights/best.pt --split test --device 0
yolov8-acu predict --weights runs/pose/acu/weights/best.pt --source path/to/image.jpg --save
```

The training defaults follow the paper for 75 epochs, batch size 4, AdamW, initial learning rate 0.01, momentum 0.937, and training from scratch. The 640-pixel input, Ultralytics 8.3.70 defaults for remaining options, and Slim-neck channel widths and kernels are reconstruction choices. The VoV-GSCSP branch follows the shared projection and skip concatenation in Figure 4. Evaluation reports box and pose metrics separately. Inference outputs boxes and named keypoint triples `[x, y, confidence]` in image coordinates.

Run `python tests/smoke.py` for a CPU check using generated markers. It covers LabelMe conversion, a short training run, evaluation, and checkpoint-based inference.

This implementation is for research. Use it with images you have permission to process.

## References and license

- Yuan et al. [YOLOv8-ACU: improved YOLOv8-pose for facial acupoint detection](https://doi.org/10.3389/fnbot.2024.1355857).
- Wang et al. [ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_ECA-Net_Efficient_Channel_Attention_for_Deep_Convolutional_Neural_Networks_CVPR_2020_paper.html).
- Li et al. [Slim-neck by GSConv](https://arxiv.org/abs/2206.02424).
- [Ultralytics 8.3.70](https://github.com/ultralytics/ultralytics/tree/v8.3.70), used under AGPL-3.0. See [LICENSE](LICENSE) for this reproduction.
