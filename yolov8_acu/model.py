"""YOLOv8-ACU model with ECA, Slim-neck and GIoU on Ultralytics 8.3.70."""

import math
from pathlib import Path

import torch
from torch import nn
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.nn.modules import C2f, SPPF, Conv, Pose
from ultralytics.nn.tasks import PoseModel
from ultralytics.utils.loss import BboxLoss, v8PoseLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist
from ultralytics.utils.torch_utils import initialize_weights

from .data import KEYPOINTS


MODEL_CONFIG = Path(__file__).with_name("yolov8n-acu.yaml")
KEYPOINT_SHAPE = (len(KEYPOINTS), 3)


class ECA(nn.Module):
    """Reweight channels using a local 1-D convolution on pooled features."""

    def __init__(self, channels):
        super().__init__()
        kernel = int(abs((math.log2(channels) + 1) / 2))
        kernel += 1 - kernel % 2
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.attention = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, features):
        pooled = self.pool(features).flatten(2).transpose(1, 2)
        weights = self.attention(pooled).sigmoid().transpose(1, 2).unsqueeze(-1)
        return features * weights


class GSConv(nn.Module):
    """Combine a regular convolution with a depthwise branch and interleave channels."""

    def __init__(self, in_channels, out_channels, kernel=1, stride=1, activation=True):
        super().__init__()
        if out_channels % 2:
            raise ValueError("GSConv requires an even output channel count")
        hidden = out_channels // 2
        self.conv = Conv(in_channels, hidden, kernel, stride, act=activation)
        self.depthwise = Conv(hidden, hidden, 5, 1, g=hidden, act=activation)

    def forward(self, features):
        primary = self.conv(features)
        secondary = self.depthwise(primary)
        return torch.stack((primary, secondary), dim=2).flatten(1, 2)


class VoVGSCSP(nn.Module):
    """Fuse a projected feature with its GSConv branch, as in Figure 4."""

    def __init__(self, in_channels, out_channels, repeats):
        super().__init__()
        hidden = out_channels // 2
        self.project = Conv(in_channels, hidden, 1)
        blocks = []
        for _ in range(repeats):
            blocks.extend((GSConv(hidden, hidden, kernel=1), GSConv(hidden, hidden, kernel=3)))
        self.blocks = nn.Sequential(*blocks)
        self.fuse = Conv(2 * hidden, out_channels, 1)

    def forward(self, features):
        projected = self.project(features)
        return self.fuse(torch.cat((self.blocks(projected), projected), dim=1))


class GIoUBboxLoss(BboxLoss):
    """Ultralytics box-loss interface, with GIoU and the original DFL term."""

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        weights = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        overlap = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, GIoU=True)
        loss_iou = ((1.0 - overlap) * weights).sum() / target_scores_sum

        loss_dfl = pred_dist.new_zeros(())
        if self.dfl_loss is not None:
            bins = self.dfl_loss.reg_max
            distances = bbox2dist(anchor_points, target_bboxes, bins - 1)
            dfl = self.dfl_loss(pred_dist[fg_mask].reshape(-1, bins), distances[fg_mask])
            loss_dfl = (dfl * weights).sum() / target_scores_sum

        return loss_iou, loss_dfl


class ACUPoseModel(PoseModel):
    """YOLOv8n pose graph with the shape-preserving changes from Figure 2."""

    def __init__(self, verbose=True):
        super().__init__(str(MODEL_CONFIG), nc=1, data_kpt_shape=KEYPOINT_SHAPE, verbose=False)
        layers = self.model
        if len(layers) != 24 or not isinstance(layers[9], SPPF) or not isinstance(layers[23], Pose):
            raise RuntimeError("Unexpected YOLOv8n pose graph")

        replacements = {10: ECA(layers[9].cv2.conv.out_channels)}
        for index in (13, 16, 19, 22):
            layer = layers[index]
            if not isinstance(layer, C2f):
                raise RuntimeError(f"Expected a C2f placeholder at layer {index}")
            replacements[index] = VoVGSCSP(layer.cv1.conv.in_channels, layer.cv2.conv.out_channels, len(layer.m))
        for index in (17, 20):
            layer = layers[index]
            if not isinstance(layer, Conv):
                raise RuntimeError(f"Expected a downsampling placeholder at layer {index}")
            conv = layer.conv
            replacements[index] = GSConv(conv.in_channels, conv.out_channels, conv.kernel_size[0], conv.stride[0])

        for index, replacement in replacements.items():
            replacement.i = layers[index].i
            replacement.f = layers[index].f
            replacement.type = type(replacement).__name__
            replacement.np = sum(parameter.numel() for parameter in replacement.parameters())
            initialize_weights(replacement)
            layers[index] = replacement
        self.task = "pose"
        self.names = {0: "face"}
        if verbose:
            self.info()

    def init_criterion(self):
        criterion = v8PoseLoss(self)
        criterion.bbox_loss = GIoUBboxLoss(criterion.reg_max).to(criterion.device)
        return criterion


class ACUTrainer(PoseTrainer):
    """Train the custom graph with Ultralytics' data and training pipeline."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.data["nc"] != 1 or tuple(self.data["kpt_shape"]) != KEYPOINT_SHAPE:
            raise ValueError("The dataset must declare one face class and kpt_shape: [22, 3]")
        model = ACUPoseModel(verbose=verbose)
        if weights is not None:
            model.load(weights)
        return model
