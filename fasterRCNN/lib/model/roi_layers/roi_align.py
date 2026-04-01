# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Modernized: use torchvision.ops instead of custom C extension
from torchvision.ops import RoIAlign as _TorchvisionROIAlign
from torchvision.ops import roi_align as _torchvision_roi_align
import torch
from torch import nn
from torch.nn.modules.utils import _pair


def roi_align(input, rois, output_size, spatial_scale, sampling_ratio):
    """Wrapper matching the original function signature."""
    return _torchvision_roi_align(
        input, rois, _pair(output_size), spatial_scale, sampling_ratio
    )


class ROIAlign(nn.Module):
    def __init__(self, output_size, spatial_scale, sampling_ratio):
        super(ROIAlign, self).__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio

    def forward(self, input, rois):
        return roi_align(
            input, rois, self.output_size, self.spatial_scale, self.sampling_ratio
        )

    def __repr__(self):
        tmpstr = self.__class__.__name__ + "("
        tmpstr += "output_size=" + str(self.output_size)
        tmpstr += ", spatial_scale=" + str(self.spatial_scale)
        tmpstr += ", sampling_ratio=" + str(self.sampling_ratio)
        tmpstr += ")"
        return tmpstr
