# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Modernized: use torchvision.ops instead of custom C extension
from torchvision.ops import RoIPool as _TorchvisionROIPool
from torchvision.ops import roi_pool as _torchvision_roi_pool
import torch
from torch import nn
from torch.nn.modules.utils import _pair


def roi_pool(input, rois, output_size, spatial_scale):
    """Wrapper matching the original function signature."""
    return _torchvision_roi_pool(
        input, rois, _pair(output_size), spatial_scale
    )


class ROIPool(nn.Module):
    def __init__(self, output_size, spatial_scale):
        super(ROIPool, self).__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale

    def forward(self, input, rois):
        return roi_pool(input, rois, self.output_size, self.spatial_scale)

    def __repr__(self):
        tmpstr = self.__class__.__name__ + "("
        tmpstr += "output_size=" + str(self.output_size)
        tmpstr += ", spatial_scale=" + str(self.spatial_scale)
        tmpstr += ")"
        return tmpstr
