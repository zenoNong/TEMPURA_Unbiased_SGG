# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Modernized: all imports now come from torchvision.ops wrappers
import torch
from .nms import nms
from .roi_align import ROIAlign
from .roi_align import roi_align
from .roi_pool import ROIPool
from .roi_pool import roi_pool

__all__ = ["nms", "roi_align", "ROIAlign", "roi_pool", "ROIPool"]
