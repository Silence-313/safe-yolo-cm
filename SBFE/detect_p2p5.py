import torch
from ultralytics.nn.modules.head import Detect


class DetectP2P5(Detect):
    """
    YOLO11-Compatible Detect Head (P2-P5 version)

    Input : [P2, P3, P4, P5]
    Output: training / inference compatible with Ultralytics pipeline
    """

    def __init__(self, nc=80, reg_max=16, end2end=False, ch=(256, 256, 256, 256)):
        super().__init__(nc, reg_max, end2end, tuple(ch))

    # Inherit Detect.forward and other behaviors from Detect
