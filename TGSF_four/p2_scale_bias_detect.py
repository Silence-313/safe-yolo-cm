import math
import copy
import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.nn.modules import DFL
from ultralytics.utils.tal import make_anchors, dist2bbox


class P2ScaleBiasDetect(nn.Module):
    """
    YOLOv11 Detect Head for P2ScaleBiasHead

    输入:  [P2', P3', P4', P5']
    输出:  与 YOLOv11 Detect 完全一致
    """

    dynamic = False
    export = False
    format = None
    max_det = 300
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)
    legacy = False
    xyxy = False

    def __init__(
        self,
        nc: int = 80,
        reg_max: int = 16,
        end2end: bool = False,
        ch: tuple = (),
    ):
        super().__init__()

        # -------- basic --------
        if isinstance(nc, list):
            nc = nc[0]
        self.nc = nc

        assert len(ch) == 4, "P2ScaleBiasDetect requires P2–P5 (4 scales)"

        self.nl = len(ch)              # 4
        self.reg_max = reg_max
        self.no = nc + reg_max * 4
        self.stride = torch.zeros(self.nl)

        # -------- channels --------
        c2 = max(16, ch[0] // 4, reg_max * 4)
        c3 = max(ch[0], min(nc, 100))

        # -------- box head --------
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(c, c2, 3),
                Conv(c2, c2, 3),
                nn.Conv2d(c2, 4 * reg_max, 1),
            )
            for c in ch
        )

        # -------- cls head --------
        if self.legacy:
            self.cv3 = nn.ModuleList(
                nn.Sequential(
                    Conv(c, c3, 3),
                    Conv(c3, c3, 3),
                    nn.Conv2d(c3, nc, 1),
                )
                for c in ch
            )
        else:
            self.cv3 = nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(c, c, 3), Conv(c, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, nc, 1),
                )
                for c in ch
            )

        self.dfl = DFL(reg_max) if reg_max > 1 else nn.Identity()

        # -------- end2end --------
        if end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def one2many(self):
        return dict(box_head=self.cv2, cls_head=self.cv3)

    @property
    def one2one(self):
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3)

    @property
    def end2end(self):
        return hasattr(self, "one2one_cv2")

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward_head(self, x, box_head=None, cls_head=None):
        if box_head is None or cls_head is None:
            return {}

        bs = x[0].shape[0]
        boxes = torch.cat(
            [box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)],
            dim=-1,
        )
        scores = torch.cat(
            [cls_head[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)],
            dim=-1,
        )
        return dict(boxes=boxes, scores=scores, feats=x)

    def forward(self, x):
        preds = self.forward_head(x, **self.one2many)

        if self.end2end:
            x_detach = [xi.detach() for xi in x]
            one2one = self.forward_head(x_detach, **self.one2one)
            preds = {"one2many": preds, "one2one": one2one}

        if self.training:
            return preds

        y = self._inference(preds["one2one"] if self.end2end else preds)

        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))

        return y if self.export else (y, preds)

    # ------------------------------------------------------------------
    # inference utils
    # ------------------------------------------------------------------
    def _inference(self, x):
        dbox = self._decode_boxes(x)
        return torch.cat((dbox, x["scores"].sigmoid()), 1)

    def _decode_boxes(self, x):
        shape = x["feats"][0].shape
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (
                a.transpose(0, 1)
                for a in make_anchors(x["feats"], self.stride, 0.5)
            )
            self.shape = shape

        boxes = self.dfl(x["boxes"])
        return dist2bbox(
            boxes,
            self.anchors.unsqueeze(0),
            xywh=not self.end2end and not self.xyxy,
            dim=1,
        ) * self.strides

    # ------------------------------------------------------------------
    # bias
    # ------------------------------------------------------------------
    def bias_init(self):
        for i, (a, b) in enumerate(zip(self.cv2, self.cv3)):
            a[-1].bias.data[:] = 2.0
            b[-1].bias.data[: self.nc] = math.log(
                5 / self.nc / (640 / self.stride[i]) ** 2
            )

        if self.end2end:
            for i, (a, b) in enumerate(zip(self.one2one_cv2, self.one2one_cv3)):
                a[-1].bias.data[:] = 2.0
                b[-1].bias.data[: self.nc] = math.log(
                    5 / self.nc / (640 / self.stride[i]) ** 2
                )

    # ------------------------------------------------------------------
    # postprocess (end2end)
    # ------------------------------------------------------------------
    def postprocess(self, preds):
        boxes, scores = preds.split([4, self.nc], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        return torch.cat([boxes, scores, conf], dim=-1)

    def get_topk_index(self, scores, max_det):
        bs, na, nc = scores.shape
        k = max_det if self.export else min(max_det, na)
        ori_idx = scores.max(-1)[0].topk(k)[1].unsqueeze(-1)
        scores = scores.gather(1, ori_idx.repeat(1, 1, nc))
        scores, index = scores.flatten(1).topk(k)
        idx = ori_idx[torch.arange(bs)[..., None], index // nc]
        return scores[..., None], (index % nc)[..., None].float(), idx

    def fuse(self):
        self.cv2 = self.cv3 = None
