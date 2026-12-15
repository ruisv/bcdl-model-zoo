"""The network export.py loads: a SMOKE head on DINOv3 ViT-S/16 + a DPT neck.

    image 1x3x384x1280
      -> DINOv3 ViT-S/16 (timm `vit_small_patch16_dinov3.lvd1689m`), four
         intermediate layers (2, 5, 8, 11), final norm applied, patch tokens only
      -> DPT neck (the DPT head from the DINOv3 repo, readout 'ignore'), stride 2
      -> 3x3 stride-2 conv + GroupNorm + ReLU, stride 4
      -> SMOKE predictor: class heatmap (3) and regression (8)

Everything is 2-D and feed-forward: no deformable convolution, no cost volume,
no grid sampling. The SMOKE head and its geometry come from the SMOKE repo; the
DPT neck from the DINOv3 repo. Both are imported from checkouts you point at,
because neither is a pip package.

The checkpoint this recipe was built from is an in-house KITTI training and is
not distributed (see README.md, licence). Any checkpoint with this state_dict
layout exports the same way.
"""
import os
import sys

import torch
import torch.nn as nn


def _import_upstream(dinov3_repo, smoke_repo):
    for p in (dinov3_repo, smoke_repo):
        if not p or not os.path.isdir(p):
            raise SystemExit(f"upstream checkout not found: {p!r}")
        if p not in sys.path:
            sys.path.insert(0, p)
    from dinov3.eval.depth.models.dpt_head import DPTHead
    from smoke.config import cfg as smoke_cfg
    from smoke.modeling.heads.smoke_head.smoke_predictor import make_smoke_predictor
    return DPTHead, smoke_cfg, make_smoke_predictor


def smoke_config(smoke_cfg):
    """SMOKE's yacs config with the settings this model was trained with."""
    cfg = smoke_cfg.clone()
    cfg.DATASETS.DETECT_CLASSES = ("Car", "Cyclist", "Pedestrian")
    cfg.INPUT.TO_BGR = False                       # ImageNet RGB, as the backbone expects
    cfg.MODEL.SMOKE_HEAD.PREDICTOR = "SMOKEPredictor"
    cfg.MODEL.SMOKE_HEAD.USE_NORMALIZATION = "GN"
    cfg.MODEL.SMOKE_HEAD.NUM_CHANNEL = 256
    cfg.MODEL.BACKBONE.DOWN_RATIO = 4
    cfg.freeze()
    return cfg


class DINOv3Stride16(nn.Module):
    def __init__(self, indices=(2, 5, 8, 11)):
        super().__init__()
        import timm
        self.vit = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False,
                                     num_classes=0)
        self.indices = list(indices)
        self.embed_dim = self.vit.embed_dim

    def forward(self, x):
        feats = self.vit.forward_intermediates(x, indices=self.indices, norm=True,
                                               output_fmt="NCHW", intermediates_only=True)
        # The DPT reassemble takes [patch_map, cls_token] pairs; readout 'ignore'
        # never reads the second, so a pooled stand-in costs nothing.
        return [[f, f.mean(dim=(2, 3))] for f in feats]


class Mono3DNet(nn.Module):
    """State-dict layout: backbone.vit.*, neck.*, reduce.*, predictor.*"""

    def __init__(self, dinov3_repo, smoke_repo, neck_ch=256):
        super().__init__()
        DPTHead, smoke_cfg, make_smoke_predictor = _import_upstream(dinov3_repo, smoke_repo)
        self.backbone = DINOv3Stride16()
        c = self.backbone.embed_dim
        self.neck = DPTHead(in_channels=(c, c, c, c), channels=neck_ch,
                            post_process_channels=[96, 192, 384, 768],
                            readout_type="ignore", n_output_channels=neck_ch)
        self.reduce = nn.Sequential(
            nn.Conv2d(neck_ch, neck_ch, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(32, neck_ch), nn.ReLU(inplace=True))
        self.predictor = make_smoke_predictor(smoke_config(smoke_cfg), in_channels=neck_ch)


class RawHeads(nn.Module):
    """The deployable graph: the two head convolutions' RAW outputs.

    SMOKE's predictor applies sigmoid to the heatmap, sigmoid - 0.5 to the size
    channels and an L2 normalisation to the orientation pair, in place, which
    exports as ScatterND (not allowed on the BPU) plus a Div/ReduceL2. BCDL's
    decoder re-applies all three, so they stay out of the graph.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        f = self.net.reduce(self.net.neck.forward_features(self.net.backbone(x)))
        return self.net.predictor.class_head(f), self.net.predictor.regression_head(f)


def load(ckpt, dinov3_repo, smoke_repo):
    net = Mono3DNet(dinov3_repo, smoke_repo).eval()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"state_dict mismatch: missing {len(missing)} (e.g. {missing[:3]}), "
                         f"unexpected {len(unexpected)} (e.g. {unexpected[:3]})")
    return RawHeads(net).eval()
