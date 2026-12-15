#!/usr/bin/env python3
"""[2/3] PTQ calibration data: 200 KITTI training-split images.

**This file is the single definition of the model's host-side preprocessing**,
and it is the one BCDL documents for `Mono3dDetector`:

    s     = 1280 / orig_w                      # scale to the WIDTH
    pad_y = 384 / 2 - s * orig_h / 2           # centre the height (crop or pad)
    warpAffine(bgr, [[s, 0, 0], [0, s, pad_y]], (1280, 384))  # bilinear
    BGR -> RGB, / 255, ImageNet mean / std, CHW float32

That is SMOKE's own "fit the width, centre the height" transform, not a
letterbox; BCDL's `compute_mono3d_feature_xform` builds the same matrix. The
normalisation is not compiled into the model (`featuremap` + `no_preprocess`),
so the calibration data must already be normalised — hb_compile does not apply
`norm_type` to float32 calibration data.

The images come from the TRAINING split (Chen et al.'s 3712 / 3769 train / val
split of KITTI object). KITTI val is where the accuracy in expected.json is
measured, so calibrating on it would let the evaluation images set the ranges.

Writes through common/calib_pack.py like every recipe here.

usage: python calib.py --config config.yaml --kitti /path/to/kitti/object/training [--n 200]
       (--kitti holds image_2/ and ImageSets/train.txt)
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from calib_pack import load_config, pack  # noqa: E402

H, W = 384, 1280
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(bgr):
    """Original BGR image -> the model input, CHW float32 (normalised)."""
    import cv2
    h, w = bgr.shape[:2]
    s = W / w
    m = np.float32([[s, 0, 0], [0, s, H / 2.0 - s * h / 2.0]])
    rgb = cv2.warpAffine(bgr, m, (W, H))[..., ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--kitti", required=True, help="KITTI object 'training' dir")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import cv2
    ids = [l.strip() for l in open(os.path.join(a.kitti, "ImageSets", a.split + ".txt")) if l.strip()]
    pick = sorted(np.random.default_rng(a.seed).choice(len(ids), size=min(a.n, len(ids)),
                                                         replace=False))
    paths = [os.path.join(a.kitti, "image_2", ids[i] + ".png") for i in pick]

    def arrays():
        for p in paths:
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                raise SystemExit(f"cannot read {p}")
            yield preprocess(bgr)

    cfg = load_config(a.config)
    # Sources are recorded relative to the KITTI dir: the manifest says which
    # frames were used without carrying this machine's paths.
    out = pack(cfg.inputs[0], arrays(), sources=[os.path.relpath(p, a.kitti) for p in paths])
    print(f"[calib] {len(paths)} {a.split}-split images -> {out}")


if __name__ == "__main__":
    main()
