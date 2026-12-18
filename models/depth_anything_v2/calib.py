#!/usr/bin/env python3
"""[2/3] PTQ calibration data, and the evaluation images, for Depth Anything V2 at 518x686.

**This file is the single definition of the model's host-side preprocessing**:

    centre-crop to the input's aspect (686:518), then cv2.resize to 686x518 with
    INTER_CUBIC (Depth Anything V2's own interpolation);
    BGR -> RGB, / 255, ImageNet mean / std, CHW float32

The normalisation is not compiled into the model (`featuremap` + `no_preprocess`),
so the calibration data is already normalised: hb_compile does not apply
`norm_type` to float32 calibration data. (BCDL's own test stretches the image
to 686x518 instead of cropping it; the model does not care which, the
calibration only needs the same pixel statistics.)

Three sources, so that the ranges cover outdoor driving, the KITTI camera and
indoor scenes alike, drawn with one seeded shuffle each:

    nuScenes   samples/CAM_*/*.jpg   150 drawn: 70 calibration, 80 evaluation
    KITTI      training/image_2      140 drawn: 60 calibration, 80 evaluation
    OIV7       indoor images         160 drawn: 70 calibration, 90 evaluation

200 calibration images and 250 evaluation images, disjoint. The evaluation set
is written as uint8 PNGs (already 686x518), so the float model and the board are
fed the same pixels (metrics.py, board_eval.py). Any set of images of the scenes
the model will see does as well; this one is what the shipped build used, and
running this script on the same datasets reproduces it file for file.

Writes the calibration set through common/calib_pack.py like every recipe here.

usage: python calib.py --nuscenes DIR --kitti DIR --oiv7 DIR [--config config.yaml] [--eval-dir eval]
       --nuscenes holds samples/CAM_*/; --kitti holds training/image_2/; --oiv7 is a directory
       of indoor JPEGs (the shipped build used an OIV7 indoor subset)
"""
import argparse
import glob
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from calib_pack import load_config, pack  # noqa: E402

H, W = 518, 686
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_resize(bgr):
    """Original BGR image -> the 686x518 BGR image the model sees."""
    import cv2
    h, w = bgr.shape[:2]
    a = W / H
    if w / h > a:
        cw = int(round(h * a))
        x0 = (w - cw) // 2
        bgr = bgr[:, x0:x0 + cw]
    else:
        ch = int(round(w / a))
        y0 = (h - ch) // 2
        bgr = bgr[y0:y0 + ch]
    return cv2.resize(bgr, (W, H), interpolation=cv2.INTER_CUBIC)


def normalise(bgr):
    """686x518 BGR uint8 -> the model input, CHW float32."""
    rgb = bgr[..., ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1))


def draw(nuscenes, kitti, oiv7):
    rnd = random.Random(0)

    def pick(pattern, n):
        fs = sorted(glob.glob(pattern))
        rnd.shuffle(fs)
        if len(fs) < n:
            raise SystemExit(f"{pattern}: {len(fs)} files, need {n}")
        return fs[:n]
    nus = pick(os.path.join(nuscenes, "samples", "CAM_*", "*.jpg"), 150)
    kit = pick(os.path.join(kitti, "training", "image_2", "*.png"), 140)
    oiv = pick(os.path.join(oiv7, "*.jpg"), 160)
    return nus[:70] + kit[:60] + oiv[:70], nus[70:150] + kit[60:140] + oiv[70:160]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--nuscenes", required=True)
    ap.add_argument("--kitti", required=True)
    ap.add_argument("--oiv7", required=True)
    ap.add_argument("--eval-dir", default=os.path.join(HERE, "eval"))
    a = ap.parse_args()

    import cv2
    calib, evaluation = draw(a.nuscenes, a.kitti, a.oiv7)
    roots = (a.nuscenes, a.kitti, a.oiv7)

    def rel(p):   # sources recorded without this machine's paths
        for r in roots:
            if os.path.abspath(p).startswith(os.path.abspath(r) + os.sep):
                return os.path.join(os.path.basename(os.path.abspath(r)), os.path.relpath(p, r))
        return os.path.basename(p)

    def read(p):
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"cannot read {p}")
        return crop_resize(bgr)

    # Through the PNG, as the evaluation images are: what is calibrated on is exactly
    # what a uint8 frame at the model's size gives.
    def arrays():
        for p in calib:
            ok, png = cv2.imencode(".png", read(p))
            yield normalise(cv2.imdecode(png, cv2.IMREAD_COLOR))

    cfg = load_config(a.config)
    out = pack(cfg.inputs[0], arrays(), sources=[rel(p) for p in calib])
    print(f"[calib] {len(calib)} images -> {out}")

    os.makedirs(a.eval_dir, exist_ok=True)
    with open(os.path.join(a.eval_dir, "sources.txt"), "w") as lst:
        for i, p in enumerate(evaluation):
            cv2.imwrite(os.path.join(a.eval_dir, f"{i:04d}.png"), read(p))
            lst.write(f"{i:04d} {rel(p)}\n")
    print(f"[calib] {len(evaluation)} evaluation images -> {a.eval_dir}")


if __name__ == "__main__":
    main()
