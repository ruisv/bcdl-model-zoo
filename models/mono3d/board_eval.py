#!/usr/bin/env python3
"""On the board: KITTI val end to end through BCDL, written as KITTI label files.

Original PNG + calib P2 -> BCDL's documented preprocessing (the same transform
calib.py defines) -> Mono3dDetector.detect (BPU + BCDL's C++ decode) -> one
KITTI label .txt per frame. Score them on the host with kitti_ap.py.

This is the path a deployment runs, which matters for the number: the decode
here floors the heatmap row index, while upstream SMOKE's `select_topk` divides
(true division since torch 1.5) and leaks the column into the projected
centre's y. Scoring raw board outputs with upstream's decoder therefore reads
lower than this — compare builds through the same path, never across paths.

conf_thresh is 0.01 (what AP needs: the low-score tail is where the recall
curve ends); filter `score > 0.25` afterwards for the deployment default.

usage (board, BCDL installed):
    python board_eval.py --hbm mono3d_m3_384x1280_tsplit_nashm.hbm \\
        --kitti /path/to/kitti/object/training --out preds/tsplit
    (--kitti holds image_2/, calib/ and ImageSets/val.txt; labels are not needed here)
"""
import argparse
import os
import time

import cv2
import numpy as np

import bcdl

NAMES = {0: "Car", 1: "Cyclist", 2: "Pedestrian"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hbm", required=True)
    ap.add_argument("--kitti", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    ids = [l.strip() for l in open(os.path.join(a.kitti, "ImageSets", a.split + ".txt")) if l.strip()]
    if a.limit:
        ids = ids[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    cfg = bcdl.Mono3dConfig()
    cfg.conf_thresh = 0.01
    det = bcdl.Mono3dDetector(bcdl.Engine(a.hbm), cfg)

    t_pre, t_det, nbox = [], [], 0
    for i, idx in enumerate(ids):
        with open(os.path.join(a.kitti, "calib", idx + ".txt")) as f:
            P2 = next(l for l in f if l.startswith("P2:")).split()[1:]
        P2 = np.array(P2, np.float64).reshape(3, 4)
        K = bcdl.CameraIntrinsics(float(P2[0, 0]), float(P2[1, 1]), float(P2[0, 2]), float(P2[1, 2]))
        bgr = cv2.imread(os.path.join(a.kitti, "image_2", idx + ".png"), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        xf = bcdl.compute_mono3d_feature_xform(w, h, 1280, 384)
        m = np.float32([[xf.scale, 0, xf.pad_x], [0, xf.scale, xf.pad_y]])
        rgb = cv2.warpAffine(bgr, m, (1280, 384))[..., ::-1].astype(np.float32) / 255.0
        x = np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])
        t1 = time.perf_counter()
        boxes = det.detect(x, w, h, K)
        t2 = time.perf_counter()
        t_pre.append(t1 - t0)
        t_det.append(t2 - t1)
        with open(os.path.join(a.out, idx + ".txt"), "w") as f:
            for b in boxes:
                x1, y1, x2, y2 = b.box2d
                f.write("%s 0.0 0 %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n"
                        % (NAMES.get(b.class_id, "DontCare"), b.alpha, x1, y1, x2, y2,
                           b.h, b.w, b.l, b.x, b.y, b.z, b.yaw, b.score))
        nbox += len(boxes)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(ids)}  preprocess {np.median(t_pre) * 1e3:.1f} ms, "
                  f"detect {np.median(t_det) * 1e3:.1f} ms (median)", flush=True)
    print(f"[board_eval] {len(ids)} frames, {nbox} boxes -> {a.out}; preprocess median "
          f"{np.median(t_pre) * 1e3:.1f} ms, detect (BPU + decode) min {min(t_det) * 1e3:.1f} "
          f"median {np.median(t_det) * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
