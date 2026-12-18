#!/usr/bin/env python3
"""On the board: run a Depth Anything V2 .hbm over the evaluation PNGs through BCDL and save
the depth outputs for metrics.py.

The PNGs are calib.py's evaluation set, already 686x518; the input is normalised exactly as
calib.py normalises the calibration data. Prints the inference time (min / median).

usage: python board_eval.py <model.hbm> <eval dir> <out.npy>     -> [N,518,686] float16
"""
import glob
import os
import sys
import time

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    hbm, eval_dir, out_path = sys.argv[1:]
    import cv2
    import bcdl
    files = sorted(glob.glob(os.path.join(eval_dir, "*.png")))
    if not files:
        sys.exit(f"no PNGs in {eval_dir}")
    e = bcdl.Engine(hbm)
    out = np.empty((len(files), 518, 686), np.float16)
    t = []
    for i, f in enumerate(files):
        rgb = cv2.imread(f)[..., ::-1].astype(np.float32) / 255.0
        x = np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])
        t0 = time.perf_counter()
        y = e.infer([x])[0]
        t.append(time.perf_counter() - t0)
        out[i] = np.asarray(y, np.float32).reshape(518, 686)
    np.save(out_path, out)
    print(f"[board_eval] {len(files)} images -> {out_path}; infer min {min(t) * 1e3:.1f} ms, "
          f"median {np.median(t) * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
