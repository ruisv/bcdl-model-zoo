#!/usr/bin/env python3
"""How close the board's depth is to the float model's, on calib.py's evaluation set.

The float reference is export.py's ONNX on the same PNGs the board gets (--float writes it).
The model's output is relative inverse depth, determined only up to scale and shift, so per
image the board output is least-squares scale+shift aligned to the float one before:

  AbsRel    mean |aligned - float| / float, over pixels whose float value is at least 5% of
            that image's 99th percentile (drops the sky and the far field, where a relative
            error on a near-zero inverse depth means nothing)
  delta1    share of those pixels within a factor of 1.25
  Pearson   correlation over all pixels (scale- and shift-invariant)
  cosine    over all pixels, raw

usage: python metrics.py --float <dav2s_518x686.onnx> <eval dir> <float.npy>
       python metrics.py <float.npy> <board.npy> [<board2.npy> ...]
"""
import glob
import os
import sys

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def float_reference(onnx_path, eval_dir, out_path):
    import cv2
    import onnxruntime as ort
    files = sorted(glob.glob(os.path.join(eval_dir, "*.png")))
    s = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    out = np.empty((len(files), 518, 686), np.float32)
    for i, f in enumerate(files):
        rgb = cv2.imread(f)[..., ::-1].astype(np.float32) / 255.0
        x = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        out[i] = s.run(None, {"image": x})[0].reshape(518, 686)
    np.save(out_path, out)
    print(f"[metrics] float reference: {len(files)} images -> {out_path}")


def score(ref, b):
    ar, d1, pr, cs = [], [], [], []
    for r, y in zip(ref, b):
        r = r.ravel().astype(np.float64)
        y = y.ravel().astype(np.float64)
        s, t = np.linalg.lstsq(np.stack([y, np.ones_like(y)], 1), r, rcond=None)[0]
        ya = s * y + t
        m = r >= 0.05 * np.percentile(r, 99)
        ar.append(np.mean(np.abs(ya[m] - r[m]) / r[m]))
        ratio = np.maximum(ya[m] / r[m], r[m] / np.maximum(ya[m], 1e-9))
        d1.append(np.mean((ratio < 1.25) & (ya[m] > 0)))
        pr.append(np.corrcoef(r, y)[0, 1])
        cs.append(float(r @ y / (np.linalg.norm(r) * np.linalg.norm(y) + 1e-12)))
    return map(np.array, (ar, d1, pr, cs))


def main():
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == "--float":
        return float_reference(*a[1:])
    if len(a) < 2:
        sys.exit(__doc__)
    ref = np.load(a[0])
    for p in a[1:]:
        b = np.load(p).astype(np.float32)
        if b.shape != ref.shape:
            sys.exit(f"{p}: shape {b.shape}, reference {ref.shape}")
        ar, d1, pr, cs = score(ref, b)
        print(f"{os.path.basename(p)}: AbsRel {ar.mean():.4f} (p95 {np.percentile(ar, 95):.4f}) | "
              f"delta1 {d1.mean():.4f} (min {d1.min():.4f}) | Pearson {pr.mean():.5f} (min {pr.min():.4f}) | "
              f"cosine {cs.mean():.5f} (min {cs.min():.4f})")


if __name__ == "__main__":
    main()
