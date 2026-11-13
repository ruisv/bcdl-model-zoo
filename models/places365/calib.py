#!/usr/bin/env python3
"""Calibration set for the Places365 scene classifier.

Places365-Standard validation, one image from each of 120 different classes
(seeded), written to calib_ids.txt so the board evaluation can exclude them.
Preprocess = the official one (resize 256x256, centre crop 224, RGB); the
ImageNet mean/std is applied by common/calib_pack.pack() from config.yaml, so
this file hands it raw 0-255 RGB CHW.
"""
import argparse, os, random, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from calib_pack import load_config, pack  # noqa: E402
sys.path.insert(0, HERE)
from eval_float import prep_u8  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="Places365 directory: places365_val.txt + val_256/")
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    spec = load_config(a.config).inputs[0]
    lines = [l.split() for l in open(os.path.join(a.data, "places365_val.txt"))]
    by_cls = {}
    for f, c in lines:
        by_cls.setdefault(int(c), []).append(f)
    rng = random.Random(0)
    classes = rng.sample(sorted(by_cls), a.n)
    files = [rng.choice(by_cls[c]) for c in classes]
    with open(os.path.join(HERE, "calib_ids.txt"), "w") as fo:
        fo.write("\n".join(files) + "\n")
    arrays = [np.ascontiguousarray(prep_u8(cv2.imread(os.path.join(a.data, "val_256", f))).transpose(2, 0, 1)
                                   ).astype(np.float32) for f in files]
    print(f"[calib] {len(arrays)} Places365 val frames (one per class), 224x224")
    pack(spec, arrays, sources=[{"index": i, "source": f} for i, f in enumerate(files)])


if __name__ == "__main__":
    main()
