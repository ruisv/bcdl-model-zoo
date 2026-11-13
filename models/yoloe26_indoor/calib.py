#!/usr/bin/env python3
"""Calibration set for the indoor YOLOE-26 build: letterboxed 640x640 indoor frames.

Domain: indoor scenes (rooms, halls, kitchens, offices, stairwells ...) from the
Open Images V7 validation split, chosen by eval_build_set.py and DISJOINT from
the evaluation images. Letterbox exactly like the runtime (centre, pad 114).

Normalisation goes through common/calib_pack.pack(), which applies what the
config declares (data_scale 1/255). This file hands it raw 0-255 RGB CHW and
must not scale a second time.
"""
import argparse, json, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from calib_pack import load_config, pack  # noqa: E402
sys.path.insert(0, HERE)
from eval_lib import letterbox  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="Open Images V7 directory prepared by eval_build_set.py")
    ap.add_argument("--limit", type=int, default=120)
    a = ap.parse_args()
    cfg = load_config(a.config)
    spec = cfg.inputs[0]
    ids = json.load(open(os.path.join(a.data, "indoor_calib.json")))[: a.limit]
    ev = {im["id"] for im in json.load(open(os.path.join(a.data, "indoor_eval.json")))["images"]}
    assert not (set(ids) & ev), "calibration overlaps the eval set"
    arrays, sources = [], []
    for i, iid in enumerate(ids):
        img = cv2.imread(os.path.join(a.data, "images", iid + ".jpg"))
        lb, _ = letterbox(img)
        rgb = lb[:, :, ::-1]
        arrays.append(np.ascontiguousarray(rgb.transpose(2, 0, 1)).astype(np.float32))
        sources.append({"index": i, "source": iid})
    print(f"[calib] {len(arrays)} indoor frames, 640x640 letterboxed")
    pack(spec, arrays, sources=sources)


if __name__ == "__main__":
    main()
