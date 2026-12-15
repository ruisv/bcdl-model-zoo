#!/usr/bin/env python3
"""On the host: KITTI Car AP (3D / BEV / 2D / AOS) of board_eval.py's label files, R40 and R11.

Uses traveller59/kitti-object-eval-python (numba). R40 — 40 recall points, the
official KITTI metric since 2019 — is the number to read. R11 is printed only
because older papers quote it, and on this model it misleads: at IoU 0.7 the
moderate and hard recall tops out near 0.2, so R11 counts two or three nonzero
points and moves in steps of 1/11 of the AP for differences that are not there.

`--min-score 0.25` scores the deployment threshold instead of the full curve.

usage:
    python kitti_ap.py --preds preds/tsplit --kitti /path/to/kitti/object/training \\
        --eval-repo /path/to/kitti-object-eval-python [--min-score 0.25]
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np

# [moderate, easy] x [bbox, bev, 3d] x class, as get_official_eval_result uses them.
OVERLAPS = np.stack([np.array([[0.7, 0.5, 0.5]] * 3),
                     np.array([[0.7, 0.5, 0.5], [0.5, 0.25, 0.25], [0.5, 0.25, 0.25]])])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--kitti", required=True, help="KITTI object 'training' dir (label_2/, ImageSets/)")
    ap.add_argument("--eval-repo", required=True, help="kitti-object-eval-python checkout")
    ap.add_argument("--split", default="val")
    ap.add_argument("--min-score", type=float, default=0.0)
    a = ap.parse_args()

    sys.path.insert(0, a.eval_repo)
    import kitti_common as kitti
    from eval import do_eval_v3

    preds, tmp = a.preds, None
    if a.min_score > 0:
        tmp = tempfile.mkdtemp()
        for f in os.listdir(a.preds):
            with open(os.path.join(a.preds, f)) as src, open(os.path.join(tmp, f), "w") as dst:
                dst.writelines(l for l in src if l.split() and float(l.split()[-1]) > a.min_score)
        preds = tmp
    try:
        ids = [int(l) for l in open(os.path.join(a.kitti, "ImageSets", a.split + ".txt")) if l.strip()]
        dt = kitti.get_label_annos(preds)
        gt = kitti.get_label_annos(os.path.join(a.kitti, "label_2"), ids)
    finally:
        if tmp:
            shutil.rmtree(tmp)

    ov = OVERLAPS[:, :, [0]]
    aos = bool(next((d["alpha"][0] != -10 for d in dt if d["alpha"].shape[0]), False))
    m = do_eval_v3(gt, dt, [0], ov, aos, [0, 1, 2], z_axis=1, z_center=1.0)
    out = {}
    for metric, ap_fn in (("R40", lambda p: p[..., 1:].sum(-1) / 40 * 100),
                          ("R11", lambda p: p[..., ::4].sum(-1) / 11 * 100)):
        res = {}
        for key in ("bbox", "bev", "3d"):
            res[key] = [round(float(v), 2) for v in ap_fn(m[key]["precision"][0, :, 0])]
        if aos:
            res["aos"] = [round(float(v), 2) for v in ap_fn(m["bbox"]["orientation"][0, :, 0])]
        out[metric] = res
    print(f"Car AP @ IoU 0.7 / 0.7 / 0.7 (bbox / bev / 3d), easy / moderate / hard, "
          f"score > {a.min_score:g}")
    for metric in ("R40", "R11"):
        for key, v in out[metric].items():
            print(f"  {metric} {key:4s} {v[0]:6.2f} {v[1]:6.2f} {v[2]:6.2f}")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
