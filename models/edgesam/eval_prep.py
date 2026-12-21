#!/usr/bin/env python3
"""Evaluation set for the EdgeSAM builds: VOC2012 val objects as prompts, the float model's masks.

Takes every 60th image of VOC2012's segmentation val list (24 images) and up to three
objects in each (the largest first, each at least 1% of the image). Every object gives
two prompts, in original-image pixels:
  point -- the interior point farthest from the object's boundary (distance transform)
  box   -- the object's bounding box
The float reference is EdgeSAM's released model in ONNX Runtime (optimisations off): the
encoder after the same letterbox BCDL's SamSession does, and the released decoder fed the
coordinates. The ground truth is VOC's instance mask, its 255 border ignored.

Writes eval_set.npz for eval_board.py. Run on the convert host (cv2, onnxruntime, PIL).

Usage:
    python eval_prep.py --voc /path/to/VOCdevkit/VOC2012 \\
        --encoder edge_sam_encoder_bpu.onnx --decoder edge_sam_3x_decoder.onnx
"""
import argparse

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

SIZE = 1024


def letterbox(bgr):
    """As bcdl.SamSession.set_image: longest side to 1024 (cv2 default, bilinear), pad, RGB."""
    h, w = bgr.shape[:2]
    s = SIZE / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    canvas = np.zeros((SIZE, SIZE, 3), np.uint8)
    canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh))
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32), s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voc", required=True, help="VOCdevkit/VOC2012")
    ap.add_argument("--encoder", default="edge_sam_encoder_bpu.onnx")
    ap.add_argument("--decoder", default="edge_sam_3x_decoder.onnx", help="the RELEASED decoder (coordinates in)")
    ap.add_argument("--out", default="eval_set.npz")
    a = ap.parse_args()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    enc = ort.InferenceSession(a.encoder, so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(a.decoder, so, providers=["CPUExecutionProvider"])
    ids = [l.strip() for l in open(f"{a.voc}/ImageSets/Segmentation/val.txt")][::60][:24]
    imgs, objs, P = [], [], {k: [] for k in ("img", "kind", "xy", "obj", "mask", "score")}
    for ii, i in enumerate(ids):
        bgr = cv2.imread(f"{a.voc}/JPEGImages/{i}.jpg")
        obj = np.array(Image.open(f"{a.voc}/SegmentationObject/{i}.png"))
        h, w = bgr.shape[:2]
        x, s = letterbox(bgr)
        emb = enc.run(None, {"raw_image": x})[0]
        imgs.append(bgr); objs.append(obj)
        sizes = sorted(((int((obj == k).sum()), k) for k in np.unique(obj) if k not in (0, 255)), reverse=True)
        for _, k in [t for t in sizes if t[0] >= 0.01 * h * w][:3]:
            m = (obj == k).astype(np.uint8)
            py, px = np.unravel_index(cv2.distanceTransform(m, cv2.DIST_L2, 5).argmax(), m.shape)
            ys, xs = np.nonzero(m)
            for kind, pts, lab in (("point", [(px, py)], [1.0]),
                                   ("box", [(xs.min(), ys.min()), (xs.max(), ys.max())], [2.0, 3.0])):
                c = np.array([[[u * s, v * s] for u, v in pts]], np.float32)
                scores, masks = dec.run(None, {"image_embeddings": emb, "point_coords": c,
                                               "point_labels": np.array([lab], np.float32)})
                P["img"].append(ii); P["kind"].append(kind); P["obj"].append(int(k))
                P["xy"].append(np.pad(np.array(pts, np.float32), ((0, 2 - len(pts)), (0, 0))))
                P["mask"].append(masks[0] > 0); P["score"].append(scores[0])
        print(i, (h, w), flush=True)
    np.savez_compressed(a.out, ids=np.array(ids), img=np.array(imgs, dtype=object), gt=np.array(objs, dtype=object),
                        p_img=np.array(P["img"]), p_kind=np.array(P["kind"]), p_xy=np.stack(P["xy"]),
                        p_obj=np.array(P["obj"]), p_mask=np.stack(P["mask"]), p_score=np.stack(P["score"]))
    print(f"wrote {a.out}: {len(ids)} images, {len(P['img'])} prompts")


if __name__ == "__main__":
    main()
