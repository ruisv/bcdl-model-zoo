#!/usr/bin/env python3
"""EdgeSAM builds on the board, through BCDL's SamSession, against eval_prep.py's set.

For each prompt the mask is picked as SAM does it for the float model -- a point takes
the best-scoring of the three multimask outputs, a box takes the single-mask output 0 --
and compared with VOC's instance mask (IoU, border pixels ignored). Also printed: the same
with SamSession's default pick (the largest mask), and the IoU with the float model's
mask. Decoders that take point_pe get the matrix from --prompt-pe; decoders that take
point_coords (an older export) run as they are, for comparison.

Usage (on the board, with bcdl and cv2):
    python eval_board.py eval_set.npz edge_sam_encoder_nashm.hbm \\
        edge_sam_decoder_sp1_pe_nashm.hbm edge_sam_decoder_bp2_pe_nashm.hbm \\
        --prompt-pe edge_sam_prompt_pe.npy
"""
import argparse

import cv2
import numpy as np
import bcdl


def iou(a, b, keep=None):
    if keep is not None:
        a, b = a[keep], b[keep]
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else np.logical_and(a, b).sum() / u


def full(low, shape, nh, nw):
    """A low-res mask to the original image, as SamSession does it."""
    up = cv2.resize(low.astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_NEAREST)[:nh, :nw]
    return cv2.resize(up, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_set")
    ap.add_argument("encoder")
    ap.add_argument("point_decoder")
    ap.add_argument("box_decoder")
    ap.add_argument("--prompt-pe", help="edge_sam_prompt_pe.npy, for decoders that take point_pe")
    a = ap.parse_args()
    d = np.load(a.eval_set, allow_pickle=True)
    sam = bcdl.SamSession(bcdl.Engine(a.encoder), bcdl.Engine(a.point_decoder),
                          box_decoder=bcdl.Engine(a.box_decoder), prompt_pe=a.prompt_pe)
    r = {k: {"gt_float": [], "gt": [], "gt_area": [], "vs_float": []} for k in ("point", "box")}
    cur = -1
    for p in range(len(d["p_img"])):
        i = int(d["p_img"][p]); bgr = d["img"][i]; gt = d["gt"][i]
        if i != cur:
            sam.set_image(bgr); cur = i
        h, w = bgr.shape[:2]; s = 1024 / max(h, w); nh, nw = int(round(h * s)), int(round(w * s))
        kind = str(d["p_kind"][p]); xy = d["p_xy"][p]
        k = int(1 + np.argmax(d["p_score"][p][1:])) if kind == "point" else 0
        run = (lambda sel: sam.predict(float(xy[0, 0]), float(xy[0, 1]), select=sel)) if kind == "point" else \
              (lambda sel: sam.predict_box(float(xy[0, 0]), float(xy[0, 1]), float(xy[1, 0]), float(xy[1, 1]), select=sel))
        m, _ = run(k); m_area, _ = run("area")
        obj, keep = gt == d["p_obj"][p], gt != 255
        f = full(d["p_mask"][p][k], gt.shape, nh, nw)
        q = r[kind]
        q["gt_float"].append(iou(f, obj, keep)); q["gt"].append(iou(m.astype(bool), obj, keep))
        q["gt_area"].append(iou(m_area.astype(bool), obj, keep)); q["vs_float"].append(iou(m.astype(bool), f))
    print(f"{len(d['ids'])} images, {len(d['p_img'])} prompts")
    for kind, q in r.items():
        print(f"{kind:5s}  IoU with the ground truth: float model {np.mean(q['gt_float']):.3f}, board {np.mean(q['gt']):.3f} "
              f"(largest-mask pick {np.mean(q['gt_area']):.3f});  with the float model's mask {np.mean(q['vs_float']):.3f} "
              f"(worst {np.min(q['vs_float']):.3f})")


if __name__ == "__main__":
    main()
