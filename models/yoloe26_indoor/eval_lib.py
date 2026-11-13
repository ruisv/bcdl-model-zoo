# Shared pieces for the indoor-navigation detector evaluation:
#   letterbox()      - centred 114-pad bilinear letterbox (same geometry as the
#                      runtime's letterboxCpu)
#   decode_ltrb()    - numpy twin of the runtime's decodeYoloLtrb (per-cell
#                      argmax -> sigmoid -> threshold -> per-class NMS)
#   evaluate()       - Open Images style AP@0.5 per group (only on images where
#                      the group was human-verified; group-of boxes absorb
#                      detections) + image-level AP for box-less classes
import json
import numpy as np
import cv2


def letterbox(img, size=640, pad=114):
    h, w = img.shape[:2]
    s = min(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    px, py = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), pad, np.uint8)
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, (s, px, py, w, h)


def _iou_1n(b, bs):
    x1 = np.maximum(b[0], bs[:, 0]); y1 = np.maximum(b[1], bs[:, 1])
    x2 = np.minimum(b[2], bs[:, 2]); y2 = np.minimum(b[3], bs[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (b[2] - b[0]) * (b[3] - b[1]); a2 = (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1])
    return inter / np.maximum(a + a2 - inter, 1e-12)


def nms(boxes, scores, cls, iou_thr, max_dets):
    order = np.argsort(-scores)
    keep, sup = [], np.zeros(len(order), bool)
    for oi, i in enumerate(order):
        if sup[i]:
            continue
        keep.append(i)
        if len(keep) >= max_dets:
            break
        rest = order[oi + 1:]
        rest = rest[(~sup[rest]) & (cls[rest] == cls[i])]
        if len(rest):
            sup[rest[_iou_1n(boxes[i], boxes[rest]) > iou_thr]] = True
    return np.array(keep, int)


def decode_ltrb(outs, geom, strides=(8, 16, 32), conf=0.001, iou=0.45, max_dets=300, reg_max=1):
    """outs: [cls0, box0, cls1, box1, ...] NHWC float arrays (batch 1)."""
    s, px, py, w, h = geom
    B, S, C = [], [], []
    for k, st in enumerate(strides):
        cl = outs[2 * k][0]; bx = outs[2 * k + 1][0]
        H, W, nc = cl.shape
        cl = cl.reshape(-1, nc)
        best = cl.argmax(1); raw = cl[np.arange(len(cl)), best]
        sc = 1 / (1 + np.exp(-raw))
        m = sc >= conf
        if not m.any():
            continue
        bx = bx.reshape(H * W, -1)[m]
        if reg_max > 1:
            bx = bx.reshape(-1, 4, reg_max)
            e = np.exp(bx - bx.max(-1, keepdims=True))
            bx = (e * np.arange(reg_max)).sum(-1) / e.sum(-1)
        idx = np.nonzero(m)[0]
        gx = (idx % W) + 0.5; gy = (idx // W) + 0.5
        xyxy = np.stack([gx - bx[:, 0], gy - bx[:, 1], gx + bx[:, 2], gy + bx[:, 3]], 1) * st
        B.append(xyxy); S.append(sc[m]); C.append(best[m])
    if not B:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    B = np.concatenate(B); S = np.concatenate(S); C = np.concatenate(C)
    k = nms(B, S, C, iou, max_dets)
    B, S, C = B[k], S[k], C[k]
    B[:, [0, 2]] = np.clip((B[:, [0, 2]] - px) / s, 0, w)
    B[:, [1, 3]] = np.clip((B[:, [1, 3]] - py) / s, 0, h)
    return B, S, C


def to_group_dets(B, S, C, names, pred2groups, w, h):
    """Map class ids to eval groups; returns {group: [[x1,y1,x2,y2(norm), score], ...]}."""
    out = {}
    for b, s, c in zip(B, S, C):
        for g in pred2groups.get(names[int(c)], ()):
            out.setdefault(g, []).append([b[0] / w, b[1] / h, b[2] / w, b[3] / h, float(s)])
    return out


def _ap(tp, scores, npos):
    if npos == 0:
        return float("nan")
    o = np.argsort(-np.asarray(scores))
    tp = np.asarray(tp, float)[o]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / npos; prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    i = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum())


def _group_nms(dets, thr=0.6):
    if not dets:
        return dets
    a = np.asarray(dets, float)
    k = nms(a[:, :4], a[:, 4], np.zeros(len(a), int), thr, 10 ** 9)
    return a[k].tolist()


def evaluate(meta, preds, groups=None, iou_thr=0.5):
    """preds: {image_id: {group: [[x1,y1,x2,y2,score], ...]}} (normalised coords)."""
    groups = groups or list(meta["groups"])
    res = {}
    for g in groups:
        tps, scs, npos = [], [], 0
        for im in meta["images"]:
            v = im["verified"].get(g)
            if v is None:
                continue                               # class not verified on this image
            gt = [b for b in im["boxes"] if b["g"] == g]
            reg = np.array([b["xyxy"] for b in gt if not b["group_of"]]).reshape(-1, 4)
            grp = np.array([b["xyxy"] for b in gt if b["group_of"]]).reshape(-1, 4)
            npos += len(reg) + len(grp)
            dets = sorted(_group_nms(preds.get(im["id"], {}).get(g, [])), key=lambda d: -d[4])
            used = np.zeros(len(reg), bool)
            grp_best = {}
            for d in dets:
                box = np.array(d[:4])
                if len(reg):
                    ious = _iou_1n(box, reg)
                    ious[used] = -1
                    j = int(ious.argmax())
                    if ious[j] >= iou_thr:
                        used[j] = True; tps.append(1); scs.append(d[4]); continue
                if len(grp):
                    x1 = np.maximum(box[0], grp[:, 0]); y1 = np.maximum(box[1], grp[:, 1])
                    x2 = np.minimum(box[2], grp[:, 2]); y2 = np.minimum(box[3], grp[:, 3])
                    ioa = (np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)) / max(
                        (box[2] - box[0]) * (box[3] - box[1]), 1e-12)
                    j = int(ioa.argmax())
                    if ioa[j] >= iou_thr:
                        grp_best[j] = max(grp_best.get(j, 0), d[4]); continue   # absorbed
                tps.append(0); scs.append(d[4])
            for j, s in grp_best.items():
                tps.append(1); scs.append(s)
        res[g] = {"AP50": _ap(tps, scs, npos), "npos": npos}
    for g in meta["img_only"]:
        y, s = [], []
        for im in meta["images"]:
            v = im["verified"].get(g)
            if v is None:
                continue
            d = preds.get(im["id"], {}).get(g, [])
            y.append(1 if v else 0); s.append(max([x[4] for x in d], default=0.0))
        res[g + " (image-level)"] = {"AP": _ap(y, s, int(sum(y))), "pos": int(sum(y)), "neg": len(y) - int(sum(y))}
    return res


def load(p):
    return json.load(open(p))
