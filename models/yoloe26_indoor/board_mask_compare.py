# Float-vs-board instance masks, through the SAME decoder. The convert host saved
# the float seg ONNX's raw outputs for N eval images (raw_*.npz); here they are
# decoded with bcdl.decode_instance_seg, the .hbm runs end to end (NV12 input),
# and each float instance (score >= conf) is matched to a board instance of the
# same class (box IoU >= 0.5) to compare masks.
import argparse, os
import numpy as np, cv2
import bcdl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hbm", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    raw = np.load(a.raw)
    ids = sorted({k.split("__")[0] for k in raw.files})
    eng = bcdl.Engine(a.hbm)
    cfg = bcdl.InstanceSegConfig()
    cfg.conf_thresh = a.conf
    cfg.strides = [8, 16, 32]
    seg = bcdl.InstanceSegmenter(eng, cfg)
    n_f = n_m = 0
    mious, pix_f, pix_b = [], 0, 0
    for iid in ids:
        img = cv2.imread(os.path.join(a.images, iid + ".jpg"))
        h, w = img.shape[:2]
        o = [np.ascontiguousarray(raw[f"{iid}__{j}"].astype(np.float32)) for j in range(10)]
        lb = bcdl.compute_letterbox(w, h, 640, 640, True)
        fl = bcdl.decode_instance_seg([o[0], o[3], o[6]], [o[1], o[4], o[7]], [o[2], o[5], o[8]],
                                      o[9], cfg, lb, w, h)
        canvas, lb2 = bcdl.letterbox_numpy(img, 640, 640, pad=114)
        nv12 = bcdl.bgr_to_nv12(canvas)
        bd = seg.detect([np.ascontiguousarray(nv12[:640]), np.ascontiguousarray(nv12[640:])], lb2, w, h)
        bmasks = [(d.class_id, np.array([d.x1, d.y1, d.x2, d.y2]), np.asarray(d.mask) > 0) for d in bd]
        for d in fl:
            n_f += 1
            fb = np.array([d.x1, d.y1, d.x2, d.y2]); fm = np.asarray(d.mask) > 0
            best, bm = 0.0, None
            for c, bb, m in bmasks:
                if c != d.class_id:
                    continue
                x1, y1 = np.maximum(fb[:2], bb[:2]); x2, y2 = np.minimum(fb[2:], bb[2:])
                inter = max(0, x2 - x1) * max(0, y2 - y1)
                u = (fb[2] - fb[0]) * (fb[3] - fb[1]) + (bb[2] - bb[0]) * (bb[3] - bb[1]) - inter
                iou = inter / u if u > 0 else 0
                if iou > best:
                    best, bm = iou, m
            if best >= 0.5:
                n_m += 1
                inter = np.logical_and(fm, bm).sum(); uni = np.logical_or(fm, bm).sum()
                mious.append(inter / uni if uni else 1.0)
            pix_f += fm.sum()
        pix_b += sum(m.sum() for _, _, m in bmasks)
    mi = np.array(mious)
    print(f"{len(ids)} images: float instances (conf>={a.conf}) {n_f}, matched on board {n_m} "
          f"({n_m / max(n_f, 1):.1%}); mask IoU of matched: mean {mi.mean():.3f} median {np.median(mi):.3f} "
          f"p10 {np.percentile(mi, 10):.3f}; total mask pixels float {pix_f} board {pix_b}")


if __name__ == "__main__":
    main()
