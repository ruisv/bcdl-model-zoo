# Run the indoor YOLOE-26 seg .hbm on the board over the held-out indoor eval
# images and write preds_<tag>.json in the same format as the convert host's
# float predictions ({image_id: {group: [[x1,y1,x2,y2(norm), score], ...]}}),
# so the board result is scored by the same code against the same ground truth.
# Also dumps per-image mask summaries for a float-vs-board mask comparison.
#
#   python board_eval.py --hbm X.hbm --images DIR --ids ids.json \
#       --labels labels.txt --pred2g pred2g.json --out preds_board.json
import argparse, json, os, time
import numpy as np, cv2
import bcdl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hbm", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pred2g", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--masks-out", default="")
    ap.add_argument("--masks-n", type=int, default=200)
    a = ap.parse_args()

    names = [l.strip() for l in open(a.labels) if l.strip()]
    pred2g = json.load(open(a.pred2g))
    ids = json.load(open(a.ids))
    eng = bcdl.Engine(a.hbm)
    cfg = bcdl.InstanceSegConfig()
    cfg.conf_thresh = a.conf
    cfg.iou_thresh = 0.45
    cfg.max_dets = 300
    cfg.strides = [8, 16, 32]
    cfg.compute_masks = False
    seg = bcdl.InstanceSegmenter(eng, cfg)
    cfg_m = bcdl.InstanceSegConfig()
    cfg_m.conf_thresh = 0.25
    cfg_m.strides = [8, 16, 32]
    seg_m = bcdl.InstanceSegmenter(eng, cfg_m)
    W, H = eng.input_shape(0)[2], eng.input_shape(0)[1]
    print("inputs", [eng.input_shape(i) for i in range(eng.num_inputs)],
          "outputs", eng.num_outputs, "classes", len(names))

    out, masks, t_inf = {}, {}, []
    for n, iid in enumerate(ids):
        img = cv2.imread(os.path.join(a.images, iid + ".jpg"))
        h, w = img.shape[:2]
        canvas, lb = bcdl.letterbox_numpy(img, W, H, pad=114)
        nv12 = bcdl.bgr_to_nv12(canvas)
        y, uv = np.ascontiguousarray(nv12[:H]), np.ascontiguousarray(nv12[H:])
        t0 = time.perf_counter()
        dets = seg.detect([y, uv], lb, w, h)
        t_inf.append(time.perf_counter() - t0)
        g = {}
        for d in dets:
            for grp in pred2g.get(names[d.class_id], ()):
                g.setdefault(grp, []).append([d.x1 / w, d.y1 / h, d.x2 / w, d.y2 / h, float(d.score)])
        out[iid] = g
        if a.masks_out and n < a.masks_n:
            ms = seg_m.postprocess(lb, w, h)       # same engine output, mask path on
            masks[iid] = [{"c": int(m.class_id), "s": float(m.score),
                           "box": [m.x1, m.y1, m.x2, m.y2],
                           "rle": _rle(np.asarray(m.mask))} for m in ms]
        if n % 200 == 0:
            print(n, "/", len(ids), flush=True)
    json.dump(out, open(a.out, "w"))
    if a.masks_out:
        json.dump(masks, open(a.masks_out, "w"))
    t = np.array(t_inf) * 1e3
    print(f"detect() incl. set_input+infer+decode(conf={a.conf}, no masks): "
          f"median {np.median(t):.2f} ms  p90 {np.percentile(t, 90):.2f} ms")


def _rle(mask):
    """Row-major run lengths of a binary mask (starts with a 0-run)."""
    f = (np.asarray(mask).reshape(-1) > 0).astype(np.uint8)
    if f.size == 0:
        return {"shape": list(np.shape(mask)), "runs": []}
    d = np.flatnonzero(np.diff(np.concatenate([[0], f, [0]])))
    runs = np.diff(np.concatenate([[0], d])).tolist()
    return {"shape": list(np.shape(mask)), "runs": runs}


if __name__ == "__main__":
    main()
