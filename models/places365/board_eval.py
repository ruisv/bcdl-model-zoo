# Places365 scene classifier on the board: the .hbm over Places365-Standard val
# (minus the images used for calibration), official preprocess (resize 256x256,
# centre crop 224) then BGR -> NV12, top-5 per image -> JSON + summary.
import argparse, json, os, time
import numpy as np, cv2
import bcdl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hbm", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--calib-ids", default="", help="calib_ids.txt written by calib.py (default: <data>/calib_ids.txt)")
    a = ap.parse_args()
    calib = {l.strip() for l in open(a.calib_ids or os.path.join(a.data, "calib_ids.txt")) if l.strip()}
    lines = [l.split() for l in open(os.path.join(a.data, "places365_val.txt"))]
    lines = [(f, int(c)) for f, c in lines if f not in calib]
    if a.limit:
        lines = lines[: a.limit]
    io = np.array([int(l.split()[-1]) for l in open(os.path.join(a.data, "IO_places365.txt"))])
    eng = bcdl.Engine(a.hbm)
    cfg = bcdl.ClsConfig()
    cfg.top_k = 5
    clf = bcdl.Classifier(eng, cfg)
    top, t = {}, []
    for n, (f, c) in enumerate(lines):
        im = cv2.resize(cv2.imread(os.path.join(a.data, "val_256", f)), (256, 256),
                        interpolation=cv2.INTER_LINEAR)[16:240, 16:240]
        nv12 = bcdl.bgr_to_nv12(np.ascontiguousarray(im))
        y, uv = np.ascontiguousarray(nv12[:224]), np.ascontiguousarray(nv12[224:])
        t0 = time.perf_counter()
        r = clf.classify([y, uv])
        t.append(time.perf_counter() - t0)
        top[f] = [int(x.class_id) for x in r]
        if n % 5000 == 0:
            print(n, "/", len(lines), flush=True)
    json.dump(top, open(a.out, "w"))
    y = np.array([c for _, c in lines])
    T = np.array([top[f] for f, _ in lines])
    t1 = T[:, 0] == y; t5 = (T == y[:, None]).any(1); ind = io[y] == 1
    print(json.dumps({"n": len(y), "top1": float(t1.mean()), "top5": float(t5.mean()),
                      "indoor_top1": float(t1[ind].mean()), "indoor_top5": float(t5[ind].mean()),
                      "classify_ms_median": float(np.median(t) * 1e3)}))


if __name__ == "__main__":
    main()
