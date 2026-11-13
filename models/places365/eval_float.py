# Places365-Standard validation (36,500 images, 100 per class): top-1 / top-5
# over all 365 classes and over the indoor subset (IO_places365.txt == 1).
# Preprocess = the official one: resize 256x256 -> centre crop 224 -> ImageNet
# mean/std. With --logits-dir, per-image logits are saved for later comparison
# against the board.
import argparse, os, json
import numpy as np, cv2

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def prep_u8(bgr):
    """resize 256x256, centre crop 224, RGB uint8 HWC."""
    im = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_LINEAR)
    im = im[16:240, 16:240]
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", nargs="+", required=True)
    ap.add_argument("--data", required=True, help="Places365 directory: places365_val.txt + val_256/")
    ap.add_argument("--io", default="IO_places365.txt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", default="", help="write per-image top-5 of the (single) model to this JSON")
    a = ap.parse_args()
    import onnxruntime as ort
    lines = [l.split() for l in open(os.path.join(a.data, "places365_val.txt"))]
    if a.limit:
        lines = lines[:a.limit]
    io = np.array([int(l.split()[-1]) for l in open(a.io)])  # 1 indoor, 2 outdoor
    y = np.array([int(l[1]) for l in lines])
    X = None
    res = {}
    for p in a.onnx:
        s = ort.InferenceSession(p, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        top = []
        bs = 100
        for i in range(0, len(lines), bs):
            batch = []
            for f, _ in lines[i:i + bs]:
                u8 = prep_u8(cv2.imread(os.path.join(a.data, "val_256", f)))
                batch.append(((u8.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1))
            out = np.concatenate([s.run(None, {"images": b[None]})[0] for b in batch])
            top.append(np.argsort(-out, 1)[:, :5])
        top = np.concatenate(top)
        if a.dump:
            json.dump({f: [int(x) for x in t] for (f, _), t in zip(lines, top)}, open(a.dump, "w"))
        t1 = top[:, 0] == y
        t5 = (top == y[:, None]).any(1)
        ind = io[y] == 1
        res[os.path.basename(p)] = {"top1": float(t1.mean()), "top5": float(t5.mean()),
                                    "indoor_top1": float(t1[ind].mean()), "indoor_top5": float(t5[ind].mean()),
                                    "n": int(len(y)), "n_indoor": int(ind.sum())}
        print(os.path.basename(p), json.dumps(res[os.path.basename(p)]), flush=True)


if __name__ == "__main__":
    main()
