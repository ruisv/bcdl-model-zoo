# Image-level check of the navigation classes on a second dataset: Places365 val
# scene classes as presence labels. Score per image = max detection confidence
# of the class(es); AP of ranking positives above negatives.
#   elevator : pos = elevator/door + elevator_lobby
#   escalator: pos = escalator/indoor
#   stairs   : pos = staircase
#   negatives: 10 other indoor scenes (corridor, lobby, entrance hall, office, ...)
# Places365 val images are 256x256 (aspect squashed); they are letterboxed to 640.
import argparse, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lib import letterbox, decode_ltrb, _ap
from indoor_spec import INDOOR

POS = {"elevator": [129, 130], "escalator": [135], "stairs": [317]}
NEG = [106, 217, 134, 244, 215, 52, 203, 45, 302, 2]
OURS = {"elevator": ["elevator", "elevator door"], "escalator": ["escalator"], "stairs": ["stairs"]}
OIV = {"stairs": ["Stairs"]}

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", required=True)
ap.add_argument("--oiv7-pt", default="yolov8s-oiv7.pt")
ap.add_argument("--data", required=True, help="Places365 directory: places365_val.txt + val_256/")
a = ap.parse_args()
lines = [l.split() for l in open(os.path.join(a.data, "places365_val.txt"))]
want = set(NEG) | {c for v in POS.values() for c in v}
items = [(f, int(c)) for f, c in lines if int(c) in want]

import onnxruntime as ort
from ultralytics import YOLO
sess = ort.InferenceSession(a.onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
on = [o.name for o in sess.get_outputs()]
oiv = YOLO(a.oiv7_pt)
oid = {n: i for i, n in oiv.names.items()}
cid = {n: i for i, n in enumerate(INDOOR)}
S_ours = {k: [] for k in POS}; S_oiv = {k: [] for k in OIV}
for f, c in items:
    img = cv2.imread(os.path.join(a.data, "val_256", f))
    lb, geom = letterbox(img)
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
    outs = sess.run(on, {"images": x})
    if len(outs) == 10:
        outs = [outs[0], outs[1], outs[3], outs[4], outs[6], outs[7]]
    B, S, C = decode_ltrb(outs, geom)
    for k, ns in OURS.items():
        ids = [cid[n] for n in ns]
        m = np.isin(C, ids)
        S_ours[k].append(float(S[m].max()) if m.any() else 0.0)
    r = oiv.predict(lb, imgsz=640, conf=0.001, verbose=False)[0]
    cc = r.boxes.cls.cpu().numpy().astype(int); ss = r.boxes.conf.cpu().numpy()
    for k, ns in OIV.items():
        m = np.isin(cc, [oid[n] for n in ns])
        S_oiv[k].append(float(ss[m].max()) if m.any() else 0.0)
cls = np.array([c for _, c in items])
for k, pos in POS.items():
    keep = np.isin(cls, pos) | np.isin(cls, NEG)
    y = np.isin(cls, pos)[keep].astype(int)
    so = np.array(S_ours[k])[keep]
    line = f"{k:10s} pos {y.sum():4d} neg {(1 - y).sum():4d}  YOLOE AP {_ap(y, so, y.sum()):.3f}"
    if k in S_oiv:
        line += f"  oiv7 AP {_ap(y, np.array(S_oiv[k])[keep], y.sum()):.3f}"
    line += f"  (chance {y.mean():.3f}; YOLOE recall@0.25 {((so >= 0.25) & (y == 1)).sum() / y.sum():.2f}, FP-rate@0.25 {((so >= 0.25) & (y == 0)).sum() / (1 - y).sum():.2f})"
    print(line)
