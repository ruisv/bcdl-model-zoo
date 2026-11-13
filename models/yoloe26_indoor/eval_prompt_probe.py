# Probe alternative prompts for one weak class slot (e.g. "computer monitor"),
# keeping the rest of the 99-class vocabulary fixed. Native Ultralytics YOLOE
# (no export) on: the images of the eval set where the target group or its
# usual confusion ("television") is verified, plus any extra images given.
import argparse, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indoor_spec import INDOOR, PRED2G
from eval_lib import letterbox, evaluate
from ultralytics import YOLOE

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="yoloe-26m-seg.pt")
ap.add_argument("--slot", default="computer monitor")
ap.add_argument("--group", default="monitor")
ap.add_argument("--prompts", nargs="+", required=True)
ap.add_argument("--extra", nargs="*", default=[])
ap.add_argument("--data", required=True, help="Open Images V7 directory prepared by eval_build_set.py")
a = ap.parse_args()
meta = json.load(open(os.path.join(a.data, "indoor_eval.json")))
groups = [a.group, "television"]
meta["images"] = [im for im in meta["images"] if any(g in im["verified"] for g in groups)]
meta["img_only"] = {}
print(len(meta["images"]), "images with", groups, "verified")
model = YOLOE(a.weights)
slot = INDOOR.index(a.slot)
imgs = {im["id"]: letterbox(cv2.imread(os.path.join(a.data, "images", im["id"] + ".jpg"))) for im in meta["images"]}
extra = {p: letterbox(cv2.imread(p)) for p in a.extra}
for pr in a.prompts:
    names = list(INDOOR); names[slot] = pr
    model.set_classes(names, model.get_text_pe(names))
    preds = {}
    for iid, (lb, (s, px, py, w, h)) in imgs.items():
        r = model.predict(lb, imgsz=640, conf=0.001, max_det=300, verbose=False)[0]
        g = {}
        for b, sc, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            x1, x2 = np.clip((b[[0, 2]] - px) / s, 0, w) / w; y1, y2 = np.clip((b[[1, 3]] - py) / s, 0, h) / h
            for grp in PRED2G[INDOOR[c]]:
                g.setdefault(grp, []).append([x1, y1, x2, y2, float(sc)])
        preds[iid] = g
    res = evaluate(meta, preds, groups=groups)
    ex = []
    for p, (lb, _) in extra.items():
        r = model.predict(lb, imgsz=640, conf=0.05, max_det=300, verbose=False)[0]
        cc = r.boxes.cls.cpu().numpy().astype(int); ss = r.boxes.conf.cpu().numpy()
        ex.append(f"{os.path.basename(p)} slot max {ss[cc == slot].max() if (cc == slot).any() else 0:.2f}")
    print(f"{pr!r:28s} {a.group} AP {res[a.group]['AP50']:.3f}  television AP {res['television']['AP50']:.3f}  " + "  ".join(ex))
