# Score one or more preds_*.json against the indoor eval set; prints a table.
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lib import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("preds", nargs="+")
ap.add_argument("--data", required=True, help="Open Images V7 directory prepared by eval_build_set.py")
a = ap.parse_args()
meta = json.load(open(os.path.join(a.data, "indoor_eval.json")))
R = {}
for p in a.preds:
    pr = json.load(open(p))
    r = evaluate(meta, pr)
    have = {g for d in pr.values() for g in d}
    for g in meta["img_only"]:
        if g not in have:
            r[g + " (image-level)"]["AP"] = float("nan")
    R[os.path.basename(p)[6:-5]] = r
names = list(R)
rows = list(next(iter(R.values())))
print(f"{'group':28s}" + "".join(f"{n:>18s}" for n in names) + "   n")
for g in rows:
    vals = []
    for n in names:
        r = R[n][g]
        v = r.get("AP50", r.get("AP"))
        vals.append(f"{v:18.3f}" if v == v else f"{'n/a':>18s}")
    r0 = R[names[0]][g]
    cnt = r0.get("npos", f"{r0.get('pos')}+/{r0.get('neg')}-")
    print(f"{g:28s}" + "".join(vals) + f"   {cnt}")
box = [g for g in rows if "image-level" not in g]
print(f"{'mAP50 (box groups)':28s}" + "".join(
    f"{np.nanmean([R[n][g]['AP50'] for g in box]):18.3f}" for n in names))
json.dump(R, open(os.path.join(os.path.dirname(a.preds[0]), "scores.json"), "w"), indent=1)
big = [g for g in box if R[names[0]][g]["npos"] >= 20]
print(f"{'mAP50 (groups >=20 boxes)':28s}" + "".join(
    f"{np.nanmean([R[n][g]['AP50'] for g in big]):18.3f}" for n in names) + f"   {len(big)} groups")
nav = [g for g in ("door", "stairs") if g in box]
print(f"{'mAP50 (door+stairs)':28s}" + "".join(
    f"{np.nanmean([R[n][g]['AP50'] for g in nav]):18.3f}" for n in names))
