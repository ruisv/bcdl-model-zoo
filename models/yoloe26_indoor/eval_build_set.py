# Build a held-out indoor-navigation evaluation set + a disjoint calibration set
# from Open Images V7 (validation + test splits; boxes CC BY 4.0, images CC BY 2.0).
#   eval  : every image with a Door/Stairs box, every image human-verified (pos or
#           neg) for Elevator/Escalator/Handrail, then indoor-scene images to fill.
#           The verified image labels are kept so the OID rule "only score a class
#           on images where it was verified" can be applied.
#   calib : disjoint indoor-scene images (validation split), PTQ calibration only.
import csv, json, os, random, sys, collections, concurrent.futures as cf, urllib.request

import argparse
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--data", required=True,
                 help="directory holding the Open Images V7 CSVs listed in the README; images/ is created here")
D = _ap.parse_args().data
N_EVAL, N_CAL, SEED = 2200, 120, 0


def rd(p):
    with open(os.path.join(D, p), newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


names = {r["LabelName"]: r["DisplayName"] for r in rd("oidv7-class-descriptions.csv")}
mid = {v: k for k, v in names.items()}

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indoor_spec import EVAL_GROUPS as GROUPS, IMG_ONLY, PRED2G
INDOOR_SCENE = ["Room", "Interior design", "Living room", "Kitchen", "Bedroom", "Bathroom",
                "Hall", "Lobby", "Office", "Classroom", "Library", "Hospital", "Shopping mall",
                "Airport terminal", "Ceiling", "Stairs", "Elevator", "Escalator", "Handrail"]
for g, src in {**GROUPS, **IMG_ONLY}.items():
    miss = [n for n in src if n not in mid]
    assert not miss, (g, miss)
gmid = {g: {mid[n] for n in v} for g, v in {**GROUPS, **IMG_ONLY}.items()}
mid2g = {m: g for g, ms in gmid.items() for m in ms}
scene_mids = {mid[n] for n in INDOOR_SCENE}
img_only_mids = set().union(*(gmid[g] for g in IMG_ONLY))

SPLITS = {
    "validation": ("validation-images-with-rotation.csv",
                   "oidv7-val-annotations-human-imagelabels.csv", "validation-annotations-bbox.csv"),
    "test": ("test-images-with-rotation.csv",
             "oidv7-test-annotations-human-imagelabels.csv", "test-annotations-bbox.csv"),
}
rot, split = {}, {}
pos = collections.defaultdict(set)
neg = collections.defaultdict(set)
boxes = collections.defaultdict(list)
for sp, (fr, fl, fb) in SPLITS.items():
    for r in rd(fr):
        rot[r["ImageID"]] = r["Rotation"]
        split[r["ImageID"]] = sp
    for r in rd(fl):
        (pos if float(r["Confidence"]) > 0.5 else neg)[r["ImageID"]].add(r["LabelName"])
    for r in rd(fb):
        g = mid2g.get(r["LabelName"])
        if g in GROUPS:
            boxes[r["ImageID"]].append({
                "g": g,
                "xyxy": [float(r["XMin"]), float(r["YMin"]), float(r["XMax"]), float(r["YMax"])],
                "group_of": r["IsGroupOf"] == "1"})


def ok_rot(i):
    return i in split and rot.get(i, "") in ("", "0", "0.0")


nav = {i for i, bs in boxes.items() if any(b["g"] in ("door", "stairs") for b in bs)}
nav |= {i for i in set(pos) | set(neg) if (pos[i] | neg[i]) & img_only_mids}
nav = sorted(i for i in nav if ok_rot(i))
navset = set(nav)
pool = sorted(i for i in pos if (pos[i] & scene_mids) and ok_rot(i)
              and split[i] == "validation" and i not in navset)
random.Random(SEED).shuffle(pool)
cal = pool[:N_CAL]
fill = [i for i in pool[N_CAL:] if boxes.get(i)]
ev = nav + fill[: max(0, N_EVAL - len(nav))]
print(f"nav-targeted {len(nav)}  indoor fill {len(ev) - len(nav)}  eval {len(ev)}  calib {len(cal)}")


def verified(i):
    out = {}
    for g, ms in gmid.items():
        if g in GROUPS and any(b["g"] == g for b in boxes.get(i, [])):
            out[g] = True
        elif ms & pos[i]:
            out[g] = True
        elif ms & neg[i]:
            out[g] = False
    return out  # group -> True (present) / False (verified absent); missing = unverified


meta = {"groups": GROUPS, "img_only": IMG_ONLY,
        "images": [{"id": i, "split": split[i], "boxes": boxes.get(i, []), "verified": verified(i)}
                   for i in ev]}
json.dump(meta, open(os.path.join(D, "indoor_eval.json"), "w"))
json.dump(cal, open(os.path.join(D, "indoor_calib.json"), "w"))
# what the board-side evaluation needs: the image list and class -> group map
json.dump(ev, open(os.path.join(D, "eval_ids.json"), "w"))
json.dump(PRED2G, open(os.path.join(D, "pred2g.json"), "w"))
cnt = collections.Counter(b["g"] for im in meta["images"] for b in im["boxes"])
vp = collections.Counter(g for im in meta["images"] for g, p in im["verified"].items() if p)
vn = collections.Counter(g for im in meta["images"] for g, p in im["verified"].items() if not p)
print("boxes per group:", dict(cnt))
print("verified-positive images:", dict(vp))
print("verified-negative images:", dict(vn))

os.makedirs(os.path.join(D, "images"), exist_ok=True)


def fetch(i):
    p = os.path.join(D, "images", i + ".jpg")
    if os.path.exists(p) and os.path.getsize(p) > 0:
        return 0
    urllib.request.urlretrieve(
        f"https://open-images-dataset.s3.amazonaws.com/{split[i]}/{i}.jpg", p)
    return 1


with cf.ThreadPoolExecutor(32) as ex:
    n = sum(ex.map(fetch, ev + cal))
print("downloaded", n)
