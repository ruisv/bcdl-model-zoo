# Same float raw outputs -> host numpy decode (eval_lib.decode_ltrb) vs the
# runtime's decode_instance_seg. If these disagree, float-vs-board differences
# are partly a decoder artefact rather than quantisation.
import os, sys
import numpy as np, cv2
import bcdl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lib import letterbox, decode_ltrb

raw = np.load(sys.argv[1]); imgdir = sys.argv[2]
ids = sorted({k.split("__")[0] for k in raw.files})
cfg = bcdl.InstanceSegConfig(); cfg.conf_thresh = 0.001; cfg.iou_thresh = 0.45
cfg.max_dets = 300; cfg.strides = [8, 16, 32]; cfg.compute_masks = False
n_np = n_rt = same = 0; sdiff = []
for iid in ids:
    img = cv2.imread(os.path.join(imgdir, iid + ".jpg")); h, w = img.shape[:2]
    o = [np.ascontiguousarray(raw[f"{iid}__{j}"].astype(np.float32)) for j in range(10)]
    _, geom = letterbox(img)
    B, S, C = decode_ltrb([o[k][None] for k in (0, 1, 3, 4, 6, 7)], geom)
    lb = bcdl.compute_letterbox(w, h, 640, 640, True)
    rt = bcdl.decode_instance_seg([o[0], o[3], o[6]], [o[1], o[4], o[7]],
                                  [o[2], o[5], o[8]], o[9], cfg, lb, w, h)
    n_np += len(S); n_rt += len(rt)
    for d in rt:
        m = np.nonzero(C == d.class_id)[0]
        if not len(m):
            continue
        b = np.array([d.x1, d.y1, d.x2, d.y2])
        err = np.abs(B[m] - b).max(1)
        j = int(err.argmin())
        if err[j] < 2.0:
            same += 1; sdiff.append(abs(S[m][j] - d.score))
print(f"{len(ids)} images: numpy dets {n_np}, runtime dets {n_rt}, runtime dets matched in numpy "
      f"(same class, <2px) {same}; score |diff| max {max(sdiff) if sdiff else 0:.2e}")
print("letterbox host", geom[:3], "runtime", (lb.scale, lb.pad_x, lb.pad_y))
