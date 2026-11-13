# Float-side predictions on the indoor eval set, written as
# preds_<name>.json = {image_id: {group: [[x1,y1,x2,y2(norm), score], ...]}}
#   yoloe26s_onnx  : the exported split-head ONNX, decoded with the runtime's
#                    numpy twin -- this is the float reference for the .hbm
#   yolov8s_oiv7   : Ultralytics' supervised Open Images V7 detector (baseline)
#   --check N      : also run native Ultralytics YOLOE (un-fused text path) on N
#                    images and report how well the ONNX reproduces it
import argparse, json, os, sys
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lib import letterbox, decode_ltrb, to_group_dets, _iou_1n
from indoor_spec import INDOOR, PRED2G as OURS2G, OIV2G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Open Images V7 directory prepared by eval_build_set.py")
    ap.add_argument("--onnx", default="yoloe26m_indoor99_seg_bpu.onnx")
    ap.add_argument("--yoloe-pt", default="yoloe-26m-seg.pt")
    ap.add_argument("--oiv7-pt", default="yolov8s-oiv7.pt")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--check", type=int, default=100)
    ap.add_argument("--models", default="onnx,oiv7")
    ap.add_argument("--tag", default="float")
    ap.add_argument("--nv12", action="store_true", help="round-trip the letterboxed frame through NV12 like the board")
    ap.add_argument("--dump-raw", type=int, default=0, help="save raw seg outputs of the first N images")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.data, "indoor_eval.json")))
    ids = [im["id"] for im in meta["images"]]

    import onnxruntime as ort
    sess = ort.InferenceSession(a.onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    oname = [o.name for o in sess.get_outputs()]
    from ultralytics import YOLO, YOLOE
    use = set(a.models.split(","))
    oiv = YOLO(a.oiv7_pt) if "oiv7" in use else None
    oiv_names = oiv.names if oiv else None
    native = None
    if a.check and "onnx" in use:
        native = YOLOE(a.yoloe_pt)
        native.set_classes(INDOOR, native.get_text_pe(INDOOR))

    P = {}
    if "onnx" in use: P[a.tag] = {}
    if "oiv7" in use: P["yolov8s_oiv7"] = {}
    raw = {}
    chk = {"n_native": 0, "matched": 0, "score_absdiff": []}
    for n, iid in enumerate(ids):
        img = cv2.imread(os.path.join(a.data, "images", iid + ".jpg"))
        lb, geom = letterbox(img)
        if a.nv12:   # 4:2:0 chroma, as the board's bgr_to_nv12 + the hbm's nv12->rgb do
            lb = cv2.cvtColor(cv2.cvtColor(lb, cv2.COLOR_BGR2YUV_I420), cv2.COLOR_YUV2BGR_I420)
        w, h = geom[3], geom[4]
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        outs = sess.run(oname, {"images": x})
        if len(outs) == 10:                       # seg layout: [cls, box, mc] x 3 + proto
            if a.dump_raw and n < a.dump_raw:
                raw[iid] = [o[0].astype(np.float16) for o in outs]
            outs = [outs[0], outs[1], outs[3], outs[4], outs[6], outs[7]]
        B, S, C = decode_ltrb(outs, geom)
        P[a.tag][iid] = to_group_dets(B, S, C, INDOOR, OURS2G, w, h)
        s, px, py = geom[:3]
        if oiv is not None:
            r = oiv.predict(lb, imgsz=640, conf=0.001, iou=0.45, max_det=300, verbose=False)[0]
            bb = r.boxes.xyxy.cpu().numpy().copy(); ss = r.boxes.conf.cpu().numpy(); cc = r.boxes.cls.cpu().numpy().astype(int)
            bb[:, [0, 2]] = np.clip((bb[:, [0, 2]] - px) / s, 0, w); bb[:, [1, 3]] = np.clip((bb[:, [1, 3]] - py) / s, 0, h)
            P["yolov8s_oiv7"][iid] = to_group_dets(bb, ss, cc, oiv_names, OIV2G, w, h)

        if native is not None and n < a.check:
            r = native.predict(lb, imgsz=640, conf=0.25, max_det=300, verbose=False)[0]
            nb = r.boxes.xyxy.cpu().numpy(); ns = r.boxes.conf.cpu().numpy(); nc = r.boxes.cls.cpu().numpy().astype(int)
            # ONNX dets in letterbox coords for comparison
            ob = B.copy(); ob[:, [0, 2]] = ob[:, [0, 2]] * s + px; ob[:, [1, 3]] = ob[:, [1, 3]] * s + py
            for b, sc, c in zip(nb, ns, nc):
                chk["n_native"] += 1
                m = (C == c)
                if not m.any():
                    continue
                ious = _iou_1n(b, ob[m])
                j = int(ious.argmax())
                if ious[j] > 0.9:
                    chk["matched"] += 1; chk["score_absdiff"].append(abs(float(S[m][j]) - float(sc)))
        if n % 200 == 0:
            print(n, "/", len(ids), flush=True)

    if raw:
        np.savez_compressed(os.path.join(a.out, f"raw_{a.tag}.npz"),
                            **{f"{k}__{j}": t for k, v in raw.items() for j, t in enumerate(v)})
    for k, v in P.items():
        json.dump(v, open(os.path.join(a.out, f"preds_{k}.json"), "w"))
    if native is not None:
        d = np.array(chk["score_absdiff"]) if chk["score_absdiff"] else np.zeros(1)
        print(f"native-vs-onnx: {chk['matched']}/{chk['n_native']} native dets (conf>=0.25) matched "
              f"(same class, IoU>0.9); score |diff| mean {d.mean():.4f} max {d.max():.4f}")


if __name__ == "__main__":
    main()
