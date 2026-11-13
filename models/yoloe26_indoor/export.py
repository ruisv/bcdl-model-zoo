# Export YOLOE-26 (text-prompt) with a FIXED indoor vocabulary to the RDK BPU
# split-head ONNX layout (NHWC, one RGB input):
#   --task det : 6 outputs  = 3 scales x [cls, box]            -> YoloLtrbDetector
#   --task seg : 10 outputs = 3 scales x [cls, box, mc] + proto -> InstanceSegmenter
# reg_max is 1 for YOLOE-26, so the box tensor is plain LTRB (4 channels).
#
# The text embeddings are folded into the head exactly once. get_text_pe()
# already runs the auxiliary text head (reprta) and L2-normalises, so its result
# goes to fuse() as-is -- NOT through get_tpe() a second time.
import argparse, os, shutil, sys
import onnx
import torch
from ultralytics import YOLOE
from ultralytics.nn.modules import YOLOEDetect

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indoor_spec import INDOOR, VOCABS


def _heads(self):
    e2e = self.end2end
    box = self.one2one_cv2 if e2e else self.cv2
    cls = self.one2one_cv3 if e2e else self.cv3
    mc = (self.one2one_cv5 if e2e else self.cv5) if hasattr(self, "cv5") else None
    return box, cls, mc


def bpu_det_forward(self, x):
    box, cls, _ = _heads(self)
    res = []
    for i in range(self.nl):
        res.append(cls[i](x[i]).permute(0, 2, 3, 1))   # [B,H,W,nc] logits
        res.append(box[i](x[i]).permute(0, 2, 3, 1))   # [B,H,W,4] LTRB
    return res


def bpu_seg_forward(self, x):
    box, cls, mc = _heads(self)
    res = []
    for i in range(self.nl):
        res.append(cls[i](x[i]).permute(0, 2, 3, 1))   # [B,H,W,nc]
        res.append(box[i](x[i]).permute(0, 2, 3, 1))   # [B,H,W,4]
        res.append(mc[i](x[i]).permute(0, 2, 3, 1))    # [B,H,W,nm]
    p = self.proto(x[: self.nl], return_semantic=False)
    if isinstance(p, (list, tuple)):
        p = p[0]
    res.append(p.permute(0, 2, 3, 1))                  # [B,mh,mw,nm]
    return res


def class_pe(model, names, prompts):
    # get_text_pe() = L2norm(reprta(clip(text))); an ensemble averages then re-normalises
    out = []
    for n in names:
        p = model.get_text_pe(prompts.get(n, [n]))     # [1, k, D]
        e = p.mean(1, keepdim=True)
        out.append(e / e.norm(dim=-1, keepdim=True))
    return torch.cat(out, 1)                           # [1, nc, D]


def build(weights, names, prompts=None):
    model = YOLOE(weights)
    pe = class_pe(model, names, prompts or {})
    model.set_classes(names, pe)
    head = model.model.model[-1]
    assert isinstance(head, YOLOEDetect)
    model.model.eval()
    head.fuse(pe)                                      # fold once; exporter sees is_fused
    return model, head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yoloe-26m-seg.pt")
    ap.add_argument("--output", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--vocab", default="v1", choices=sorted(VOCABS))
    ap.add_argument("--task", default="det", choices=["det", "seg"])
    ap.add_argument("--labels", default="", help="also write labels.txt (one class per line)")
    a = ap.parse_args()

    model, head = build(a.weights, INDOOR, VOCABS[a.vocab])
    print("head:", type(head).__name__, "nc:", head.nc, "reg_max:", head.reg_max,
          "end2end:", head.end2end, "fused:", head.is_fused, "task:", a.task)
    type(head).forward = bpu_seg_forward if a.task == "seg" else bpu_det_forward
    ep = model.export(format="onnx", imgsz=a.imgsz, dynamic=False, opset=19, simplify=False)
    if ep and ep != a.output:
        shutil.move(ep, a.output)
    m = onnx.load(a.output)
    if m.ir_version > 9:            # HBDK 4.x rejects IR > 9; IR9 covers opset <= 20
        m.ir_version = 9
        onnx.save(m, a.output)
    if a.labels:
        with open(a.labels, "w") as f:
            f.write("\n".join(INDOOR) + "\n")
    print("EXPORTED:", a.output)


if __name__ == "__main__":
    main()
