#!/usr/bin/env python3
"""[1/3] checkpoint -> mono3d_m3_384x1280_tsplit.onnx

    1. export the raw-head graph (model.RawHeads) at a static 1x3x384x1280, opset 17
    2. fold it with onnxruntime's BASIC level. The raw export keeps the RoPE and
       shape arithmetic dynamic (If / Range / ScatterND / Sin / Cos / Tile); at a
       fixed resolution all of it is constant, and none of it may reach the BPU
    3. qkv_split.py   — separate q / k / v projections (0.9 ms, no accuracy change)
    4. token_split.py — prefix and patch tokens as separate residual streams
    5. check that the result computes the same function as step 2

Each step's graph is kept next to this file, so a failure can be bisected.

Needs: torch, timm (with the DINOv3 ViT-S/16 definition), onnx, onnxruntime,
and checkouts of the DINOv3 repo (for the DPT head) and the SMOKE repo (for the
head and its config).

usage:
    python export.py --ckpt ep060.pth --dinov3 /path/to/dinov3 --smoke /path/to/SMOKE
"""
import argparse
import collections
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

H, W = 384, 1280
RAW = "mono3d_m3_384x1280.onnx"
FOLDED = "mono3d_m3_384x1280_ortopt.onnx"
OUT = "mono3d_m3_384x1280_tsplit.onnx"
FORBIDDEN = {"ScatterND", "ScatterElements", "GridSample", "DeformConv", "Einsum", "If", "Loop",
             "NonMaxSuppression"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hist(model):
    return collections.Counter(n.op_type for n in model.graph.node)


def run(path, x):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return s.run(None, {s.get_inputs()[0].name: x})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="training checkpoint ({'model': state_dict} or a bare state_dict)")
    ap.add_argument("--dinov3", required=True, help="DINOv3 repo checkout (facebookresearch/dinov3)")
    ap.add_argument("--smoke", required=True, help="SMOKE repo checkout (lzccccc/SMOKE)")
    ap.add_argument("--skip-export", action="store_true", help=f"start from an existing {FOLDED}")
    a = ap.parse_args()

    import onnx
    raw, folded, out = (os.path.join(HERE, p) for p in (RAW, FOLDED, OUT))

    if not a.skip_export:
        import torch
        import model as M
        net = M.load(a.ckpt, a.dinov3, a.smoke)
        x = torch.randn(1, 3, H, W)
        with torch.no_grad():
            cls, reg = net(x)
        print(f"[export] outputs cls {tuple(cls.shape)} reg {tuple(reg.shape)}")
        torch.onnx.export(net, x, raw, input_names=["image"], output_names=["cls", "reg"],
                          opset_version=17, dynamo=False, do_constant_folding=True)
        print(f"[export] {raw}: {sum(hist(onnx.load(raw)).values())} nodes")

        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = folded
        ort.InferenceSession(raw, so, providers=["CPUExecutionProvider"])

    m = onnx.load(folded)
    hs = hist(m)
    bad = {op: c for op, c in hs.items() if op in FORBIDDEN}
    if bad:
        sys.exit(f"[export] ops the BPU will not take survived folding: {bad}")
    print(f"[export] {folded}: {sum(hs.values())} nodes, none of {sorted(FORBIDDEN)}")

    import qkv_split
    import token_split
    m = token_split.split(qkv_split.split(m))
    onnx.save(m, out)

    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 3, H, W)).astype(np.float32)
    ref, got = run(folded, x), run(out, x)
    for name, r, g in zip(("cls", "reg"), ref, got):
        d = float(np.abs(r - g).max())
        print(f"[export] {name}: max |split - folded| = {d:.2e} (range {float(np.abs(r).max()):.1f})")
        if d > 1e-3:
            sys.exit(f"[export] the rewrites changed the function: {name} differs by {d}")
    print(f"[export] {out}\n         md5 {md5(out)}")


if __name__ == "__main__":
    main()
