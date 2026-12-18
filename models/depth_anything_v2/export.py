#!/usr/bin/env python3
"""[1/3] Depth Anything V2 Small -> a static 1x3x518x686 ONNX graph for hb_compile.

The source is the upstream ONNX export of Depth Anything V2 **Small** (ViT-S/14,
Apache-2.0 on code and weights), with dynamic batch, height and width. It comes
from fabio-sim/Depth-Anything-ONNX (Apache-2.0), commit 9abf814, which downloads
the weights itself:

    python dynamo.py export --encoder vits --output weights/depth_anything_v2_vits_17.onnx \\
                            --opset 17 -b 0 -h 0 -w 0

(the shipped build's file was exported with PyTorch 2.7.0; sha256 8d8d2519...4921c6).

This script fixes the input to 1x3x518x686 (HxW: 37 x 49 patches of 14 px, the
same input as the vendor's model zoo build), simplifies the graph, and runs
onnxruntime's basic graph optimisations over it, which fold the constant
subgraphs hb_compile would otherwise carry. It then checks the result against
the dynamic source on a random input: the largest difference seen was 1.7e-6.

The model's normalisation (ImageNet mean / std) is NOT in the graph: the input
is a `featuremap` with `no_preprocess`, and the host normalises (calib.py is the
one definition). Input `image` [1,3,518,686] float32 RGB; output `depth`
[1,518,686] float32, relative inverse depth (larger is nearer), not metric.

usage: python export.py --src /path/to/depth_anything_v2_vits_17.onnx [--out dav2s_518x686.onnx]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
H, W = 518, 686


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="upstream dynamic-shape ONNX (see above)")
    ap.add_argument("--out", default=os.path.join(HERE, "dav2s_518x686.onnx"))
    a = ap.parse_args()

    import onnx
    import onnxruntime as ort
    from onnxsim import simplify

    m = onnx.load(a.src)
    names = [i.name for i in m.graph.input]
    if names != ["image"]:
        sys.exit(f"{a.src}: expected one input named 'image', found {names}")
    sim, ok = simplify(m, overwrite_input_shapes={"image": [1, 3, H, W]})
    if not ok:
        sys.exit("onnxsim could not validate the simplified graph")
    tmp = a.out + ".sim.onnx"
    onnx.save(sim, tmp)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = a.out
    ort.InferenceSession(tmp, so, providers=["CPUExecutionProvider"])
    os.remove(tmp)

    x = np.random.default_rng(0).standard_normal((1, 3, H, W)).astype(np.float32)
    cpu = ["CPUExecutionProvider"]
    ref = ort.InferenceSession(a.src, providers=cpu).run(None, {"image": x})[0]
    s = ort.InferenceSession(a.out, providers=cpu)
    y = s.run(None, {"image": x})[0]
    err = float(np.abs(y.reshape(ref.shape) - ref).max())
    print(f"[export] {a.out}: {len(onnx.load(a.out).graph.node)} nodes, "
          f"in {[(i.name, i.shape) for i in s.get_inputs()]}, out {[(o.name, o.shape) for o in s.get_outputs()]}")
    print(f"[export] max |static - dynamic| = {err:.2e} (output range {float(ref.min()):.3f} .. {float(ref.max()):.3f})")
    if err > 1e-4:
        sys.exit("[export] the static graph does not match the source")


if __name__ == "__main__":
    main()
