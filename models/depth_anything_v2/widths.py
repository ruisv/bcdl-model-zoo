#!/usr/bin/env python3
"""The bit-width plan, written as rules, into config.yaml's quant_config.

Everything is int16 (`all_node_type`) except these node inputs, which are int8:

  - every ViT linear weight (qkv, proj, fc1, fc2)
  - q and k^T into the attention-score MatMul, and v into attn x v (pinned
    explicitly rather than left to hb_compile's default for an activation x
    activation MatMul's second input)
  - the attention output, through its data-movement ops, into proj
  - the GELU's "+1" constant
  - the patch-embedding convolution
  - the DPT taps' slice / transpose / reshape, and the DPT neck (projects,
    resize_layers, layerN_rn, refinenetN: their convolutions, additions, ReLUs
    and upsampling)
  - the head's convolution weights (output_conv1, output_conv2)
  - the head's final, full-resolution Resize. Not for accuracy: with an int16
    input, OpenExplorer 3.7.0 runs that Resize on the CPU, which takes the model
    from 35 ms to 248 ms. Two of the neck's Resizes would go to the CPU in int16
    as well (all three: 352 ms); the neck rule above makes them int8 already.

What stays int16 is the residual stream, every LayerNorm, the MLP activations,
the attention scores and softmax, and the head's activations.

The rules match node names of export.py's graph, so they do not depend on a
hand-kept list; the generated list is 246 node inputs on 182 nodes. `--check`
compares against the config instead of writing it.

usage: widths.py <dav2s_518x686.onnx> <config.yaml> [--check]
"""
import collections
import json
import re
import sys

import onnx

MOVE = {"Transpose", "Reshape", "Slice", "Squeeze", "Unsqueeze", "Flatten", "Gather"}
NECK = ("/depth_head/projects.", "/depth_head/resize_layers.", "/depth_head/layer", "/depth_head/refinenet")
HEAD = ("/depth_head/output_conv1/", "/depth_head/output_conv2/")


def plan(m):
    g = m.graph
    I = {t.name for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    cons = collections.defaultdict(list)
    for n in g.node:
        for k, i in enumerate(n.input):
            cons[i].append((n, k))
    nc = collections.defaultdict(dict)
    why = collections.Counter()

    def s8(n, k, r):
        if f"input{k}" not in nc[n.name]:
            nc[n.name][f"input{k}"] = "int8"
            why[r] += 1

    def forward(t, r):
        """int8 on every consumer of t, through data movement, up to the first compute op."""
        for n, k in cons[t]:
            s8(n, k, r)
            if n.op_type in MOVE:
                forward(n.output[0], r)

    def backward(n, k, r):
        """int8 on input k of n and back through the data movement that produces it."""
        s8(n, k, r)
        q = prod.get(n.input[k])
        if q is not None and q.op_type in MOVE:
            backward(q, 0, r)

    for n in g.node:
        nm, op = n.name, n.op_type
        if nm.startswith("/blocks.") and op in ("MatMul", "Gemm") and len(n.input) > 1 and n.input[1] in I:
            s8(n, 1, "vit weight")
        if re.fullmatch(r"/blocks\.\d+/attn/MatMul", nm):
            s8(n, 0, "attn q")
            s8(n, 1, "attn kT")
        if re.fullmatch(r"/blocks\.\d+/attn/MatMul_1", nm):
            s8(n, 1, "attn v")
            forward(n.output[0], "attn out")
        if re.fullmatch(r"/blocks\.\d+/mlp/act/Add", nm):
            for k, i in enumerate(n.input):
                if i in I:
                    s8(n, k, "gelu +1")
        if nm.startswith("/patch_embed/") and op == "Conv":
            s8(n, 0, "patch embed")
            s8(n, 1, "patch embed")
        if re.fullmatch(r"/depth_head/projects\.\d+/Conv", nm):
            backward(n, 0, "dpt tap")
        if nm.startswith(NECK):
            if op in ("Conv", "ConvTranspose", "Add"):
                s8(n, 0, "neck")
                if len(n.input) > 1 and n.input[1]:
                    s8(n, 1, "neck")
            elif op in ("Relu", "Resize"):
                s8(n, 0, "neck")
        if nm.startswith(HEAD) and op == "Conv":
            s8(n, 1, "head weight")
        if nm == "/depth_head/Resize":
            s8(n, 0, "head resize (else on the CPU)")
    return {k: dict(v) for k, v in nc.items()}, why


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    onnx_path, cfg_path = sys.argv[1:3]
    check = "--check" in sys.argv[3:]
    nc, why = plan(onnx.load(onnx_path, load_external_data=False))
    n_inputs = sum(len(v) for v in nc.values())
    print(f"[widths] {n_inputs} int8 node inputs on {len(nc)} nodes: {dict(why)}")
    text = open(cfg_path).read()
    line = re.search(r"^(\s*)quant_config: (.*)$", text, re.M)
    if line is None:
        sys.exit(f"{cfg_path}: no quant_config line")
    if check:
        ref = json.loads(line.group(2))["node_config"]
        a = {(k, i) for k, v in nc.items() for i in v}
        b = {(k, i) for k, v in ref.items() for i, w in v.items() if w == "int8"}
        print("[widths] config matches the rules" if a == b else f"[widths] DIFFERENT: rules {len(a)}, config {len(b)}")
        for x in sorted(a - b)[:20]:
            print("  only in rules ", x)
        for x in sorted(b - a)[:20]:
            print("  only in config", x)
        sys.exit(0 if a == b else 1)
    qc = {"model_config": {"all_node_type": "int16"}, "node_config": nc}
    text = text[:line.start(2)] + json.dumps(qc) + text[line.end(2):]
    open(cfg_path, "w").write(text)
    print(f"[widths] wrote quant_config into {cfg_path}")


if __name__ == "__main__":
    main()
