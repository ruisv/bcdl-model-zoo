#!/usr/bin/env python3
"""[1/3] EdgeSAM's released ONNX -> BPU-friendly ONNX: one encoder, two fixed-prompt decoders.

Upstream: chongzhou96/EdgeSAM ("EdgeSAM: Prompt-In-the-Loop Distillation for
On-Device Deployment of SAM"). EdgeSAM keeps SAM's promptable-segmentation split
but replaces the ViT-H image encoder with a lightweight RepViT backbone distilled
from SAM. Its authors publish the model as two ONNX files, and this script starts
from those:

  edge_sam_3x_encoder.onnx   image [1,3,1024,1024] (SAM-normalised) -> image_embeddings [1,256,64,64]
  edge_sam_3x_decoder.onnx   image_embeddings; point_coords [1,n,2]; point_labels [1,n] -> scores, masks

and writes:

  edge_sam_encoder_bpu.onnx  raw_image [1,3,1024,1024] -> image_embeddings [1,256,64,64]
  decoder_sp1_pe.onnx        image_embeddings; point_labels [1,1]; point_pe [1,1,256] -> scores [1,4], masks [1,4,256,256]
  decoder_bp2_pe.onnx        image_embeddings; point_labels [1,2]; point_pe [1,2,256] -> scores [1,4], masks [1,4,256,256]
  edge_sam_prompt_pe.npy     the prompt encoder's Gaussian matrix [2,128] float32

Three changes, each for the BPU:

1. The encoder takes raw pixels. SAM normalises with pixel_mean / pixel_std; this
   prepends that (Sub, Div), so the input is `raw_image` and config_encoder.yaml
   declares `no_preprocess`. The resize-longest-side-to-1024 + pad letterbox stays
   on the CPU: it is per-image and aspect-dependent.

2. A fixed number of prompt points. A BPU graph is static, so each prompt arity is
   its own decoder: sp1 = one foreground point (label 1), bp2 = a box as its two
   corners (labels 2, 3). onnxsim folds the point count into the shapes.

3. The prompt positional encoding comes in as an input. SAM encodes each point as
   [sin, cos] of its normalised coordinate projected through a random Gaussian
   matrix. Compiled for the BPU, that path breaks: in the box decoder the
   normalisation's quantised cosine is 0.18 at int8 and at int16, and on an RDK
   S100P the box decoder's masks then agree with the ground truth at IoU 0.55
   where the float model reaches 0.89. Bit width and softmax precision do not fix
   it; computing the encoding on the CPU does (IoU 0.86). So the decoders are cut
   after it: they take `point_pe` [1,N,256] (prompt_pe.py is its one definition;
   BCDL's SamSession computes it) and the matrix is written out next to them. The
   per-label embeddings stay in the graph.

The script checks itself with ONNX Runtime: the cut decoders, fed prompt_pe() of
random prompts, against the released decoder fed the coordinates; the encoder
against the released one fed normalised pixels.

Usage (the convert host, an env with onnx, onnxsim and onnxruntime):
    python export.py --encoder /path/to/edge_sam_3x_encoder.onnx \\
                     --decoder /path/to/edge_sam_3x_decoder.onnx --out-dir .
"""
import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from prompt_pe import IMG_SIZE, prompt_pe

PIXEL_MEAN = [123.675, 116.28, 103.53]
PIXEL_STD = [58.395, 57.12, 57.375]


def cap_ir(m, ir):
    """HBDK 4.x rejects IR > 9. Header change, not an operator downgrade."""
    m.ir_version = min(m.ir_version, ir)
    return m


def export_encoder(src, dst, ir):
    m = onnx.load(src)
    g = m.graph
    assert len(g.input) == 1, [i.name for i in g.input]
    old = g.input[0].name
    g.initializer.extend([
        numpy_helper.from_array(np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1), "pixel_mean"),
        numpy_helper.from_array(np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1), "pixel_std")])
    g.node.insert(0, helper.make_node("Div", ["raw_image_centred", "pixel_std"], [old], name="/normalise/Div"))
    g.node.insert(0, helper.make_node("Sub", ["raw_image", "pixel_mean"], ["raw_image_centred"], name="/normalise/Sub"))
    shape = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
    g.input.remove(g.input[0])
    g.input.insert(0, helper.make_tensor_value_info("raw_image", TensorProto.FLOAT, shape))
    onnx.checker.check_model(m)
    onnx.save(cap_ir(m, ir), dst)
    print(f"[export] encoder -> {dst}")


def find_pe(g):
    """The prompt positional encoding: the Concat of a Sin and a Cos that hang off
    point_coords, and the Gaussian matrix in the MatMul in front of them."""
    prod = {o: n for n in g.node for o in n.output}
    inits = {i.name: i for i in g.initializer}

    def upstream(t, seen=None):
        seen = set() if seen is None else seen
        n = prod.get(t)
        if n is None or n.name in seen:
            return seen
        seen.add(n.name)
        for x in n.input:
            upstream(x, seen)
        return seen

    for n in g.node:
        if n.op_type != "Concat" or len(n.input) != 2:
            continue
        a, b = (prod.get(x) for x in n.input)
        if not (a is not None and b is not None and (a.op_type, b.op_type) == ("Sin", "Cos")):
            continue
        names = upstream(n.output[0])
        nodes = [x for x in g.node if x.name in names]
        if not any("point_coords" in x.input for x in nodes):
            continue
        mm = [x for x in nodes if x.op_type == "MatMul"]
        assert len(mm) == 1, [x.name for x in mm]
        w = [x for x in mm[0].input if x in inits]
        assert len(w) == 1, mm[0].input
        gauss = numpy_helper.to_array(inits[w[0]]).astype(np.float32)
        assert gauss.shape == (2, 128), gauss.shape
        return n, gauss
    raise SystemExit("prompt positional encoding (Concat of Sin, Cos from point_coords) not found")


def export_decoder(src, dst, npoints, ir):
    from onnxsim import simplify
    m, ok = simplify(onnx.load(src), overwrite_input_shapes={
        "image_embeddings": [1, 256, 64, 64], "point_coords": [1, npoints, 2], "point_labels": [1, npoints]})
    assert ok, "onnxsim could not validate the simplified decoder"
    g = m.graph
    concat, gauss = find_pe(g)
    pe = concat.output[0]
    for n in g.node:
        for k, x in enumerate(n.input):
            if x == pe:
                n.input[k] = "point_pe"
    g.input.append(helper.make_tensor_value_info("point_pe", TensorProto.FLOAT, [1, npoints, 256]))
    outs = {o.name for o in g.output}
    while True:                                     # drop what fed only the encoding
        used = {x for n in g.node for x in n.input} | outs
        dead = [n for n in g.node if not any(o in used for o in n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    used = {x for n in g.node for x in n.input}
    for i in [i for i in g.input if i.name not in used]:
        g.input.remove(i)
    for i in [i for i in g.initializer if i.name not in used]:
        g.initializer.remove(i)
    assert [i.name for i in g.input] == ["image_embeddings", "point_labels", "point_pe"], [i.name for i in g.input]
    onnx.checker.check_model(m)
    onnx.save(cap_ir(m, ir), dst)
    print(f"[export] decoder -> {dst}  (points={npoints}; inputs image_embeddings, point_labels, point_pe)")
    return gauss


def check(enc_src, enc_dst, dec_src, dec_dsts, gauss, seed=0):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0, 255, (1, 3, IMG_SIZE, IMG_SIZE)).astype(np.float32)
    norm = (raw - np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1)) / np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1)
    a = ort.InferenceSession(enc_src, so).run(None, {"image": norm})[0]
    b = ort.InferenceSession(enc_dst, so).run(None, {"raw_image": raw})[0]
    print(f"[check] encoder: max |diff| {np.abs(a - b).max():.3g} (max |out| {np.abs(a).max():.3g})")
    ref = ort.InferenceSession(dec_src, so)
    for path, labels in dec_dsts:
        s = ort.InferenceSession(path, so)
        worst = 0.0
        for _ in range(4):
            emb = rng.standard_normal((1, 256, 64, 64)).astype(np.float32) * 0.2
            pts = np.sort(rng.uniform(0, IMG_SIZE, (1, len(labels), 2)).astype(np.float32), axis=1)
            lab = np.array([labels], np.float32)
            r = ref.run(None, {"image_embeddings": emb, "point_coords": pts, "point_labels": lab})
            o = s.run(None, {"image_embeddings": emb, "point_labels": lab, "point_pe": prompt_pe(pts, gauss)})
            worst = max(worst, max(float(np.abs(x - y).max()) for x, y in zip(r, o)))
        print(f"[check] {os.path.basename(path)}: max |diff| against the released decoder {worst:.3g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, help="EdgeSAM's edge_sam_3x_encoder.onnx")
    ap.add_argument("--decoder", required=True, help="EdgeSAM's edge_sam_3x_decoder.onnx")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--ir", type=int, default=9, help="cap IR; HBDK 4.x rejects IR>9")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    enc = os.path.join(a.out_dir, "edge_sam_encoder_bpu.onnx")
    export_encoder(a.encoder, enc, a.ir)
    builds = [("decoder_sp1_pe.onnx", [1.0]), ("decoder_bp2_pe.onnx", [2.0, 3.0])]
    gauss = None
    for name, labels in builds:
        g = export_decoder(a.decoder, os.path.join(a.out_dir, name), len(labels), a.ir)
        assert gauss is None or np.array_equal(gauss, g)
        gauss = g
    pe_path = os.path.join(a.out_dir, "edge_sam_prompt_pe.npy")
    np.save(pe_path, gauss)
    print(f"[export] prompt encoding matrix -> {pe_path} {gauss.shape}")
    check(a.encoder, enc, a.decoder, [(os.path.join(a.out_dir, n), l) for n, l in builds], gauss)
    print("[export] done. Now run calib.py for the encoder and each decoder build.")


if __name__ == "__main__":
    main()
