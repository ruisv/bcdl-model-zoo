#!/usr/bin/env python3
"""Graph rewrite 1 of 2: split each block's fused qkv projection into q, k, v MatMuls.

Not needed for accuracy — hb_compile calibrates q, k^T and v separately at the
attention matmuls' inputs either way, and the decoded boxes come out identical
with or without this step — but it saves about 0.9 ms on the board. It also
folds the attention scale (applied to both q and k^T as sqrt(1/sqrt(d))) into
the q and k weights; RoPE is linear, so the fold commutes with it.

Exact in float. Written for this graph's node names (an ORT-folded export of
model.py); a different export needs its patterns checked.

usage: qkv_split.py <in.onnx> <out.onnx>
"""
import re
import sys

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh


def split(m):
    """In place on a loaded ModelProto; returns the shape-inferred model."""
    g = m.graph
    I = {t.name: t for t in g.initializer}
    A = lambda n: nh.to_array(I[n])
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)


    def add_init(name, a):
        t = nh.from_array(np.ascontiguousarray(a), name)
        g.initializer.append(t); I[name] = t


    drop, insert, rewire = set(), {}, {}
    nb = 0
    for n in g.node:
        mt = re.fullmatch(r"(/backbone/blocks\.\d+/attn/)qkv/MatMul", n.name)
        if not mt:
            continue
        p = mt.group(1)
        x, wn = n.input
        W = A(wn)
        C = W.shape[1] // 3
        nx = cons[n.output[0]][0]
        if nx.op_type == "Add":
            add = nx
            bias = A(add.input[1])
            rs = cons[add.output[0]][0]
        else:
            add, bias, rs = None, None, nx
        sp = cons[rs.output[0]][0]
        assert rs.op_type == "Reshape" and sp.op_type == "Split"
        T, H, D = [int(v) for v in A(rs.input[1])[[1, 3, 4]]]
        outs = []  # final tensor names for q, k, v (the Squeeze outputs)
        for so in sp.output:
            c = cons[so][0]
            if c.op_type == "Transpose":
                c = cons[c.output[0]][0]
            assert c.op_type == "Squeeze"
            outs.append(c.output[0])
            drop.add(c.name)
            for t in cons.get(so, []):
                drop.add(t.name)
        drop.update({n.name, rs.name, sp.name} | ({add.name} if add else set()))
        # scale muls on q (Mul_10) and k^T (Mul_11)
        s = None
        smm = next(z for z in g.node if z.name == p + "MatMul")  # scores = (q*s) @ (k^T*s)
        for inp in smm.input:
            mul = prod[inp]
            assert mul.op_type == "Mul" and mul.input[1] in I, (mul.op_type, mul.name)
            sv = float(A(mul.input[1]).ravel()[0])
            s = sv if s is None else s
            assert abs(sv - s) < 1e-7
            rewire[mul.output[0]] = mul.input[0]
            drop.add(mul.name)
        pn = p.strip("/").replace("/", "_")
        shp = pn + "_shp"
        add_init(shp, np.array([1, T, H, D], np.int64))
        new = []
        for j, (tag, sc, tr) in enumerate([("q", s, True), ("k", s, False), ("v", 1.0, True)]):
            add_init(f"{pn}_W{tag}", (W[:, j * C:(j + 1) * C] * sc).astype(np.float32))
            mmo, ado, rso = f"{pn}_{tag}_mm", f"{pn}_{tag}_lin", f"{pn}_{tag}_r"
            new += [h.make_node("MatMul", [x, f"{pn}_W{tag}"], [mmo], name=f"{p}{tag}/MatMul")]
            if bias is not None:
                add_init(f"{pn}_b{tag}", (bias[j * C:(j + 1) * C] * sc).astype(np.float32))
                new += [h.make_node("Add", [mmo, f"{pn}_b{tag}"], [ado], name=f"{p}{tag}/Add")]
            else:
                ado = mmo
            if tr:
                new += [h.make_node("Reshape", [ado, shp], [rso], name=f"{p}{tag}/Reshape"),
                        h.make_node("Transpose", [rso], [outs[j]], name=f"{p}{tag}/Transpose", perm=[0, 2, 1, 3])]
            else:
                new += [h.make_node("Reshape", [ado, shp], [outs[j]], name=f"{p}{tag}/Reshape")]
        insert[n.name] = new
        nb += 1

    out = []
    for n in g.node:
        if n.name in insert:
            out += insert[n.name]
        if n.name in drop:
            continue
        for i, v in enumerate(n.input):
            while v in rewire:
                v = rewire[v]
            n.input[i] = v
        out.append(n)
    del g.node[:]
    g.node.extend(out)
    used = {i for n in g.node for i in n.input}
    keep = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m)
    print(f"[qkv_split] split qkv in {nb} blocks; nodes {len(g.node)}")
    return m


if __name__ == "__main__":
    onnx.save(split(onnx.load(sys.argv[1])), sys.argv[2])
