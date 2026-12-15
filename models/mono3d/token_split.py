#!/usr/bin/env python3
"""Graph rewrite 2 of 2, the one that matters: the token split.

The ViT carries 5 prefix tokens (cls + 4 registers) and 1920 patch tokens
(24 x 80 at 384 x 1280). The prefix tokens' residual-stream values reach about
1800; the patch tokens mostly stay under 100. hb_compile quantizes a tensor with
one scale, so in the original graph those 5 tokens set the int16 step for all
1925 — too coarse for the depth cues in the patch tokens. The int16 build of the
unsplit graph reads depth about 0.35 m short on average, and the same bit widths
as this recipe without the split lose about a fifth of the moderate 3-D AP.

Here the two groups become separate residual streams. Everything per token —
LayerNorm, the attention output projection, the MLP, the residual adds — is
cloned per stream, so each stream gets its own scales. The two LN1 outputs are
concatenated only to feed the attention core (q/k/v, RoPE, scores, softmax,
attn x v), whose output is sliced back. The DPT taps read the patch stream
directly (LayerNorm is per token, so norm(x)[5:] == norm(x[5:])). Block 0's
prefix LayerNorm depends on parameters only and is constant-folded; block 11's
prefix stream after attention feeds nothing and is removed.

Exact in float. The per-block pieces are found from the graph (the nodes between
two tensors) rather than from node counts, so it takes the ORT-folded export
with or without qkv_split.py applied first.

usage: token_split.py <in.onnx> <out.onnx>
"""
import copy
import sys
from collections import defaultdict

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

NP, NI, NT = 5, 1920, 1925   # prefix tokens, patch tokens (24 x 80), total
SP, SI = "__tsp", "__tsi"     # node/tensor suffixes of the prefix and patch streams


def split(m):
    """In place on a loaded ModelProto; returns it."""
    g = m.graph
    I = {t.name: t for t in g.initializer}
    nodes = list(g.node)
    pos = {id(n): k for k, n in enumerate(nodes)}
    prod = {o: n for n in nodes for o in n.output}
    cons = defaultdict(list)
    for n in nodes:
        for i in n.input:
            cons[i].append(n)


    def add_init(name, arr):
        if name not in I:
            t = nh.from_array(np.asarray(arr), name)
            g.initializer.append(t)
            I[name] = t
        return name


    def region(start, stop, skip=()):
        """nodes reachable forward from tensor `start`, not past tensor `stop`, in graph order."""
        seen, st = {}, [start]
        while st:
            t = st.pop()
            for n in cons.get(t, []):
                if id(n) in seen or n.name in skip:
                    continue
                seen[id(n)] = n
                if stop not in n.output:
                    st += list(n.output)
        return sorted(seen.values(), key=lambda n: pos[id(n)])


    def clone(n, imap, sfx, ntok):
        c = copy.deepcopy(n)
        c.name = n.name + sfx
        for k, i in enumerate(c.input):
            if i in imap:
                c.input[k] = imap[i]
            elif n.op_type == "Reshape" and k == 1 and i in I:
                s = nh.to_array(I[i]).copy()
                if (s == NT).sum() == 1:
                    s[s == NT] = ntok
                    c.input[k] = add_init(i + sfx, s)
                else:
                    assert (s == -1).sum() == 1 and (s == NT).sum() == 0, (n.name, s)
            else:
                assert i in I or i == "", (n.name, i)  # every activation input must be on this stream
        for k, o in enumerate(c.output):
            imap[o] = o + sfx
            c.output[k] = o + sfx
        return c


    def back(dst, src):
        """nodes on the paths from tensor src to tensor dst (every activation traced back to src)."""
        seen, st = {}, [dst]
        while st:
            t = st.pop()
            if t == src or t in I or t == "":
                continue
            n = prod[t]
            if id(n) not in seen:
                seen[id(n)] = n
                st += list(n.input)
        assert 0 < len(seen) < 80, (dst, src, len(seen))
        return sorted(seen.values(), key=lambda n: pos[id(n)])


    byname = {n.name: n for n in nodes}

    # ---- stream heads: prefix = constant cls/register parameters, patches = patch embedding
    cat0 = prod["/backbone/Concat_4_output_0"]
    assert cat0.op_type == "Concat" and all(x in I for x in cat0.input[:2])
    xp0 = add_init("prefix_tokens", np.concatenate([nh.to_array(I[x]) for x in cat0.input[:2]], 1))
    assert nh.to_array(I[xp0]).shape == (1, NP, 384)
    mp = {cat0.output[0]: xp0}
    mi = {cat0.output[0]: cat0.input[2]}

    emit = {}      # id(original node) -> list of replacement nodes (emitted at its position)
    drop = set()   # ids of original nodes replaced
    for b in range(12):
        pre = f"/backbone/blocks.{b}/"
        X = f"/backbone/blocks.{b - 1}/Add_1_output_0" if b else cat0.output[0]
        add0, add1 = byname[pre + "Add"], byname[pre + "Add_1"]
        (br1,) = [i for i in add0.input if i != X]
        (br2,) = [i for i in add1.input if i != add0.output[0]]
        qmm = byname.get(pre + "attn/q/MatMul") or byname[pre + "attn/qkv/MatMul"]
        ln1_out = qmm.input[0]
        t2 = pre + "attn/Transpose_2_output_0"
        ln1 = back(ln1_out, X)
        proj = back(br1, t2)
        mlp = back(br2, add0.output[0])
        if b == 0:
            print("[token_split] block 0 pieces:", [n.op_type for n in ln1], [n.op_type for n in proj],
                  [n.op_type for n in mlp])
        for chain in (ln1, proj, [add0], mlp, [add1]):
            for n in chain:
                drop.add(id(n))
        # slices of the attention output
        sp, si = t2 + SP, t2 + SI
        z, f, e, one = (add_init(f"ts_{v}", np.array([v], np.int64)) for v in (0, NP, NT, 1))
        sl = [h.make_node("Slice", [t2, z, f, one], [sp], name=f"/backbone/blocks.{b}/attn/ts_slice_p"),
              h.make_node("Slice", [t2, f, e, one], [si], name=f"/backbone/blocks.{b}/attn/ts_slice_i")]
        mp[t2], mi[t2] = sp, si
        for n in ln1:
            emit[id(n)] = [clone(n, mp, SP, NP), clone(n, mi, SI, NI)]
        emit[id(ln1[-1])].append(h.make_node("Concat", [ln1_out + SP, ln1_out + SI], [ln1_out], axis=1,
                                             name=f"/backbone/blocks.{b}/norm1/ts_concat"))
        for k, n in enumerate(proj + [add0] + mlp + [add1]):
            emit[id(n)] = (sl if k == 0 else []) + [clone(n, mp, SP, NP), clone(n, mi, SI, NI)]

    # ---- DPT taps: final norms on the patch stream only, replacing norm(x) -> Slice[5:]
    taps = 0
    for b in (2, 5, 8, 11):
        X = f"/backbone/blocks.{b}/Add_1_output_0"
        found, st, seen = [], [X], set()
        while st:  # forward from the block output, outside the blocks, to the Slice[5:]
            for n in cons[st.pop()]:
                if n.name.startswith("/backbone/blocks.") or id(n) in seen:
                    continue
                seen.add(id(n))
                if n.op_type == "Slice":
                    found.append(n)
                else:
                    st += list(n.output)
        assert len(found) == 1, found
        s = found
        st = nh.to_array(I[s[0].input[1]]); ax = nh.to_array(I[s[0].input[3]])
        assert st.tolist() == [NP] and ax.tolist() == [1], (st, ax)
        chain = back(s[0].input[0], X)
        tail = [s[0].input[0]]
        tmap = {X: mi[X]}
        cl = [clone(n, tmap, SI, NI) for n in chain]
        for c in cl:
            for k, o in enumerate(c.output):
                if o == tail[0] + SI:
                    c.output[k] = s[0].output[0]
        for n, c in zip(chain, cl):
            drop.add(id(n)); emit[id(n)] = [c]
        drop.add(id(s[0])); emit[id(s[0])] = []
        taps += 1

    out = []
    for n in nodes:
        if id(n) in emit:
            out += emit[id(n)]
        elif id(n) not in drop:
            out.append(n)
    del g.node[:]
    g.node.extend(out)

    # ---- constant folding (block 0's prefix LN1 is a function of parameters only)
    nf = 0
    while True:
        done = False
        for n in list(g.node):
            if n.input and all(i in I or i == "" for i in n.input):
                ev = ReferenceEvaluator(n)
                feeds = {i: nh.to_array(I[i]) for i in n.input if i}
                res = ev.run(None, feeds)
                for o, v in zip(n.output, res):
                    v = np.asarray(v)
                    add_init(o, v.astype(np.float32) if v.dtype == np.float64 else v)
                g.node.remove(n); nf += 1; done = True
        if not done:
            break

    # ---- dead code (block 11's prefix stream after attention)
    live = {o.name for o in g.output}
    keep = []
    for n in reversed(list(g.node)):
        if any(o in live for o in n.output):
            keep.append(n); live.update(n.input)
    nd = len(g.node) - len(keep)
    del g.node[:]
    g.node.extend(reversed(keep))
    used = {i for n in g.node for i in n.input}
    for t in list(g.initializer):
        if t.name not in used:
            g.initializer.remove(t)
    del g.value_info[:]
    onnx.checker.check_model(m)
    print(f"[token_split] split 12 blocks, {taps} taps, folded {nf}, dead {nd}, nodes {len(g.node)}")
    return m


if __name__ == "__main__":
    onnx.save(split(onnx.load(sys.argv[1])), sys.argv[2])
