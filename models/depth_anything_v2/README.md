# Depth Anything V2 Small — monocular depth, 686×518

One image in, a dense relative depth map out: [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
**Small** (ViT-S/14 encoder, DPT head, 24.8M parameters) at 686×518, the same
input as the vendor's model zoo build. BCDL's `DepthEstimator` decodes it.

| build | on-board | against our float model (250 images) |
|---|---|---|
| **`depth_anything_v2_vits_nashm_686x518.hbm`** (this recipe) | **34.8 ms** | AbsRel 0.024 · δ1 0.994 · Pearson 0.9993 |
| all-int16, max calibration, same graph | 47.2 ms | AbsRel 0.018 · δ1 0.997 · Pearson 0.9996 |
| the vendor zoo's `depth_any.hbm` | 105.2 ms | see [below](#the-vendor-build-is-not-a-quantisation-baseline) |

On-board times are from an RDK S100P: inference through BCDL's Python `Engine` on the
vendor runtime as it ships (libdnn, BCDL's CPU kernels off), back to back with the
builds alternating, median of 60. On BCDL's default runtime the builds that are all
on the BPU are 0.2 ms faster, and the zoo build takes 99.7 ms.

Upstream licence: **Apache-2.0** for the Small model's code and weights. (Base,
Large and Giant are CC-BY-NC-4.0: this recipe exports any of them, but only the
Small build may be redistributed.) The ONNX export comes from
[fabio-sim/Depth-Anything-ONNX](https://github.com/fabio-sim/Depth-Anything-ONNX)
(Apache-2.0).

The calibration images come from nuScenes (CC BY-NC-SA 4.0), KITTI (CC BY-NC-SA
3.0) and Open Images V7. They set only the per-tensor quantisation thresholds,
and no image ships with the `.hbm` or can be recovered from it, so the build is
published under the weights' Apache-2.0:
[`ruisv/bcdl-depth-anything-v2`](https://huggingface.co/ruisv/bcdl-depth-anything-v2).
If your reading of those two licences is stricter, calibrate on images of your
own, with street, outdoor and indoor scenes in similar proportions, and check
the result with `metrics.py`. That has not been measured here.

The output is **relative inverse depth** (larger is nearer), with an unknown
scale and shift per image — not metric depth. BCDL's `DepthEstimator`
normalises it to [0, 1] by default.

## Steps

```bash
# 0. the upstream ONNX, dynamic shapes (fabio-sim/Depth-Anything-ONNX, commit 9abf814)
python dynamo.py export --encoder vits --output weights/depth_anything_v2_vits_17.onnx --opset 17 -b 0 -h 0 -w 0
# 1. static 1x3x518x686 graph
python export.py --src /path/to/depth_anything_v2_vits_17.onnx
# 2. the bit widths (already in config.yaml; re-run after changing the rules)
python widths.py dav2s_518x686.onnx config.yaml --check
# 3. calibration set (200) and evaluation set (250)
python calib.py --nuscenes /path/to/nuscenes --kitti /path/to/kitti --oiv7 /path/to/oiv7/indoor
# 4. compile
./compile.sh --gpu 0
# 5. on the board, then back on the host
python board_eval.py out/depth_anything_v2_vits_nashm_686x518.hbm eval board.npy
python metrics.py --float dav2s_518x686.onnx eval float.npy
python metrics.py float.npy board.npy
```

Rerun on the convert host, `export.py` writes an ONNX byte-identical to the one
the shipped build was compiled from, and `calib.py` reproduces its 200
calibration samples and 250 evaluation images file for file.

## No token split here, but the class token still decides the build

Mono3D, the other ViT in this zoo, needed its prefix tokens split into their own
residual stream (see [`mono3d`](../mono3d/)): there they reach about 1800 while the
patch tokens stay under 100, and one int16 scale for both is too coarse for the
patches. Measured in float on 20 evaluation images, Depth Anything V2 Small has
nothing like that:

| tensor | class token max | patch tokens max |
|---|---|---|
| residual stream, blocks 0–8 | 0.5–5.0 | 0.3–2.6 |
| residual stream, block 9 / 10 output | 14.1 / 17.2 | 2.9 / 7.6 |
| residual stream, block 11 | 9.0 / 3.6 | 17.9 / 24.9 |
| attention scores | — | ≤ 402 |

The ratio is at most about 6, and no patch token has a norm above four times the
median in any block: max-calibrated int16 holds all of it. A token-split build was
measured too — 36.0 ms, the same mean accuracy, slightly better only on the worst
image — so this recipe ships the plain graph.

What does matter is **how the range is calibrated**. The class token is one of
1814 tokens and the largest of them, so any percentile calibration clips it first.
The vendor zoo build's configuration is `all_node_type int16` with max calibration
at `max_percentile 0.99999`; on this graph that sets the residual-stream threshold
at a fifth to a sixth of the class token's value from block 3 on:

| residual stream | float class token max | threshold at p99.999 | threshold at max | cosine, p99.999 | cosine, max |
|---|---|---|---|---|---|
| block 3 output | 1.7 | 0.27 | 1.83 | 0.957 | 0.996 |
| block 6 output | 2.9 | 0.51 | 1.35 | 0.931 | 0.996 |
| block 9 output | 14.1 | 1.82 | 4.11 | 0.911 | 0.996 |
| block 10 output | 17.2 | 3.32 | 12.48 | 0.898 | 0.996 |

The class token is an attention sink, so clipping it skews every attention map.
Compiled that way, our graph scores AbsRel 0.071 and δ1 0.945 against its float
model, and on some images the Pearson correlation drops to about 0. hb_compile's
default search picks max calibration for this model, which is what `config.yaml`
uses: AbsRel 0.018 all-int16, 0.024 with this recipe's bit widths.

## OpenExplorer 3.7.0 puts a large int16 Resize on the CPU

Compiled all-int16, three Resizes — the two largest upsamplings in the DPT neck
(`refinenet1`, `refinenet2`) and the head's final, full-resolution one — run as
BPU+CPU: **351 ms** on the board, against a static estimate of 39 ms (58 ms with
BCDL's CPU kernels, still 11 ms more than with those Resizes on the BPU). With the
neck in int8 only the head's Resize is left, and it alone costs 248 ms. An int8
input on each of them keeps the whole graph on the BPU; `widths.py` pins that,
and the head's Resize is the one int8 input in this build that is there for
speed rather than accuracy.

## The bit widths

All int16, with int8 on the ViT linear weights, q / kᵀ / v into the attention
matmuls, the attention output into proj, the GELU's "+1", the patch embedding,
the DPT taps and neck, and the head's convolution weights — the plan that works on
Mono3D, written as rules over node names (`widths.py`, 246 node inputs on 182
nodes). What stays int16: the residual stream, every LayerNorm, the MLP
activations, the attention scores and softmax, the head's activations.

| build | on-board | AbsRel | δ1 | Pearson (min) | cosine (min) |
|---|---|---|---|---|---|
| all-int16, max calibration | 47.2 ms | 0.018 | 0.997 | 0.9996 (0.997) | 0.99986 |
| **these bit widths** | **34.8 ms** | 0.024 | 0.994 | 0.9993 (0.990) | 0.99976 |
| these bit widths, token split | 36.0 ms | 0.023 | 0.995 | 0.9993 (0.993) | 0.99976 |

The step from 47.2 to 34.8 ms is smaller than on Mono3D, because under
`all_node_type int16` hb_compile already makes kᵀ and v int8 (an activation ×
activation MatMul's second input); the rest of the int8 is worth 26%. The
hardest image in the set — indoors, a low dynamic range, max / median 2.0 — has
δ1 0.87 all-int16 and 0.71 with these bit widths. If that kind of scene is your
use case, take the all-int16 build (a `node_config` with only those three Resize
inputs in int8).

## How the accuracy is measured

`metrics.py`, on 250 images that the calibration does not use (nuScenes 80,
KITTI 80, OIV7 indoor 90), with the float model and the board fed the same
uint8 PNG. Per image, the board output is least-squares scale+shift aligned to
the float output, since the model is only defined up to both; AbsRel and
δ < 1.25 count pixels whose float value is at least 5% of that image's 99th
percentile (the sky and far field, where a relative error on a near-zero
inverse depth means nothing, are left out); Pearson and cosine take every pixel.

## The vendor build is not a quantisation baseline

The model zoo's `depth_any.hbm` (nash-e, HBDK 4.2.2, input `pixel_values`,
output `predicted_depth`) was compiled from the vendor's own export of the
model, not from this ONNX. Its outputs are clear and plausible, but on a
different scale (medians 5–9 against 1.5–3 here) and, on some images, with a
different structure, so its AbsRel of 0.181 against our float model mixes the
model difference with its quantisation loss and cannot be read as either. What
can be said: the same configuration on our graph reproduces the same kind of
failure, and the 105 ms against 47 ms for the all-int16 rebuild cannot be split
between nash-e against nash-m, HBDK 4.2.2 against 4.7.5, and the export.

## Files

| file | what |
|---|---|
| `export.py` | static 1×3×518×686 graph, checked against the dynamic source |
| `widths.py` | the bit-width rules → `config.yaml`'s `quant_config` |
| `calib.py` | the preprocessing, the 200 calibration samples and the 250 evaluation images |
| `config.yaml` | the hb_compile config |
| `compile.sh` | hb_compile in the OpenExplorer container |
| `board_eval.py` | the board half of the evaluation, through BCDL |
| `metrics.py` | the float reference and the scores |
| `expected.json` | what a rebuild should reproduce |
