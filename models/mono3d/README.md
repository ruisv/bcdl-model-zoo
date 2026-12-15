# Mono3D — monocular 3-D detection, and five tokens that broke int16

One camera image in, KITTI-style 3-D boxes out (car / cyclist / pedestrian):
a [SMOKE](https://github.com/lzccccc/SMOKE) head on DINOv3 ViT-S/16 with a DPT
neck, at 1280×384. BCDL's `Mono3dDetector` runs it.

| build | on-board BPU (back-to-back min) | KITTI val, Car, R40 3D @0.7 (easy / mod / hard) |
|---|---|---|
| **`mono3d_m3_384x1280_tsplit_nashm.hbm`** | **84.4 ms** | **10.15 / 6.89 / 5.97** |
| all-int16 build of the unsplit graph | 256.9 ms | 7.82 / 5.53 / 4.71 |
| int8 (compiler default) | 65 ms | no boxes at all |

Both rows scored on the board through BCDL's own preprocessing and decode
(`board_eval.py`), 3769 frames.

**Licence: recipe only.** The checkpoint is an in-house training on **KITTI**
(CC BY-NC-SA 3.0), starting from Meta's **DINOv3** ViT-S/16 weights, whose
DINOv3 License asks for its text and a "Built with DINOv3" notice with any
redistributed derivative and excludes military, weapons and trade-controlled
uses. The head and geometry code are SMOKE's (MIT). The weights are therefore
**non-commercial**, and neither the checkpoint nor the `.hbm` is distributed.
What is here exports any checkpoint with this network's layout (`model.py`).

## Five tokens set the step for 1925

The ViT carries **5 prefix tokens** (a class token and 4 registers) in front of
the 1920 patch tokens. Measured in float on KITTI, the prefix tokens' residual
stream reaches **about 1800**; the patch tokens mostly stay between 13 and 83
(one channel in the last block reaches about 590). The registers are attention
sinks — that is what large values in them are for — so this is the model
working as trained, not an outlier to clip: clipping those ranges to their
99.99th percentile takes the 3-D AP to zero.

hb_compile quantises a tensor with one scale. With 1800 in the tensor, the int16
step is about 0.06, which is coarse for the patch tokens, and the patch tokens
are where the depth is. The result compiles without a warning, the 2-D boxes
look right, and the depth is quietly biased:

| scored through upstream SMOKE's decoder on raw board outputs | 3D R40 (e / m / h) | depth error vs float (median abs / mean) |
|---|---|---|
| float | 9.33 / 6.19 / 5.09 | — |
| all-int16, unsplit | 7.44 / 5.30 / 4.09 | 0.406 m / **−0.347 m** |
| this recipe's bit widths, unsplit | 6.82 / 4.70 / 3.90 | 0.414 m / **−0.361 m** |
| this recipe's bit widths, token split | 8.76 / 5.69 / 4.90 | 0.167 m / +0.054 m |
| ... plus `qkv_split.py` (shipped) | 9.56 / 5.85 / 5.03 | 0.167 m / +0.056 m |

(This table uses the upstream decoder, which reads lower than BCDL's — see
[Evaluate through the deployment path](#evaluate-through-the-deployment-path).
Compare within a table, never across. Depth error is per box against the float
model's own boxes, matched at 2-D IoU ≥ 0.7.)

The same −0.35 m appears in the all-int16 build and in the mixed build without
the split, and disappears with the split: **it is the prefix tokens, not the bit
width.**

`token_split.py` keeps the two groups as separate residual streams. Everything
per token — LayerNorm, the attention output projection, the MLP, the residual
adds — is cloned per stream, so each stream gets its own scales; the two
LayerNorm outputs are concatenated only to feed attention, whose output is
sliced back. It is exact in float (max difference 2e-5 on outputs that reach
12.6), and every node stays on the BPU.

## Where the speed comes from

int16 everywhere is 257 ms. The cost is concentrated in one place: **the inputs
of the two attention matmuls** (q · kᵀ and attn · v). Taking those to int8
takes a ViT block from about 32 ms to about 9 ms on the board, and once the
tokens are split it costs nothing measurable in accuracy. `widths.py` writes the
whole plan as rules — int16 everywhere except:

- every ViT linear weight;
- q, kᵀ and v into the attention matmuls, and the attention output into the
  output projection;
- the GELU's "+1" constant;
- the patch embedding, the DPT taps and the DPT neck up to the reduce
  convolution;
- the detection-head convolution weights.

The residual streams, every LayerNorm, the MLP activations, the attention
scores and softmax, the GroupNorms and the head activations stay int16.

**hb_compile has an int8 default hiding in there.** Under
`all_node_type: int16`, the *second* input of an activation × activation MatMul
(kᵀ in q · kᵀ, v in attn · v) is still int8 unless a node config says otherwise.
This recipe relies on that; if you mean int16 there, you have to pin
`input1: int16` on the node.

`qkv_split.py` (q, k, v as separate projections) changes no box — the decoded
sets with and without it are identical — and saves 0.9 ms; it is kept for that.

## What turned out not to be needed

Before this recipe, the same accuracy was reached through a hand-built
quantiser, which needed LayerNorm rewritten into primitives, LayerScale and the
attention scale folded into the weights, and per-column weight scaling. Under
hb_compile none of it helps: the compiler's own lowering of LayerNorm, GELU and
Gemm is better, the graph is 1208 operators instead of 1986, and the build is
**7 ms faster** at the same accuracy. The token split is the one rewrite that
carries over.

## Evaluate through the deployment path

`board_eval.py` runs KITTI val on the board exactly as a deployment does —
original image and calibration, BCDL's preprocessing, `Mono3dDetector` — and
writes KITTI label files; `kitti_ap.py` scores them on the host.

**Upstream SMOKE's decoder reads lower than the deployment.** Its `select_topk`
computes the heatmap row as `index / width`, which has been true division since
torch 1.5, so the column leaks into the projected centre's y (up to about 0.3 m
at 55 m). BCDL floors the index, which is what the model was trained against.
The two paths also warp the image with different interpolation. The int16 build
scores 7.44 / 5.30 / 4.09 through upstream's decoder and 7.82 / 5.53 / 4.71
through BCDL's, so a comparison holds within one path and never across.

**Read R40, not R11.** At IoU 0.7 this model's moderate and hard recall tops out
near 0.2, so the 11-point AP counts two or three nonzero points, and one point
more or less moves it by a third for differences that are not there. `kitti_ap.py` prints both
because older papers quote R11.

## Steps

```bash
# host, torch env with timm; checkouts of the DINOv3 and SMOKE repos
python export.py --ckpt your_checkpoint.pth --dinov3 /path/to/dinov3 --smoke /path/to/SMOKE
python widths.py mono3d_m3_384x1280_tsplit.onnx config.yaml --check   # the config matches the rules
python calib.py --kitti /path/to/kitti/object/training                 # 200 train-split images -> cal/
./compile.sh --gpu N                                                   # -> out/mono3d_m3_384x1280_tsplit_nashm.hbm

# board, BCDL installed
python board_eval.py --hbm mono3d_m3_384x1280_tsplit_nashm.hbm \
    --kitti /path/to/kitti/object/training --out preds/tsplit

# host
python kitti_ap.py --preds preds/tsplit --kitti /path/to/kitti/object/training \
    --eval-repo /path/to/kitti-object-eval-python
```

`export.py` keeps every intermediate graph (raw export, ORT-folded, split) and
checks that the split graph computes the same function as the folded one before
it finishes.

## Traps

- **Calibrate on the training split.** `calib.py` does; the accuracy above is on
  val. The first build of this recipe calibrated on 200 val images and scored
  9.73 / 6.81 / 5.85 — the same within noise, so nothing was hiding there — but
  it let the evaluation images set the activation ranges, which is not a number
  to publish. The shipped build is the train-calibrated one.
- **The calibration data must already be normalised.** The model takes a
  `featuremap`; hb_compile does not apply `norm_type` to float32 calibration
  data, so raw pixels would calibrate a distribution the board never sees —
  cleanly.
- **The int8 default for an activation matmul's second input** (above).
- **Do not judge this model by its output cosine.** Against the float model's
  outputs over all of val, the unsplit builds score cls / reg cosine
  0.997 / 0.996 — comfortably past the usual gates — while reading depth 0.35 m
  short. The split takes them to 0.9996 / 0.9993, but nothing about 0.996 says
  "biased"; the depth error against the float model's own boxes does.
