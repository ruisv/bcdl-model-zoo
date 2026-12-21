# EdgeSAM — promptable segmentation, 1024×1024

Segment Anything for the edge: click a point or drag a box, get a mask. EdgeSAM
keeps SAM's promptable split but distils the ViT-H image encoder down to a
lightweight **RepViT** backbone, so it runs on-device.
Upstream: [chongzhou96/EdgeSAM](https://github.com/chongzhou96/EdgeSAM). The recipe
starts from the two ONNX files its authors publish (`edge_sam_3x_encoder.onnx`,
`edge_sam_3x_decoder.onnx`).

Three `.hbm` and one matrix — one encoder, two decoders:

| build | BCDL consumes | RDK S100P, BPU |
|---|---|---|
| `edge_sam_encoder_nashm.hbm` | raw pixels → `image_embeddings` [1,256,64,64], run **once per image** | 7.9 ms |
| `edge_sam_decoder_sp1_pe_nashm.hbm` | 1-point prompt → 4 masks, run **per prompt** | 1.7 ms + 1.0 ms CPU |
| `edge_sam_decoder_bp2_pe_nashm.hbm` | box (2 corners) prompt → 4 masks, run **per prompt** | 1.6 ms + 1.0 ms CPU |
| `edge_sam_prompt_pe.npy` | the prompt encoder's Gaussian matrix [2,128]; BCDL computes the decoders' `point_pe` input with it | — |

BCDL's `SamSession` takes all four: `SamSession(encoder, decoder, box_decoder=...,
prompt_pe="edge_sam_prompt_pe.npy")`. Through it, on 76 prompts from VOC2012 val
(below), box masks agree with the ground truth at **IoU 0.86** (float model 0.89)
and point masks at 0.62 (float 0.63; 0.77 with SamSession's default largest-mask
pick). The decoders' CPU time is the stability score the released decoder computes.

**Licence tier D — EdgeSAM upstream terms are not yet reviewed.** This directory
is a recipe only; check the upstream licence and the weights' terms before
compiling for redistribution or shipping a `.hbm`.

## The traps

**1. The prompt's positional encoding has to leave the BPU.** SAM encodes each
prompt point as `[sin, cos]` of its coordinate, normalised to [-1, 1] and
projected through a fixed random Gaussian matrix. Compiled for the BPU, that
path breaks in the box decoder: in `node_info.csv` the normalisation (`/Sub`,
`2x − 1`) has a quantised cosine of **0.18**, at int8 and at int16 alike, where
the point decoder's is 1.0. The box decoder's masks fall apart with it. Built
the obvious way (coordinates in), on an RDK S100P:

| decoders | box: IoU with the ground truth | box: IoU with the float model's mask | point: IoU with the ground truth |
|---|---|---|---|
| float model (ONNX Runtime) | 0.887 | — | 0.626 |
| coordinates in, int8 | **0.546** | 0.570 | 0.579 |
| coordinates in, int16 everywhere | 0.605 | 0.644 | 0.619 |
| coordinates in, int16 + float softmax | 0.603 | 0.640 | 0.619 |
| **`point_pe` in (this recipe), int8** | **0.859** | **0.899** | **0.622** |

The rows with coordinates in run on the earlier encoder build; with that encoder
the `point_pe` decoders give 0.856, 0.899 and 0.638, so the gain is the decoders'.

Neither bit width nor softmax precision is the cause (the attention softmax was
the other suspect: its calibrated cosine is 0.82 in one cross-attention). Feeding
the encoding instead of the coordinates is: `export.py` cuts each decoder after
it, so the decoders take `point_pe` [1,N,256], and writes the matrix out as
`edge_sam_prompt_pe.npy`. `prompt_pe.py` is the one definition of the encoding;
`calib.py` uses it for the calibration data and BCDL's `bcdl.sam_prompt_pe`
computes the same at run time. The per-label embeddings stay in the graph. In
ONNX Runtime the cut decoders, fed the CPU encoding, match the released decoder
fed the coordinates to 8e-5.

**2. The encoder/decoder split is the whole point.** The encoder is the
expensive part and depends only on the image, so it runs **once per frame**; the
decoder runs **once per prompt** — every click, every box. A single fused graph
would re-run the encoder on every interaction. BCDL encodes once, caches the
`[1,256,64,64]` embedding and pays only the decoder per prompt.

**3. Fixed prompts, static graph — each arity is its own compiled decoder.** The
released decoder takes a *dynamic* number of points. A BPU graph is static, so
`export.py` fixes the count with onnxsim and there is one decoder per arity:

| build | points | `point_labels` | `point_pe` | meaning |
|---|---|---|---|---|
| `sp1` | 1 | `[1,1]` | `[1,1,256]` | one foreground point (label 1) |
| `bp2` | 2 | `[1,2]` | `[1,2,256]` | a box as two corners (labels 2, 3) |

SAM's point labels: `1` = foreground, `0` = background, `2` = box top-left, `3` =
box bottom-right, `-1` = padding. Another prompt shape (point + box,
multi-point) is another decoder. The low-res mask upsample to the original frame
is CPU post-processing in BCDL.

**4. The decoder must be calibrated on REAL encoder embeddings, not random
tensors.** `image_embeddings` is the manifold the prompt attends against.
Calibrated on `np.random` tensors the decoder compiles clean, runs at full speed
and segments to garbage. So `calib.py --part decoder` runs the exported encoder
on the calibration images and feeds its outputs, with prompts sampled inside each
image's valid (non-padded) region and encoded through `prompt_pe.py`.

**5. `raw_image` + `no_preprocess`: the normalisation is in the encoder graph.**
`export.py` prepends SAM's `(x − pixel_mean) / pixel_std` to the released
encoder, so the board feeds raw RGB pixels after the resize-longest-side-to-1024
+ pad letterbox, which stays on the CPU (it is per-image and aspect-dependent).
The calibration tensors are raw [0,255] pixels too.

**The encoder is slower than its estimate, and that is the backbone.**
`hb_compile` estimates 3.5 ms; the board takes 7.9 ms. It is not the neck: with
the neck cut off the encoder takes 7.75 ms, and rewriting the neck's two
LayerNorms so their channel means are 1×1 convolutions changes nothing (7.88 ms).
The time is in the RepViT backbone at 1024×1024. Its embedding's cosine with the
float encoder is 0.96 on the evaluation images (worst 0.91), and the masks above
are measured through it.

## Running it

All three builds go through `compile.sh`, which mounts this directory at `/ws`
and hands the container one GPU (`--gpu` is an nvidia-smi index; the card must be
Ampere or newer).

```bash
# [1/3] EdgeSAM's released ONNX -> encoder + two decoders + the prompt matrix
#       (needs onnx, onnxsim, onnxruntime; checks itself against the released files)
python export.py --encoder /path/to/edge_sam_3x_encoder.onnx \
                 --decoder /path/to/edge_sam_3x_decoder.onnx --out-dir .

# [2/3] calibration (64 images; the measured build used VOC2012 train images)
python calib.py --config config_encoder.yaml --part encoder \
                --images /path/to/images --limit 64
python calib.py --config config_decoder_sp1.yaml --part decoder \
                --images /path/to/images --limit 64 \
                --encoder-onnx edge_sam_encoder_bpu.onnx --prompt-pe edge_sam_prompt_pe.npy
python calib.py --config config_decoder_bp2.yaml --part decoder \
                --images /path/to/images --limit 64 \
                --encoder-onnx edge_sam_encoder_bpu.onnx --prompt-pe edge_sam_prompt_pe.npy

# [3/3] compile each build
./compile.sh --config config_encoder.yaml     --gpu 2
./compile.sh --config config_decoder_sp1.yaml --gpu 2
./compile.sh --config config_decoder_bp2.yaml --gpu 2
```

Ship `edge_sam_prompt_pe.npy` with the decoders: it comes from the same
checkpoint, and `SamSession` refuses a `point_pe` decoder without it.

## Evaluation

```bash
# on the convert host: VOC2012 val prompts + the released float model's masks
python eval_prep.py --voc /path/to/VOCdevkit/VOC2012 \
    --encoder edge_sam_encoder_bpu.onnx --decoder edge_sam_3x_decoder.onnx
# on the board, through bcdl.SamSession
python eval_board.py eval_set.npz enc_out/edge_sam_encoder_nashm.hbm \
    dec_out/edge_sam_decoder_sp1_pe_nashm.hbm dec_bp_out/edge_sam_decoder_bp2_pe_nashm.hbm \
    --prompt-pe edge_sam_prompt_pe.npy
```

`eval_prep.py` takes every 60th image of VOC2012's segmentation val list (24
images, none of them in the calibration set) and up to three objects in each, the
largest first, each at least 1% of the image. Each object gives a point prompt —
the interior point farthest from its boundary — and a box prompt, its bounding
box: 76 prompts. The reference is the released float model in ONNX Runtime with
optimisations off. `eval_board.py` picks the mask the way SAM does for the float
model (a point: the best-scoring of the three multimask outputs; a box: the
single-mask output 0), takes it to the original image as `SamSession` does and
scores it against VOC's instance mask, border pixels ignored. Shipped build, RDK
S100P:

| prompt | IoU with the ground truth: float | board | board, largest-mask pick | IoU with the float model's mask |
|---|---|---|---|---|
| point | 0.626 | 0.622 | 0.770 | 0.879 |
| box | 0.887 | 0.859 | 0.829 | 0.899 |

For a single point the largest of the four masks matches VOC's whole-object
masks better than the best-scoring one, which is why `SamSession.predict` picks
by area; for a box SAM's single-mask output is the better pick, and
`SamSession.predict_box` takes it from a `point_pe` decoder.

## Status

Built from the released ONNX, calibrated on 64 VOC2012 train images, compiled
with OpenExplorer 3.7.0 and measured on an RDK S100P (system software 4.0.5)
through BCDL's `SamSession`: the latency and IoU figures above. The licence is
still unreviewed (tier D).
