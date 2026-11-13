# YOLOE-26m — indoor objects with masks, a fixed 99-class vocabulary

Upstream: [Ultralytics YOLOE](https://github.com/ultralytics/ultralytics)
(YOLOE-26m-seg, text-prompt). Open-vocabulary: the class set is normally a
runtime text prompt. This recipe freezes one prompt list — ten indoor
navigation landmarks plus 89 household objects — into the head and compiles a
plain 99-class instance segmenter. Upstream licence: **AGPL-3.0** — copyleft.

> **Recipe only — no `.hbm` in this repo.** A compiled `.hbm` is a derivative of
> the AGPL Ultralytics weights. Rebuild it from this recipe; commercial use needs
> an Ultralytics Enterprise licence. See [Licence](#licence).

| build | input | outputs | on-board |
|---|---|---|---|
| `yoloe26m_indoor99_seg_nashm_640x640_nv12.hbm` | 1×3×640×640 nv12 | 10 = 3×[cls 99, box 4, coef 32] + proto, NHWC | 6.06 ms BPU; board mAP50 0.484 vs float 0.478 |

The class list is `INDOOR` in [`indoor_spec.py`](indoor_spec.py), in class-id
order; `export.py --labels` writes it next to the model as
`yoloe26m_indoor99_labels.txt` (BCDL's `fetch_models.sh` installs both).

## What goes wrong on this model

**1. The cosine gate rejects a build the task metric accepts.** The compiler
reports the class outputs at 0.992–0.995, but the box outputs at 0.967 / 0.972 /
0.993 and the mask coefficients at 0.96–0.97 — under the usual 0.99. Gated on
cosine, this build fails. Measured on held-out ground truth it does not: board
mAP50 over the 25 groups with at least 20 boxes is **0.484 against 0.478 for
float**. What int8 does do is move **near-tied classes in both directions** —
stairs 0.25 → 0.33 and windows 0.20 → 0.27, but window blinds 0.38 → 0.22 and
bottles 0.54 → 0.46 — because quantisation flips which of two close classes wins
a cell. Running the float model on NV12-round-tripped input (0.482) rules out the
chroma subsampling. Read `expected.json` → `task_metric`, not the cosine table.

**2. Scoring Open Images as if it were COCO invents false positives.** Open
Images labels are *verified*, not exhaustive: an image without a `Chair` box may
simply never have been checked for chairs. Score every class on every image and a
correct chair detection there counts as a false positive. `eval_lib.evaluate()`
applies the Open Images rule — a class group is scored only on images where it
was human-verified, positive or negative — and lets group-of boxes absorb the
detections that fall inside them. `eval_build_set.py` keeps the verified labels
for exactly this.

**3. A zero-shot class is not a trained class.** Nothing here was trained on
these 99 names; every class is YOLOE's open-vocabulary prior for that prompt.
Measured consequences, all in `expected.json`:

- **Computer monitors are a blind spot** (AP 0.03). `eval_prompt_probe.py` tried
  six prompts (`monitor`, `computer screen`, `lcd monitor`, …): the best reached
  0.17, and the monitor in BCDL's `office_desk.jpg` scores 0.019 even with a
  three-class vocabulary. That is the model, not the vocabulary.
- **Navigation classes score low.** `eval_places_nav.py`, on Places365 scene
  images as presence labels: escalator image-level AP 0.74, elevator 0.46,
  stairs 0.35 (a supervised Open Images YOLOv8s: 0.45). At a 0.25 threshold only
  about a fifth of elevator images get a detection — set a lower per-class
  threshold on your own frames.
- **Against a supervised detector**: level overall (0.481 for Ultralytics'
  YOLOv8s trained on Open Images, which also has the evaluation set's annotation
  conventions on its side) — ahead on beds, toilets, appliances and bottles, level
  on doors, behind on stairs, windows, shelves, cabinets and books.

**4. The embeddings are folded once, from the one-to-one branch.**
`get_text_pe()` already runs the auxiliary text head and L2-normalises, so
`export.py` hands its result to `head.fuse()` as it is. YOLOE-26 is an
end-to-end head; the export takes the **one-to-one** branch (the one native
inference uses). `eval_float.py --check N` compares the exported graph,
decoded, with native Ultralytics inference: on the first 100 evaluation images
415 of 426 confident detections match (same class, box IoU > 0.9, mean score
difference 0.0021); the rest are where native top-k and per-cell argmax
legitimately differ.

**5. Bigger is not better on the classes that matter for navigation.**
YOLOE-26s → m buys 2.5 points overall (bottles 0.22 → 0.54); m → l buys 0.5
(both measured with prompt ensembles) and nothing on door + stairs. Prompt ensembles (averaged synonym embeddings) moved
the aggregate by nothing and individual classes both ways. Both are recorded in
`rejected_builds`.

## Running it

Weights, into this directory: `yoloe-26m-seg.pt` and `mobileclip2_b.ts`
(Ultralytics release assets; place the text encoder here yourself if its
automatic download fails), plus `yolov8s-oiv7.pt` for the supervised reference.

```bash
# 0. data: Open Images V7 annotation CSVs into $OIV7, then build the eval set
#    (downloads ~2,070 images into $OIV7/images; writes indoor_eval.json,
#    indoor_calib.json, eval_ids.json, pred2g.json)
#    oidv7-class-descriptions.csv
#    validation-images-with-rotation.csv  oidv7-val-annotations-human-imagelabels.csv
#    validation-annotations-bbox.csv      test-images-with-rotation.csv
#    oidv7-test-annotations-human-imagelabels.csv  test-annotations-bbox.csv
python -I eval_build_set.py --data $OIV7

# 1. weights -> split-head seg ONNX with the 99-class vocabulary + labels file
python export.py --task seg --output yoloe26m_indoor99_seg_bpu.onnx \
                 --labels yoloe26m_indoor99_labels.txt

# 2. calibration (120 indoor images, disjoint from the eval set)
python calib.py --config config.yaml --data $OIV7

# 3. compile
./compile.sh --config config.yaml --gpu <ampere-or-newer>

# 4. float reference + supervised baseline, then score
python eval_float.py --data $OIV7 --onnx yoloe26m_indoor99_seg_bpu.onnx --tag float --out eval
python eval_score.py --data $OIV7 eval/preds_float.json eval/preds_yolov8s_oiv7.json

# 5. on the board (BCDL built): run the .hbm, bring the JSON back, score it
python board_eval.py --hbm yoloe26m_indoor99_seg_nashm_640x640_nv12.hbm \
    --images $OIV7/images --ids $OIV7/eval_ids.json --pred2g $OIV7/pred2g.json \
    --labels yoloe26m_indoor99_labels.txt --out preds_board.json
python eval_score.py --data $OIV7 eval/preds_float.json preds_board.json
```

`--gpu` is an **nvidia-smi index** handed to docker, not `CUDA_VISIBLE_DEVICES`
(see [CONVERSION.md](../../CONVERSION.md#traps)). For a mask check, run
`eval_float.py --dump-raw 40` and give the resulting `.npz` to
`board_mask_compare.py`; `board_decoder_check.py` takes the same `.npz` and shows
the host evaluator and BCDL's decoder agree box for box. To try another
vocabulary, edit `INDOOR` (and the scoring maps under it) in `indoor_spec.py` and
re-run from step 1 — a different vocabulary is a different `.hbm`.

## Status

**Complete.** Built from this recipe and board-verified end to end: task metric
on 1952 held-out images, mask agreement on 40 (mean IoU 0.928 for instances both
find), decoder equivalence, latency. The recipe as committed was re-run on the
convert host against the original build: same evaluation set, identical
calibration arrays, identical ONNX outputs, same score.

## Licence

Ultralytics YOLOE is **AGPL-3.0**; the weights, the exported ONNX and any `.hbm`
compiled from them are derivatives under it. The head also carries class
embeddings computed with the MobileCLIP2 text encoder Ultralytics distributes,
whose own terms were not reviewed. This repo's scripts are MIT; the model is not
ours. The evaluation data (Open Images V7: annotations CC BY 4.0, images listed
as CC BY 2.0) is used, not redistributed.
