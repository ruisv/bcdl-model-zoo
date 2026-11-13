# Places365 ResNet50 — scene classification (365 scenes)

Upstream: [CSAILVision/places365](https://github.com/CSAILVision/places365),
`resnet50_places365.pth.tar` — a torchvision ResNet50 trained on
Places365-Standard. Weights released by the dataset's authors under **CC BY**
(attribution); see [Licence](#licence).

| build | input | output | on-board |
|---|---|---|---|
| `places365_resnet50_nashm_224x224_nv12.hbm` | 1×3×224×224 nv12 | logits 1×365 | 1.08 ms BPU; top-1 54.5% / top-5 84.6% (float 54.6% / 85.0%) |

Class names: `categories_places365.txt` (`/o/office 244`), and a per-class
indoor/outdoor flag in `IO_places365.txt` (1 = indoor) — both from the upstream
repo; BCDL's `fetch_models.sh` downloads them next to the model. BCDL decodes
with its ordinary `Classifier`.

## What goes wrong on this model

**1. Preprocess the way it was trained, not the way the detectors are fed.**
The upstream evaluation transform stretches the frame to 256×256 and
centre-crops 224×224 — a whole-scene crop with no padding. The YOLO models next
to it in BCDL are letterboxed with grey bars, and feeding this one the same way
costs accuracy. Measured in float on every fourth validation image (9,125), each
widened to a 4:3 camera aspect first: resize-and-crop **55.0% top-1 / 85.0%
top-5**, letterbox to 224 with pad 114 **51.4% / 81.9%**. A plain stretch to
224×224 is as good as the crop (55.5% / 85.1% on the square originals) — it is
the padding that hurts. `calib.py`, `eval_float.py` and `board_eval.py` all use
the resize-and-crop, and so does BCDL's board test (`preprocess_crop_nv12`).

**2. Normalisation is ImageNet's, applied by the compiler.** The ONNX takes
normalised RGB; `config.yaml` carries the mean and per-channel scale, and
`calib.py` hands `calib_pack.pack()` raw 0–255 pixels so the same numbers
normalise calibration and deployment. Pre-normalising in `calib.py` as well
would compile cleanly into a model calibrated on the wrong distribution.

**3. Top-1 agreement is the wrong acceptance test.** Board and float disagree on
the top-1 class for 8% of validation images while top-1 *accuracy* moves by 0.15
points: those are images whose two best scenes are nearly tied, and 365-way
scene labels are ambiguous by nature (`office` / `office_cubicles` /
`home_office`). Accept on accuracy against the labels, and prefer top-5 — or a
coarser grouping of your own — when acting on the result.

**4. The calibration images must be left out of the evaluation.** Calibration
draws 120 validation images (one per class, seeded) and `calib.py` writes their
names to `calib_ids.txt`; `board_eval.py` skips them, so the board figure is on
the 36,380 images the compiler never saw.

## Running it

```bash
# 0. data: Places365-Standard validation into $P365
#    val_256.tar -> $P365/val_256/, filelist_places365-standard.tar -> $P365/places365_val.txt
#    plus categories_places365.txt and IO_places365.txt from the upstream repo, here

# 1. weights -> ONNX (resnet18 / wideresnet18 also supported for comparison)
python export.py --arch resnet50 --weights resnet50_places365.pth.tar --output places365_resnet50.onnx

# 2. calibration (writes calib_ids.txt beside this README)
python calib.py --config config.yaml --data $P365

# 3. compile
./compile.sh --config config.yaml --gpu <ampere-or-newer>

# 4. float reference over the whole validation set (and a per-image top-5 dump)
python eval_float.py --data $P365 --onnx places365_resnet50.onnx --dump float_top5.json

# 5. on the board (BCDL built)
python board_eval.py --hbm places365_resnet50_nashm_224x224_nv12.hbm \
    --data $P365 --calib-ids calib_ids.txt --out board_top5.json
```

`--gpu` is an **nvidia-smi index** handed to docker, not `CUDA_VISIBLE_DEVICES`
(see [CONVERSION.md](../../CONVERSION.md#traps)).

## Status

**Complete.** Built from this recipe and board-verified on the full held-out
validation set (`expected.json` → `task_metric`). ResNet50 was chosen over
ResNet18 and WideResNet18 on float accuracy (`float_selection`); at about 1 ms on
the BPU there was nothing to trade. The recipe as committed was re-run on the
convert host against the original build: identical ONNX outputs, identical
calibration arrays and calibration list.

## Licence

Code MIT. The upstream README releases the pretrained Places365-CNN weights
under **CC BY** — give credit by linking the paper or the
[Places project page](http://places2.csail.mit.edu). The grant comes from the
dataset's own authors, which closes the usual gap between the weights and their
training data. Two things to know before shipping: the same README says the
copyright of the images belongs to the image owners, and the dataset itself is
now distributed for research through a request form. The evaluation images are
used, not redistributed.
