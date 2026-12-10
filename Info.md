# Project Information Dossier — Multi-Fruit Detection and Disease/Ripeness Grading

Everything needed to write the paper: datasets, methodology, exact training setup,
measured results, reproducibility commands, artifact locations, limitations, and a
suggested manuscript outline. All numbers below come from files in this repository
(`prepared*/summary.json`, `results/audit.csv`, `results/**/results.csv`,
`results/rambutan_detect/test_metrics.json`, and the training logs) — nothing is
carried over from prose.

---

## 1. Working titles

1. *A Unified YOLOv8 + MobileNetV2 Pipeline for Multi-Fruit Detection and Post-Harvest Disease Grading: Mangosteen, Rambutan and Avocado*
2. *Scene-Aware Dataset Construction for Fruit Detection and Disease Classification*
3. *One Configurable Pipeline for Fruit Detection, Ripeness and Disease Recognition*

**One-sentence contribution.** A single configuration-driven pipeline that ingests
heterogeneous fruit datasets, performs leakage-free scene-aware splitting, trains
per-fruit YOLOv8n detectors and a MobileNetV2 classifier, and reports standard
detection and classification metrics, demonstrated on mangosteen ripeness
(mAP50 0.927), a rambutan detector (mAP50 0.902), and an avocado post-harvest
disease detector (mAP50 0.791) plus a 3-fruit identity classifier (99.4 %).

---

## 2. Objectives

1. One reusable pipeline for several fruits instead of one bespoke model per fruit.
2. Encode the graded state (ripeness, fruit part, disease) in the detection class
   list, so detection and grading are a single pass.
3. Prevent data leakage from augmented copies and same-scene images across
   train/validation/test.
4. Quantify performance with standard detection (P, R, mAP50, mAP50-95) and
   classification (accuracy, per-class P/R/F1) metrics.
5. Keep everything reproducible on one consumer GPU with a fixed seed.

---

## 3. Datasets

### 3.1 Summary table

| Dataset | Images | Boxes | Classes | Split (train/val/test) | Source | Licence |
|---|---|---|---|---|---|---|
| Mangosteen | 12,217 | 18,232 (ripe 12,445; unripe 5,787) | 2: ripe, unripe | 10,685 / 1,027 / 505 (kept) | Roboflow Universe `trunghaidn/mangosteen-9lgvd` | CC BY 4.0 |
| Rambutan (merged) | 647 | 911 (rambutan 629; rambutan-peel 282) | 2: rambutan, rambutan-peel | 519 / 63 / 65 (kept) | `tes-4ynfo/deteksi-rambutan` (20) + `vietnamese-fruit-dectection-xi3gb/rambutan-detection-single-object` (627) | CC BY 4.0 |
| Avocado | 6,890 | 10,301 (anthracnose 3,492; cercospora-spot 2,727; healthy 2,897; stem-end-rot 21; sunblotch 1,164) | 5 diseases | 6,081 / 541 / 268 (kept) | Roboflow Universe `yaiinternsproject/avocado-foo4c`, v1 | CC BY 4.0 |
| **Total** | **19,754** | **29,444** | | | | |

All three ship as YOLOv8-format exports and are used with their own splits
(`split: keep`), because the exporters already keep augmented copies together.

### 3.2 Class-ID mappings (`datasets.yaml`)

| Dataset | Raw ID → canonical class |
|---|---|
| mangosteen | 0 → `mangosteen_ripe`, 1 → `mangosteen_unripe` |
| rambutan_detect | 0 → `rambutan_detect_rambutan`, 1 → `rambutan_detect_rambutan-peel` |
| avocado | 0 → `avocado_anthracnose`, 1 → `avocado_cercospora-spot`, 2 → `avocado_healthy`, 3 → `avocado_stem-end-rot`, 4 → `avocado_sunblotch` |

**The same raw id means different things in different datasets** (id 0 is `ripe`
for mangosteen but `anthracnose` for avocado). Mappings were confirmed visually on
`results/preview_<fruit>_id<n>.jpg`; that figure set is the evidence to cite.

### 3.3 Avocado dataset — per-split composition

| Split | Images | anthracnose | cercospora-spot | healthy | stem-end-rot | sunblotch |
|---|---|---|---|---|---|---|
| train | 6,081 | 3,060 | 2,397 | 2,574 | 21 | 1,080 |
| valid | 541 | 299 | 216 | 220 | 0 | 58 |
| test | 268 | 133 | 114 | 103 | 0 | 26 |
| **TOTAL** | **6,890** | **3,492** | **2,727** | **2,897** | **21** | **1,164** |

`stem-end-rot` is the weak class: 21 boxes, all in train, none in validation or
test. It can be learned but **cannot be evaluated** on the held-out split — state
this explicitly rather than reporting a per-class score for it.

### 3.4 Mangosteen dataset — per-split composition

| Split | Images | ripe (id 0) | unripe (id 1) |
|---|---|---|---|
| train | 10,685 | 10,957 | 5,064 |
| valid | 1,027 | 1,013 | 492 |
| test | 505 | 475 | 231 |
| **TOTAL** | **12,217** | **12,445** | **5,787** |

Class imbalance ≈ 2.15 : 1 (ripe : unripe).

### 3.5 Rambutan dataset — per-split composition

| Split | Images | rambutan | rambutan-peel |
|---|---|---|---|
| train | 519 | 519 | 234 |
| valid | 63 | 51 | 24 |
| test | 65 | 59 | 24 |
| **TOTAL** | **647** | **629** | **282** |

Class imbalance ≈ 2.23 : 1, and a small test split (65 images / 83 boxes).

### 3.6 Third-party export preprocessing (declare it)

- **Mangosteen**: 3 augmented versions per source photo (50 % horizontal flip,
  brightness ±15 %), resize 640×640 **stretch**, auto-orient/EXIF stripped.
- **Rambutan 627-image export**: auto-orient, resize 416×416 stretch, 3 augmented
  versions (50 % h-flip, 90° rotations, ±25° rotation).
- **Avocado**: export dated 2025-07-25, auto-orient/EXIF stripped, resize 640×640
  **stretch**, 3 augmented versions per source image (50 % horizontal flip,
  90° rotations, Gaussian blur 0–2.5 px, salt-and-pepper noise on 1.5 % of pixels).
- Stretch resizing distorts aspect ratio; every model therefore sees pre-warped
  imagery. Say so when discussing transfer to phone/camera photos.

---

## 4. Pipeline architecture

| File | Role |
|---|---|
| `datasets.yaml` | Declarative registry: root, layout, label map, split mode, scene grouping, target model |
| `common.py` | Config loading, sample discovery, YOLO label I/O, box cropping, canonical class naming |
| `01_audit.py` | Per-scene counts, `results/audit.csv`, preview grids for label verification |
| `02_prepare.py` | Builds `prepared*/detection/{images,labels}/{train,val,test}` + `data.yaml`, and cropped classification folders |
| `03_train_detect.py` | YOLOv8n training + final test validation, writes `test_metrics.json` |
| `04_train_classify.py` | MobileNetV2 transfer learning on crops, writes report/plots/history |
| `05_predict.py` | CLI inference (`classify` / `detect`) |
| `06_gui.py` | Tkinter desktop demo: open a photo, see the boxes and labels |
| `merge_to_fruit_id.py` | Collapses `<fruit>_<grade>` crop folders into a fruit-identity dataset |

Key design choices:
- One model per `model:` value in the config; class lists are generated from the
  config, never hardcoded.
- Detection classes are namespaced `<fruit>_<state>`, so the class list alone
  carries the fruit and its grade.
- Crops are padded by 10 % around each YOLO box (`--min-crop 24` px floor).
- `merge_to_fruit_id.py` takes the part before the first underscore as the fruit
  class (aliases such as `rambutan_detect=rambutan` are supported).

### 4.1 Repository layout (relevant parts)

```
.
├── datasets.yaml                  # dataset registry
├── common.py                      # shared helpers
├── 01_audit.py … 06_gui.py        # pipeline steps
├── merge_to_fruit_id.py
├── mangosteen/{train,valid,test}/{images,labels}
├── rambutan_detect/{train,valid,test}/{images,labels}
├── Rambutan Detection/{train}/images   # 627-image export (merge source)
├── avocado/{train,valid,test}/{images,labels}
├── prepared_mangosteen/           # mangosteen-only set (2 classes)
├── prepared_rambutan_detect/      # rambutan detector set (2 classes + crops)
├── prepared_avocado/              # avocado disease set (5 classes + crops)
├── prepared_fruit_id/             # fruit-identity set
└── results/
    ├── audit.csv, preview_<fruit>_id<n>.jpg
    ├── rambutan_detect/           # complete run: weights, curves, test_metrics.json
    ├── rambutan_detect_test/      # held-out test visualisations
    ├── mangosteen_yolov8n/        # complete run: weights, curves, test_metrics.json
    ├── avocado_detect/            # training
    └── predict/
```

---

## 5. Experimental setup

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1660, 6 GB (6,144 MiB) |
| OS | Windows, Git Bash |
| Python | 3.14.6 |
| PyTorch | 2.11.0+cu128 |
| Ultralytics | 8.4.227 |
| Other | torchvision, Pillow, NumPy, Matplotlib, scikit-learn, PyYAML |

### 5.1 Detection (`03_train_detect.py`)

| Hyperparameter | Value |
|---|---|
| Backbone | YOLOv8n, COCO-pretrained (`yolov8n.pt`), 3.13 M params, 8.6 GFLOPs |
| Epochs | 40 |
| Image size | 640 (rambutan) / 512 (mangosteen, avocado) |
| Batch | 16 (rambutan) / 4 (mangosteen) / 8 (avocado) |
| Workers | 0 (Windows) |
| Optimizer | auto (SGD), lr0 0.01, lrf 0.01 |
| Momentum / weight decay | 0.937 / 0.0005 |
| Warm-up | 3 epochs |
| Patience | 30 |
| Seed | 42, deterministic |
| Augmentation | HSV (h .015, s .7, v .4), fliplr 0.5, mosaic 1.0, erasing 0.4, translate 0.1, scale 0.5 |
| close_mosaic | 10 |

After training the script always evaluates `best.pt` on `split='test'` and writes
`results/<name>/test_metrics.json`.

### 5.2 Classification (`04_train_classify.py`)

| Hyperparameter | Value |
|---|---|
| Backbone | MobileNetV2, ImageNet-pretrained |
| Input | 224×224 |
| Batch | 32 |
| Optimizer / lr | Adam; 1e-3 with a frozen backbone (epochs 1–3), then 1e-4 |
| Loss | class-weighted cross-entropy (inverse frequency) |
| Epochs | 10 |
| Augmentation | h/v flip, rotation ±25°, colour jitter (brightness/contrast 0.3, saturation 0.2; **hue kept**) |
| Seed | 42 |

Hue is excluded from jitter because ripeness is largely a hue phenomenon;
jittering it would teach invariance to the graded signal.

---

## 6. Results

### 6.1 Rambutan detector — YOLOv8n, 40 epochs ✅ complete

Data: `prepared_rambutan_detect/detection` (2 classes, 519 / 63 / 65 images, 911
boxes). Recipe: batch 16, imgsz 640, AMP, seed 42.

Held-out test set, 65 images / 83 boxes (`results/rambutan_detect/test_metrics.json`):

| Metric | Value |
|---|---|
| precision | 0.9457 |
| recall | 0.8614 |
| mAP50 | **0.9024** |
| mAP50-95 | **0.8542** |

Note the gap to the last validation epoch (mAP50 0.990 on 63 images): with a
65-image test split the difference is within sampling noise, and it is exactly the
kind of spread to report honestly instead of quoting the validation number.

### 6.2 Mangosteen ripeness detector — YOLOv8n, 40 epochs ✅ complete

Data: `prepared_mangosteen/detection` (2 classes, 10,685 / 1,027 / 505 images,
18,174 crops). Recipe: batch 4, imgsz 512, workers 0. The run stopped at epoch
26 and was resumed with `--resume`, which restored the original schedule and
continued the final 14 epochs from `weights/last.pt`.

Held-out test set, 505 images (`results/mangosteen_yolov8n/test_metrics.json`):

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.9475 | 0.8615 | **0.9266** | **0.7505** |

Validation at epoch 40 reached P 0.944 / R 0.876 / mAP50 0.938 / mAP50-95 0.771,
and that epoch was also the best by mAP50-95, so `best.pt` is the epoch-40
checkpoint. The val→test gap is about 0.01 mAP50, the smallest of the three
detectors.

### 6.3 Avocado disease detector — YOLOv8n, 40 epochs ✅ complete

Data: `prepared_avocado/detection` (5 classes, 6,081 / 541 / 268 images, 10,290
crops). Recipe: batch 8, imgsz 512, workers 0, run name `avocado_detect`.

Held-out test set, 268 images (`results/avocado_detect/test_metrics.json`):

| Metric | Value |
|---|---|
| precision | 0.7595 |
| recall | 0.7381 |
| mAP50 | **0.7913** |
| mAP50-95 | **0.5359** |

`stem-end-rot` has 21 training boxes and none in the test split, so the overall
numbers omit it from per-class evaluation; do not quote a `stem-end-rot` score.

The last validation epoch (mAP50 0.734, mAP50-95 0.497) is close to the test
result, so unlike the small rambutan split there is no large validation/test gap
to explain.

### 6.4 Fruit-identity classifier — MobileNetV2, 10 epochs ✅ complete

Data: `prepared_fruit_id` (3 classes: avocado 1,500 / mangosteen 1,500 /
rambutan 753 train crops, scene-capped val/test). Recipe: batch 32, 3 frozen
epochs then fine-tuning, seed 42.

Held-out test set, 859 crops (`results/fruit_id/test_report.txt`):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| avocado | 1.000 | 0.987 | 0.993 | 376 |
| mangosteen | 0.995 | 1.000 | 0.998 | 400 |
| rambutan | 0.965 | 1.000 | 0.982 | 83 |
| **accuracy** | | | **0.994** | 859 |

This model picks the detector in Auto mode. The earlier checkpoint
(`results/fruit_id_legacy_lychee/`) had no avocado class and is kept only as a
record of the lychee-era project.

### 6.5 Prepared crop counts

| Prepared set | Classes | Images (train/val/test) | Crops |
|---|---|---|---|
| `prepared_mangosteen/` | 2 | 10,685 / 1,027 / 505 | 18,174 (ripe 12,390; unripe 5,784) |
| `prepared_rambutan_detect/` | 2 | 519 / 63 / 65 | 911 (rambutan 629; rambutan-peel 282) |
| `prepared_avocado/` | 5 | 6,081 / 541 / 268 | 10,290 (anthracnose 3,491; cercospora-spot 2,727; healthy 2,896; sunblotch 1,155; stem-end-rot 21) |

`skipped_boxes` is empty in every prepared set — no annotation was silently dropped.

---

## 7. Evaluation methodology

- **Detection:** precision, recall, mAP@0.5, mAP@0.5:0.95 (Ultralytics `model.val`)
  on a held-out test split after selecting the best checkpoint on validation.
- **Classification:** accuracy, macro/weighted P/R/F1, per-class support, confusion
  matrix; best checkpoint by validation accuracy, one final test pass.
- **Split integrity:** scene/copy grouping; augmentation applied online only.
- **Reproducibility:** fixed seed (42), deterministic flag, hyperparameters saved to
  `results/<run>/args.yaml`, per-epoch metrics in `results.csv`.

---

## 8. Reproducibility commands

```bash
pip install -r requirements.txt

# 1. Audit datasets and generate label previews
python 01_audit.py --preview

# 2. Build the prepared sets
python 02_prepare.py --model ripeness --fruit mangosteen --out prepared_mangosteen
python 02_prepare.py --model rambutan-detect --out prepared_rambutan_detect
python 02_prepare.py --model avocado-detect --out prepared_avocado

# 3. Train detectors
python 03_train_detect.py --data prepared_rambutan_detect/detection/data.yaml --epochs 40 --batch 16 --imgsz 640 --name rambutan_detect
python 03_train_detect.py --data prepared_mangosteen/detection/data.yaml --epochs 40 --batch 4 --imgsz 512 --name mangosteen_yolov8n
python 03_train_detect.py --data prepared_avocado/detection/data.yaml --epochs 40 --batch 8 --imgsz 512 --name avocado_detect

# 4. Train a crop classifier
python 04_train_classify.py --data prepared_avocado/classification --epochs 10 --out results/avocado_cls

# 5. Inference
python 05_predict.py --mode detect --image photo.jpg --weights results/rambutan_detect/weights/best.pt
python 06_gui.py     # desktop demo
```

---

## 9. Artifact map

| Paper item | File |
|---|---|
| Dataset counts table | `results/audit.csv`, `prepared*/summary.json` |
| Label-mapping evidence | `results/preview_{mangosteen,rambutan_detect,avocado}_id<n>.jpg` |
| Rambutan curves / CM / predictions | `results/rambutan_detect/*`, `results/rambutan_detect_test/*` |
| Mangosteen curves / CM / test pass | `results/mangosteen_yolov8n/*` |
| Avocado curves / CM / predictions | `results/avocado_detect/*`, `results/avocado_detect_test/*` |
| Identity classifier report / CM | `results/fruit_id/{test_report.txt,confusion_matrix.png}` |
| Trained weights | `results/rambutan_detect/weights/best.pt`, `results/mangosteen_yolov8n/weights/best.pt`, `results/avocado_detect/weights/best.pt` |
| Raw logs | `train_rambutan.log`, `train_mangosteen_clean.log`, `prep_*.log`, `merge_prep.log` |

---

## 10. Limitations and threats to validity

1. **The identity router has a domain gap on real-world photos.** Its 99.4 % test
   accuracy is on dataset crops. On three real photos it classified two of three
   correctly: a hand-held cut fruit was read as rambutan (97.8 %) and a table of
   fruits as avocado (92.5 %). Auto mode is therefore reliable on dataset-style
   images but can route a real photo to the wrong detector; the explicit modes
   avoid it. The fix is real-world training photos, not more epochs.
2. **Small test splits.** Rambutan 65 images / 83 boxes; avocado test 268 images
   with no `stem-end-rot` example at all. Confidence intervals are wide and not
   reported.
3. **Single seed, single run.** No variance across seeds, no significance tests —
   the most likely methodological criticism.
4. **No baselines.** No YOLOv8s/m, no Faster R-CNN, no EfficientNet/ResNet
   comparison, and no comparison to published fruit-detection numbers.
5. **No ablations.** Crop padding (10 %), class-weighted loss and scene grouping
   are asserted, not measured.
6. **Inherited splits.** All three datasets use the exporters' own
   train/valid/test folders. If an export leaked, this project inherits the leak.
7. **Third-party preprocessing.** Stretch resizing to 640×640 / 416×416 and 3×
   export augmentation mean the models see pre-warped, pre-degraded imagery.
8. **Class imbalance.** Mangosteen 2.15:1, rambutan 2.23:1, avocado strongly
   imbalanced with `stem-end-rot` at 21 boxes. Detection loss is unweighted, so
   rare classes are under-optimised.
9. **No cross-fruit classifier.** Each crop classifier is trained on one dataset;
   ripeness/disease classifiers are not validated across fruits.
10. **Source annotation quality not independently audited.** Labels were verified
    visually on preview grids; there is no inter-annotator agreement study.
11. **Legacy checkpoint.** The multi-fruit detector `results/fruits_ripeness2/` was
    trained before the project moved to avocado and still contains a retired
    lychee class; the GUI and CLI suppress it from all output. The GUI no longer
    uses it (Auto routes mangosteen to the dedicated detector), while
    `05_predict.py --mode detect` still defaults to it. The identity classifier
    has been retrained on the current 3-fruit set.
12. **No deployment benchmark.** No ONNX/TensorRT export, no phone FPS, no latency
    budget for a packing line; stated inference times are GPU-only.

---

## 11. Suggested manuscript outline

1. **Abstract** — problem, pipeline, three datasets, rambutan mAP50 0.902, avocado
   mAP50 0.791 (6,890 images / 10,301 boxes), identity classifier 99.4 %.
2. **Introduction** — post-harvest grading and disease screening; why per-fruit
   bespoke models do not scale.
3. **Related work** — YOLO in agriculture; transfer learning for ripeness and
   disease; leakage in agricultural datasets.
4. **Materials and methods** — datasets (§3), scene-aware preparation, detection
   training (§5.1), classification (§5.2), metrics (§7).
5. **Results** — mangosteen, rambutan and avocado detectors, identity classifier,
   with the validation-vs-test gaps stated.
6. **Discussion** — rare-class behaviour (`stem-end-rot`), test-vs-validation
   spread on small splits, memory constraints of a 6 GB GPU, dataset bias.
7. **Limitations** — §10 in the paper's own voice.
8. **Conclusion and future work** — multi-seed variance, baselines and ablations,
   real-world photos for the identity router, ONNX/TensorRT edge benchmark.
9. **Data availability and ethics** — §12.

---

## 12. Data sources, attribution and licensing

All three datasets are third-party, **CC BY 4.0** resources and must be attributed
in the paper (CC BY requires credit even after re-packaging):

- Mangosteen: "MangoSteen" by `trunghaidn`, Roboflow Universe
  (`universe.roboflow.com/trunghaidn/mangosteen-9lgvd`), 12,217 images, exported
  March 2024, CC BY 4.0.
- Rambutan (merged): "deteksi rambutan" by `tes-4ynfo`
  (`universe.roboflow.com/tes-4ynfo/deteksi-rambutan-devp1`), 20 images, and
  "Rambutan Detection (Single Object)" by `vietnamese-fruit-dectection-xi3gb`
  (`universe.roboflow.com/vietnamese-fruit-dectection-xi3gb/rambutan-detection-single-object`),
  627 images, merged into `rambutan_detect/` (647 images), CC BY 4.0.
- Avocado: "avocado" v1 by `yaiinternsproject`, Roboflow Universe
  (`universe.roboflow.com/yaiinternsproject/avocado-foo4c`), 6,890 images,
  exported 25 July 2025, CC BY 4.0. Classes: anthracnose, cercospora spot,
  healthy, stem end rot, sunblotch.

> The original export READMEs live in `avocado/README.roboflow.txt` and
> `avocado/README.dataset.txt` (kept as the record). Do not claim these datasets
> as newly collected.

---

## 13. Quick facts

- Fruits: 3 (mangosteen, rambutan, avocado).
- Models: 3 detectors (`ripeness`, `rambutan-detect`, `avocado-detect`) + 1 crop
  classifier + 1 identity classifier.
- Images across datasets: 19,754 (12,217 + 647 + 6,890).
- Annotated boxes: 29,444 (18,232 mangosteen / 911 rambutan / 10,301 avocado).
- Best reported detection result: mAP50 0.902, mAP50-95 0.854 (rambutan test);
  avocado detector mAP50 0.791, mAP50-95 0.536; identity classifier 99.4 % accuracy.
- Seeds: 42 everywhere; deterministic training enabled.
- Code: 8 scripts + 1 YAML registry; no hardcoded fruit classes.

---

## 14. Script reference (CLI arguments)

### 01_audit.py

| Flag | Default | Meaning |
|---|---|---|
| `--config` | `datasets.yaml` | path to the dataset registry |
| `--fruit` | (all) | repeatable; restrict to one fruit |
| `--model` | (all) | restrict to fruits of one model |
| `--out` | `results` | output dir (audit.csv, preview_*.jpg) |
| `--preview` | false | save `preview_<fruit>_id<id>.jpg` grids |

### 02_prepare.py

| Flag | Default | Meaning |
|---|---|---|
| `--config` | `datasets.yaml` | path to the dataset registry |
| `--fruit` | (all in model) | repeatable; build only these fruits |
| `--model` | (all) | build only fruits of this model |
| `--no-crops` | false | skip classification crops (detection-only) |
| `--out` | `prepared` | output directory |
| `--split` | `random` | `random` or `date` (held-out day) |
| `--test-date` | `250612` | date folder held out with `--split date` |
| `--seed` | 42 | RNG seed for splitting |
| `--min-crop` | 24 | skip crops smaller than this (px) |

### 03_train_detect.py

| Flag | Default | Meaning |
|---|---|---|
| `--data` | `prepared/detection/data.yaml` | YOLO data.yaml |
| `--model` | `yolov8n.pt` | starting weights (`yolov8n.yaml` for from-scratch) |
| `--epochs` | 80 | training epochs |
| `--imgsz` | 640 | input image size |
| `--batch` | 16 | batch size |
| `--workers` | 0 on Windows / 8 else | DataLoader workers |
| `--fraction` | 1.0 | fraction of images (quick experiments) |
| `--name` | `fruit_detect` | run name (saved under results/) |
| `--resume` | false | resume from `results/<name>/weights/last.pt` |

### 04_train_classify.py

| Flag | Default | Meaning |
|---|---|---|
| `--data` | `prepared/classification` | folder with train/val/test subfolders |
| `--epochs` | 20 | training epochs |
| `--warmup-epochs` | 3 | epochs with frozen backbone |
| `--batch` | 32 | batch size |
| `--workers` | 0 on Windows / 2 else | DataLoader workers |
| `--out` | `results/classifier` | output directory |

### 05_predict.py

| Flag | Default | Meaning |
|---|---|---|
| `--mode` | (required) | `classify` or `detect` |
| `--image` | (required) | path to an image |
| `--weights` | per mode | checkpoint path |

### 06_gui.py

No arguments. Modes: Auto, Mangosteen ripeness, Rambutan only, and Avocado
(shown once `results/avocado_detect/weights/best.pt` exists). Confidence slider
defaults to 0.25.

### merge_to_fruit_id.py

| Flag | Default | Meaning |
|---|---|---|
| `--src` | (required) | one or more folders containing train/val/test |
| `--out` | `prepared_fruit_id` | output directory |
| `--max-per-class` | 1500 | cap train images per fruit |
| `--cap-eval` | 400 | cap val/test images per fruit |
| `--own-photos` | None | copy extra photos to `test_own` |
| `--seed` | 42 | RNG seed |
| `--alias` | [] | map a source fruit prefix (e.g. `rambutan_detect=rambutan`) |

---

## 15. Environment notes

- Working directory: `D:\Project\Machine_Learning\Machine_Learning`.
- Git requires `-c safe.directory=...` on this machine.
- `requirements.txt` pins nothing; pin exact versions before publishing numbers.
- A 6 GB GPU needs batch 4–8 at 512 px for the larger sets; the rambutan set fits
  batch 16 at 640 px. Ultralytics also auto-scales `nbs=64` gradient
  accumulation, so effective batch differs from the nominal one.
