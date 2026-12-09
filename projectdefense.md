# Project Defense Dossier — Multi-Fruit Detection & Ripeness Grading

**Project:** Configurable YOLOv8 + MobileNetV2 pipeline for lychee, mangosteen and rambutan
**Repository:** `Machine_Learning` (branch `master`, 2 commits: `f01c803` initial, `16fec78` 12/06/26)
**Document purpose:** Everything needed to write, defend and publish. Numbers below were read from the
actual artifact files in this checkout on **9 December 2026**, not copied from prose.

> ⚠️ **Read this first.** `Info.md`, `README.md` and `TRAINING.md` are slightly stale. Where they
> disagree with `results/**/test_metrics.json`, `prepared*/summary.json`, `results/**/results.csv`
> and the training logs, **this document is correct** and the discrepancy is listed in
> [§12 Verification notes](#12-verification-notes--documentation-discrepancies).

---

## 1. One-paragraph abstract (defense version)

Manual post-harvest grading of tropical fruit is slow, subjective and inconsistent. This project
builds a **single configuration-driven pipeline** that ingests heterogeneous fruit datasets, performs
**scene-aware, leakage-free splitting**, crops every annotated fruit, trains **multi-class YOLOv8n
detectors** and **MobileNetV2 transfer-learning classifiers**, and reports standard detection and
classification metrics. It is demonstrated on three fruits — **lychee, mangosteen and rambutan** —
with four completed models: a 3-class lychee ripeness detector (**mAP50 0.9115**, mAP50-95 0.7620), a
5-class lychee + mangosteen detector (**mAP50 0.8838**), a 2-class rambutan detector (**mAP50 0.9024**,
mAP50-95 0.8542), a 3-class lychee ripeness classifier (**85.3 % accuracy**, macro F1 0.859) and a
3-class fruit-identity classifier (**100 % on 883 test crops**). The core engineering claim is
**reuse**: adding a fruit means editing a YAML entry, not writing a new model.

**One-sentence contribution.** A reusable, declarative pipeline that turns *any* YOLO-format fruit
dataset into a leakage-free, multi-fruit detection-and-grading training problem, and that achieves
mAP50 0.88–0.91 for detection and 85.3 % for three-level ripeness classification without
per-fruit code.

---

## 2. Problem statement and research objectives

**Domain problem.** Lychee, mangosteen and rambutan are non-climacteric/high-value tropical fruits
whose market value depends on ripeness grade at harvest and packing. Visual grading is manual,
fatiguing and grader-dependent.

**Technical problem.** Published fruit-vision work is usually one model per fruit, one class list per
script, with dataset splits that mix augmented copies of the same photo across train and test —
which inflates reported accuracy.

**Objectives**

1. One reusable pipeline for several fruits instead of one bespoke model per fruit.
2. Detect fruit **and** grade ripeness in a single forward pass, by encoding ripeness in the
   detection class list (`lychee_unripe`, `lychee_semi-ripe`, `lychee_ripe`, …).
3. Prevent **data leakage** from augmented copies and same-scene photographs across
   train/validation/test.
4. Quantify performance with standard detection (P, R, mAP50, mAP50-95) and classification
   (accuracy, per-class P/R/F1, confusion matrix) metrics on held-out test splits.
5. Keep the whole thing reproducible on consumer hardware (one 6 GB GPU, fixed seed).

**Research questions the defense should answer**

- RQ1: Can one class namespace and one pipeline serve multiple fruits without per-fruit code?
- RQ2: How well does YOLOv8n detect and simultaneously grade ripeness in field imagery?
- RQ3: Does crop-based classification beat the detector's implicit grading, and where does it fail?
- RQ4: How much do scene-aware splits and no on-disk augmentation change the honesty of the numbers?

---

## 3. System architecture

### 3.1 Scripts (7 Python files + 1 YAML registry)

| File | Role | Key behaviour |
|---|---|---|
| `datasets.yaml` | Declarative dataset registry | root, layout, label map, split mode, scene grouping, target model — no fruit is hardcoded |
| `common.py` | Shared library | config validation, sample discovery, YOLO label I/O, padded box cropping, canonical class naming, scene keys |
| `01_audit.py` | Dataset audit | per-scene image/box counts, `results/audit.csv`, `preview_<fruit>_id<n>.jpg` label-verification grids |
| `02_prepare.py` | Dataset builder | writes `detection/{images,labels}/{train,val,test}` + `data.yaml`, plus `classification/{split}/<class>/*.jpg`, plus `summary.json` |
| `03_train_detect.py` | YOLOv8n training | trains, then runs `best.val(split='test')` and writes `test_metrics.json` |
| `04_train_classify.py` | MobileNetV2 training | frozen-backbone warm-up, then fine-tune; writes `test_report.txt`, `history.json`, plots, `best.pt` |
| `05_predict.py` | Inference demo | `--mode classify` (top-k softmax) or `--mode detect` (annotated image) |
| `merge_to_fruit_id.py` | Identity-set builder | collapses `<fruit>_<grade>` folders into `<fruit>`, with per-class caps and alias support |

### 3.2 Data flow

```
raw datasets ──► 01_audit.py ──► audit.csv + preview grids (verify id→class mapping)
                     │
                     ▼
              datasets.yaml (id→label, split mode, group)
                     │
                     ▼
              02_prepare.py ──► detection/ (YOLO) + classification/ (crops) + summary.json
                     │
        ┌────────────┴─────────────┐
        ▼                          ▼
03_train_detect.py         04_train_classify.py
(YOLOv8n, mAP)             (MobileNetV2, acc/F1)
        │                          │
        └────────────┬─────────────┘
                     ▼
              05_predict.py (classify | detect)
```

### 3.3 Design decisions worth defending

**a. Declarative configuration over code duplication.** `common.py::class_names` generates the class
list from the registry; `label_map` maps each dataset's own class ids to canonical
`<fruit>_<grade>` names. Consequence: a 5-class model (lychee + mangosteen) and a 3-class model
(lychee only) come from the *same* code and differ only in which fruits are selected (`--fruit`).

**b. Namespaced classes instead of many heads.** One detector outputs `lychee_ripe` and
`mangosteen_unripe` side by side. Detection and grading are therefore one task, not two chained
models, which avoids cascading errors and halves inference cost.

**c. Scene-aware splitting.** `02_prepare.py::split_samples` splits by **scene key**, not by image:
`group: none` (image stem — groups `_01`, `_02` augmented copies of one photo), `folder`, or `date`.
All copies/scenes go entirely into one split. This is the methodological contribution that most
directly distinguishes the work from naive `train_test_split` on image files.

**d. Online augmentation only.** No augmented JPEGs are ever written to disk; Ultralytics and
torchvision apply flips/HSV/rotation/mosaic during training. This removes the most common source of
near-duplicate leakage in agricultural datasets.

**e. Padding for crops.** Crops use a 10 % box-relative pad (`common.py::crop_box`, `pad=0.10`) so
classifiers see fruit boundary context (colour change at the calyx/skin edge) rather than a tight
inner patch. Crops smaller than `--min-crop 24` px are dropped.

**f. Determinism.** Seed 42 in the splitter, in Ultralytics (`seed=42`, `deterministic=True`), and in
torch/NumPy. All hyperparameters are persisted by Ultralytics to `results/<run>/args.yaml`.

### 3.4 Configuration schema (`datasets.yaml`)

| Field | Values | Meaning |
|---|---|---|
| `root` | path | dataset folder, relative to the YAML or absolute |
| `layout` | `lychee_raw` \| `yolo` | `lychee_raw` = `<date>/detection/raw/full/{images,labels}`; `yolo` = any folder named `images` with sibling `labels` |
| `labels` | `{raw_id: name}` | dataset-specific class id → ripeness/disease/part name |
| `split` | `auto` \| `keep` | re-split by scene, or trust the dataset's own train/valid/test |
| `group` | `none` \| `folder` \| `date` | what counts as one scene when splitting |
| `model` | `ripeness` \| `rambutan-detect` | which trained model this fruit belongs to |

Current registry contents:

| Fruit | Root | Layout | Label map | Split | Group | Model |
|---|---|---|---|---|---|---|
| lychee | `.` | `lychee_raw` | `0: unripe, 1: semi-ripe, 2: ripe` | `auto` | `none` | `ripeness` |
| mangosteen | `mangosteen` | `yolo` | `0: ripe, 1: unripe` | `keep` | `none` | `ripeness` |
| rambutan_detect | `rambutan_detect` | `yolo` | `0: rambutan, 1: rambutan-peel` | `keep` | `none` | `rambutan-detect` |

---

## 4. Datasets

### 4.1 Master table

| Dataset | Images | Annotated boxes | Classes | Split (train/val/test) | Source | Licence |
|---|---|---|---|---|---|---|
| Lychee (in-field RGB-D) | 605 | 14,303 | 3: unripe / semi-ripe / ripe | 485 / 60 / 60 | Public RGB-D lychee dataset, Zhang et al. (2025) — insert exact citation | See source |
| Mangosteen | 12,217 | 18,232 (ripe 12,445; unripe 5,787) | 2: ripe / unripe | 10,685 / 1,027 / 505 (inherited) | Roboflow Universe `trunghaidn/mangosteen-9lgvd` | CC BY 4.0 |
| Rambutan (merged) | 647 | 911 (rambutan 629; peel 282) | 2: rambutan / rambutan-peel | 519 / 63 / 65 (inherited) | `tes-4ynfo/deteksi-rambutan` (20) + `vietnamese-fruit-dectection-xi3gb/rambutan-detection-single-object` (627) | CC BY 4.0 |
| **Total** | **13,469** | **33,446** | | | | |

Raw image counts verified on disk: `mangosteen` 12,217 images / 12,217 labels; `rambutan_detect` 647
images / 649 label files; `Rambutan Detection` 627 images; lychee 203 + 36 + 166 + 200 = 605 images
and 605 labels.

### 4.2 Lychee dataset — per-date composition

Raw layout: `<date>/detection/raw/full/{images,labels}`. Filenames follow
`group<N>_img<M>_sim-<value>_<date>_rgb_<id>.jpg`; copies of the same scene share the `groupN` prefix,
which is what the splitter groups on.

| Date folder | Images | unripe (id 0) | semi-ripe (id 1) | ripe (id 2) | Total boxes |
|---|---|---|---|---|---|
| 250605 | 203 | 1,920 | 527 | 838 | 3,285 |
| 250610_table | 36 | 6 | 125 | 221 | 352 |
| 250611_rain | 166 | 144 | 2,282 | 3,631 | 6,057 |
| 250612 | 200 | 2,439 | 1,117 | 1,053 | 4,609 |
| **TOTAL** | **605** | **4,509** | **4,051** | **5,743** | **14,303** |

Conditions vary by day — the `250611_rain` folder is wet/overcast imagery, `250610_table` is
table-top imaging — which is a legitimate discussion point about domain shift (see §11).

### 4.3 Mangosteen dataset — per-split composition

| Split | Images | ripe (id 0) | unripe (id 1) |
|---|---|---|---|
| train | 10,685 | 10,957 | 5,064 |
| valid | 1,027 | 1,013 | 492 |
| test | 505 | 475 | 231 |
| **TOTAL** | **12,217** | **12,445** | **5,787** |

Class imbalance ≈ 2.15 : 1 (ripe : unripe).

### 4.4 Rambutan dataset — per-split composition

| Split | Images | rambutan | rambutan-peel |
|---|---|---|---|
| train | 519 | 519 | 234 |
| valid | 63 | 51 | 24 |
| test | 65 | 59 | 24 |
| **TOTAL** | **647** | **629** | **282** |

Class imbalance ≈ 2.23 : 1, and a small test split (65 images / 83 boxes) — report as a limitation.

### 4.5 Class-ID mappings (must appear in the paper)

| Dataset | Raw id | Canonical class |
|---|---|---|
| lychee | 0 / 1 / 2 | `lychee_unripe` / `lychee_semi-ripe` / `lychee_ripe` |
| mangosteen | 0 / 1 | `mangosteen_ripe` / `mangosteen_unripe` |
| rambutan_detect | 0 / 1 | `rambutan_detect_rambutan` / `rambutan_detect_rambutan-peel` |

**The same raw id means different things in different datasets** (id 0 is `unripe` for lychee but
`ripe` for mangosteen). Mappings were confirmed visually on `results/preview_<fruit>_id<n>.jpg`, and
this figure set is the evidence to cite in the paper.

### 4.6 Third-party export preprocessing (declare it)

- **Mangosteen** (12,217 images): 3 augmented versions per source photo (50 % horizontal flip,
  brightness ±15 %), resized to 640×640 **stretch**, auto-orient/EXIF stripped.
- **Rambutan 627-image export**: auto-orient, resized to 416×416 stretch, 3 augmented versions
  (50 % h-flip, 90° rotations, ±25° rotation).
- **Lychee**: released with a split that mixed augmented copies; this project rebuilds the split from
  originals and applies augmentation online only.
- Original export READMEs were removed from the dataset folders; the attribution in §10 is the
  record to cite. **Do not claim mangosteen/rambutan as newly collected data.**

### 4.7 Prepared datasets (generated, from `prepared*/summary.json`)

| Prepared set | Model | Classes | Images (train/val/test) | Crops |
|---|---|---|---|---|
| `prepared/` | ripeness (multi-fruit) | 5 | lychee 485/60/60 + mangosteen 10,685/1,027/505 = 11,170/1,087/565 | **32,378** |
| `prepared_lychee/` | ripeness (lychee only) | 3 | 485/60/60 | **14,204** |
| `prepared_mangosteen/` | ripeness (mangosteen only) | 2 | 10,685/1,027/505 | **18,174** |
| `prepared_rambutan_detect/` | rambutan-detect | 2 | 519/63/65 | **911** |
| `prepared_fruit_id/` | identity | 3 | 3,753/875/883 | 5,511 |

Multi-fruit crop distribution (train): lychee_ripe 4,408 · lychee_unripe 3,561 · lychee_semi-ripe
3,073 · mangosteen_ripe 10,907 · mangosteen_unripe 5,061. Crop totals across splits: lychee_ripe 5,703
· lychee_unripe 4,466 · lychee_semi-ripe 4,035 · mangosteen_ripe 12,390 · mangosteen_unripe 5,784.
`skipped_boxes` is empty in every prepared set — no annotation was silently dropped.

Fruit-identity splits: train 1,500 lychee / 1,500 mangosteen / 753 rambutan; val 400/400/75; test
400/400/83 (`--max-per-class 1500 --cap-eval 400`).

---

## 5. Methodology detail

### 5.1 Leakage control (the methodological contribution)

1. **Scene grouping.** `group: none` groups by image stem (catches `_01`/`_02` augmented copies);
   `group: folder` groups by the folder holding `images/`; `group: date` groups by the nearest
   `<date>` folder. Whole groups are assigned to one split.
2. **No on-disk augmentation.** Only originals are copied into `prepared*/detection/images/`.
3. **Inherited splits where they are already leak-free.** Mangosteen and rambutan use `split: keep`
   because their exports are already grouped by scene/copy.
4. **Ratio and seed.** Random split with `test_frac = 0.1`, `val_frac = 0.1`, `seed = 42`.
5. **Stricter alternative, not used for reported results.** `--split date --test-date 250612` holds
   out a whole capture day — the honest temporal-generalisation test. Listing this as future work
   (or running it) is the strongest possible answer to a "did you test domain shift?" question.

### 5.2 Detection training (`03_train_detect.py`)

| Hyperparameter | Value (as recorded in `args.yaml`) |
|---|---|
| Architecture | YOLOv8n, COCO-pretrained `yolov8n.pt` |
| Params / FLOPs | 3,133,193 parameters (3,133,679 fused), 73 layers, 8.6 GFLOPs |
| Epochs | 80 (lychee), 40 (multi-fruit, rambutan, mangosteen) |
| Image size | 640 (512 for 6 GB-GPU multi-fruit/mangosteen runs) |
| Batch size | 16 (4 for multi-fruit/mangosteen) |
| Workers | 0 (Windows) |
| Optimizer | auto → SGD; `lr0 0.01`, `lrf 0.01` |
| Momentum / weight decay | 0.937 / 0.0005 |
| Warm-up | 3 epochs |
| Patience | 30 |
| Seed / determinism | 42 / deterministic |
| Augmentation | mosaic 1.0, HSV (h .015, s .7, v .4), h-flip 0.5, erasing 0.4, translate 0.1, scale 0.5 |
| close_mosaic | 10 |
| AMP | requested `amp: true`; the batch-4/512 runs are memory-bound and Ultralytics may auto-disable it |

After training, the script always evaluates `best.pt` once on `split='test'`, saving plots to
`results/<name>_test/` and metrics to `results/<name>/test_metrics.json`.

### 5.3 Classification training (`04_train_classify.py`)

| Hyperparameter | Value |
|---|---|
| Architecture | MobileNetV2, ImageNet-pretrained (`IMAGENET1K_V1`) |
| Input | 224×224, ImageNet mean/std normalisation |
| Batch | 32 |
| Optimiser | Adam, lr 1e-3 with backbone **frozen** (epochs 1–3), lr 1e-4 fine-tune |
| Loss | class-weighted cross-entropy, weights = inverse frequency |
| Epochs | 10 |
| Augmentation | h-flip, v-flip, rotation ±25°, colour jitter (brightness/contrast 0.3, saturation 0.2, **hue kept** — colour encodes ripeness) |
| Checkpointing | best validation accuracy; one final test pass |
| Seeds | torch/NumPy 42 |

**Why hue is excluded from jitter** is a good defense answer: ripeness is largely a hue phenomenon,
so jittering hue would teach the model invariance to the very signal being graded.

### 5.4 Evaluation methodology

- **Detection:** precision, recall, mAP@0.5, mAP@0.5:0.95 (Ultralytics `model.val`) on a held-out
  test split, after selecting the best checkpoint on validation.
- **Classification:** accuracy, per-class and macro/weighted precision, recall, F1, support, and a
  confusion matrix; best checkpoint by validation accuracy, single final test evaluation.
- **Integrity:** scene/copy grouping, online-only augmentation, no test data in training.
- **Reproducibility:** fixed seeds, deterministic flag, saved `args.yaml`, saved `results.csv`.

---

## 6. Results (final, from artifact files)

### 6.1 Lychee ripeness detector — YOLOv8n, 80 epochs ✅ complete

Data: `prepared_lychee/detection` (485/60/60 images, 14,303 boxes). Recipe: batch 16, imgsz 640,
AMP, seed 42, patience 30. Runtime: **1,659 s (≈27.6 min)** on a GTX 1660.

**Held-out test set — 60 images, 1,614 instances** (`results/lychee_yolov8n/test_metrics.json` and
`train_lychee_clean.log`):

| Class | Images | Instances | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| **all** | 60 | 1,614 | **0.857** | **0.825** | **0.911** | **0.762** |
| lychee_unripe | 33 | 442 | 0.835 | 0.862 | 0.905 | 0.736 |
| lychee_semi-ripe | 40 | 550 | 0.847 | 0.756 | 0.889 | 0.750 |
| lychee_ripe | 34 | 622 | 0.890 | 0.857 | **0.940** | **0.800** |

Exact JSON values: precision 0.8572, recall 0.8251, mAP50 0.9115, mAP50-95 0.7620.

Inference speed: **1.1 ms preprocess, 7.0 ms inference, 2.8 ms postprocess per image** (GTX 1660).
A prior run on an RTX 3050 Laptop reported 0.817 / 0.856 / 0.909 / 0.757 — retained as a
cross-hardware comparison; differences are within run-to-run variance.

**Interpretation:** ripe is the easiest class (mAP50 0.940), semi-ripe the hardest (lowest recall
0.756) — exactly the ordinal-ambiguity story you want in the discussion: semi-ripe sits between two
neighbouring classes visually.

### 6.2 Multi-fruit ripeness detector — YOLOv8n, 40 epochs ✅ complete

Data: `prepared/detection` (5 classes; 11,170 / 1,087 / 565 images). Low-memory recipe: **batch 4,
imgsz 512**, workers 0. Runtime **15,172 s (≈4.2 h)**. Run name `fruits_ripeness2` (the first attempt
`fruits_ripeness` OOM'd/was abandoned at 37 epochs; do not report it).

**Held-out test set** (`results/fruits_ripeness2/test_metrics.json`):

| Metric | Value |
|---|---|
| precision | 0.8374 |
| recall | 0.8080 |
| mAP50 | **0.8838** |
| mAP50-95 | 0.6901 |

Classes: `lychee_unripe, lychee_semi-ripe, lychee_ripe, mangosteen_unripe, mangosteen_ripe`.
Last validation epoch (from `results.csv`, 1,087 images / 3,076 instances): P 0.837, R 0.812,
mAP50 0.878, mAP50-95 0.700.

**Why it matters:** a *single* 5-class model performs nearly as well as the lychee-only specialist
(0.884 vs 0.911 mAP50) while covering a second fruit with a 30× larger, much easier dataset. The
performance drop is small, which supports the "one model, many fruits" thesis.

### 6.3 Rambutan detector — YOLOv8n, 40 epochs ✅ complete

Data: `prepared_rambutan_detect/detection` (2 classes, 519/63/65 images, 911 boxes). Recipe:
**batch 16, imgsz 640**, AMP, seed 42, 40 epochs. Runtime 680 s (≈11.3 min).

**Held-out test set** (`results/rambutan_detect/test_metrics.json`):

| Metric | Value |
|---|---|
| precision | 0.9457 |
| recall | 0.8614 |
| mAP50 | **0.9024** |
| mAP50-95 | **0.8542** |

Highest mAP50-95 of all runs — the whole-fruit vs. peel distinction is visually strong. Caveat: only
65 test images / 83 boxes, so confidence intervals are wide.

### 6.4 Lychee ripeness classifier — MobileNetV2, 10 epochs ✅ complete

Data: 11,042 train / 1,561 val / 1,601 test lychee crops (3 classes).

**Test set, 1,601 crops** (`results/classifier/test_report.txt`):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| ripe | 0.847 | 0.853 | 0.850 | 618 |
| semi-ripe | 0.784 | 0.789 | 0.787 | 549 |
| unripe | 0.948 | 0.933 | 0.941 | 434 |
| **accuracy** | | | **0.853** | 1,601 |
| macro avg | 0.860 | 0.858 | 0.859 | 1,601 |
| weighted avg | 0.853 | 0.853 | 0.853 | 1,601 |

Training dynamics (`history.json`): train loss 0.705 → 0.357, val loss 0.591 → 0.339, train accuracy
0.668 → 0.838. Validation accuracy per epoch: 0.736, 0.632, 0.773, 0.816, 0.812, 0.830, 0.845, 0.850,
0.838, 0.850.

**Discussion hooks:** the same ranking as detection — unripe best (F1 0.941), semi-ripe worst
(0.787). The epoch-2 dip in validation accuracy is the frozen-backbone → fine-tune transition, worth
one sentence.

### 6.5 Fruit-identity classifier — MobileNetV2, 10 epochs ✅ complete

Data: `prepared_fruit_id` (3,753 / 875 / 883).

**Test set, 883 crops** (`results/fruit_id/test_report.txt`):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| lychee | 1.000 | 1.000 | 1.000 | 400 |
| mangosteen | 1.000 | 1.000 | 1.000 | 400 |
| rambutan | 1.000 | 1.000 | 1.000 | 83 |
| **accuracy** | | | **1.000** | 883 |

Training: train accuracy 0.952 → 0.998; validation accuracy 0.979 → 1.000 (reached 1.000 at epoch 8).

⚠️ **Defense caution:** 100 % is an *upper bound*, not evidence of field generalisation. The three
fruits are visually very distinct (spiky vs. smooth purple vs. red-pubescent), the crops come from
different source datasets, and rambutan test support is only 83. Say this before the panel does.

### 6.6 Mangosteen-only detector — ⏳ IN PROGRESS (do not report as final)

A run is **currently training** (started 9 Dec 2026, 17:41). At inspection it had reached epoch
**10/40** (`results/mangosteen_yolov8n/results.csv`, log `train_mangosteen_clean.log`), recipe batch 4,
imgsz 512, workers 0, 40 epochs. Latest validation: P 0.968, R 0.749, mAP50 0.868, mAP50-95 0.640
(epoch 9).

`results/mangosteen_yolov8n/test_metrics.json` exists but is **stale** — it was written 6 Dec from a
*different, earlier* checkpoint (P 0.9457, R 0.8696, mAP50 0.9282, mAP50-95 0.7536). The current
`weights/best.pt` belongs to the live run, so those numbers no longer describe the weights on disk.
**Either re-evaluate when the run ends, or omit mangosteen-only from the paper.**

### 6.7 Summary table for the paper

| Model | Task | Classes | Data (test) | mAP50 | mAP50-95 | P | R | Status |
|---|---|---|---|---|---|---|---|---|
| Lychee ripeness (YOLOv8n) | detect + grade | 3 | 60 img / 1,614 inst | **0.9115** | 0.7620 | 0.8572 | 0.8251 | ✅ |
| Multi-fruit (YOLOv8n) | detect + grade | 5 | 565 img | 0.8838 | 0.6901 | 0.8374 | 0.8080 | ✅ |
| Rambutan (YOLOv8n) | detect + part | 2 | 65 img | 0.9024 | **0.8542** | 0.9457 | 0.8614 | ✅ |
| Mangosteen (YOLOv8n) | detect + grade | 2 | 505 img | — | — | — | — | ⏳ |
| Lychee ripeness (MobileNetV2) | classify | 3 | 1,601 crops | acc **0.853** | — | macro F1 0.859 | | ✅ |
| Fruit identity (MobileNetV2) | classify | 3 | 883 crops | acc **1.000** | — | macro F1 1.000 | | ✅ |

---

## 7. Hardware, software and environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1660, 6 GB (6,144 MiB) |
| OS | Windows 10/11, shell Git Bash |
| Python | 3.14.6 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8) |
| Ultralytics | 8.4.227 |
| Other libraries | torchvision, Pillow, NumPy, Matplotlib, scikit-learn, PyYAML |
| Working directory | `D:\Project\Machine_Learning\Machine_Learning` |
| Prior hardware | RTX 3050 Laptop 6 GB, PyTorch 2.14.1+cu130, Ultralytics 8.4.210 (lychee prior run) |

`requirements.txt` currently lists torch, torchvision, ultralytics, pillow, numpy, matplotlib,
scikit-learn, pyyaml. It pins **nothing** — for publication, pin exact versions, otherwise the
reported numbers may not reproduce.

**Memory note to defend:** the 5-class and mangosteen runs fit in 6 GB only at batch 4 / 512 px; the
batch-16 / 640 px attempt exhausted VRAM. Ultralytics also auto-scales `nbs=64` gradient
accumulation, so effective batch differs from nominal batch — worth acknowledging.

---

## 8. Reproducibility

```bash
pip install -r requirements.txt
python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"

# 1. Audit + visual label verification
python 01_audit.py --preview

# 2. Build datasets (each call deletes and recreates --out)
python 02_prepare.py --model ripeness                         # 5-class multi-fruit
python 02_prepare.py --model ripeness --fruit lychee --out prepared_lychee
python 02_prepare.py --model ripeness --fruit mangosteen --out prepared_mangosteen
python 02_prepare.py --model rambutan-detect --out prepared_rambutan_detect

# 3. Build the identity dataset
python merge_to_fruit_id.py --src prepared/classification prepared_rambutan_detect/classification \
  --out prepared_fruit_id --max-per-class 1500

# 4. Train detectors (always use a fresh --name; exist_ok=True overwrites)
python 03_train_detect.py --data prepared_lychee/detection/data.yaml --epochs 80 --name lychee_yolov8n
python 03_train_detect.py --data prepared/detection/data.yaml --epochs 40 --batch 4 --imgsz 512 --name fruits_ripeness2
python 03_train_detect.py --data prepared_rambutan_detect/detection/data.yaml --epochs 40 --name rambutan_detect
python 03_train_detect.py --data prepared_mangosteen/detection/data.yaml --epochs 40 --batch 4 --imgsz 512 --name mangosteen_yolov8n

# 5. Train classifiers
python 04_train_classify.py --data prepared_lychee/classification --epochs 10 --out results/classifier
python 04_train_classify.py --data prepared_fruit_id --epochs 10 --out results/fruit_id

# 6. Inference
python 05_predict.py --mode classify --image crop.jpg --weights results/classifier/best.pt
python 05_predict.py --mode detect --image tree.jpg --weights results/lychee_yolov8n/weights/best.pt
```

**Reproduction caveats to state honestly**

- `02_prepare.py` deletes `--out` first, so re-running is destructive to that folder only.
- The reported lychee classifier numbers (11,042 / 1,561 / 1,601, 3 classes) came from a
  **lychee-only** `prepared/classification`. If that folder currently contains mangosteen crops, the
  run silently becomes 5-class and the numbers will not match. Keep a lychee-only copy.
- `prepared_lychee/detection/data.yaml` on disk declares 5 class names while holding 3 populated
  classes (legacy pre-fix artefact). The detector still trains on the 3 populated ids, but rebuild
  before submission if the panel inspects `data.yaml`.
- `03_train_detect.py` exposes `--resume`; `TRAINING.md` says it does not. The code wins.
- Ultralytics writes extra eval runs to `runs/`; `results/<name>_test/` is what the script generates.

---

## 9. Artifact map — figures and tables for the manuscript

| Paper item | File |
|---|---|
| Dataset counts table | `results/audit.csv`, `prepared*/summary.json` |
| Label-mapping evidence figure | `results/preview_{lychee,mangosteen,rambutan}_id<n>.jpg` |
| Lychee training curves | `results/lychee_yolov8n/results.png`, `results.csv` |
| Lychee PR / F1 / P / R curves | `results/lychee_yolov8n/Box{P,R,F1,PR}_curve.png` |
| Lychee confusion matrices | `results/lychee_yolov8n/confusion_matrix{,_normalized}.png` |
| Lychee test predictions | `results/lychee_yolov8n_test/val_batch*_{labels,pred}.jpg` |
| Multi-fruit curves + test predictions | `results/fruits_ripeness2/{results.png,Box*_curve.png,confusion_matrix*.png,val_batch*_*.jpg}` |
| Rambutan curves + test predictions | `results/rambutan_detect/*`, `results/rambutan_detect_test/*` |
| Mangosteen curves | `results/mangosteen_yolov8n/*` (partial, live run) |
| Ripeness classifier confusion matrix | `results/classifier/confusion_matrix.png` |
| Ripeness classifier curves | `results/classifier/training_curves.png` |
| Ripeness classifier report / history | `results/classifier/test_report.txt`, `history.json` |
| Identity classifier artefacts | `results/fruit_id/{confusion_matrix.png,training_curves.png,test_report.txt,history.json,best.pt}` |
| Trained weights | `results/lychee_yolov8n/weights/best.pt`, `results/fruits_ripeness2/weights/best.pt`, `results/rambutan_detect/weights/best.pt`, `results/classifier/best.pt`, `results/fruit_id/best.pt` |
| Raw logs | `train_lychee_clean.log`, `train_classify.log`, `train_rambutan.log`, `train_mangosteen_clean.log`, `train_fruits_ripeness*.log`, `prep_*.log`, `merge_prep.log` |

**Figure/table checklist for the paper:** (1) dataset table, (2) per-date lychee table, (3) label
preview grid, (4) pipeline diagram, (5) training curves per model, (6) PR curves, (7) confusion
matrices, (8) test-metric summary table, (9) qualitative predictions, (10) failure-case figure.

---

## 10. Data sources, attribution and ethics

- **Mangosteen** — "MangoSteen" by `trunghaidn`, Roboflow Universe
  (`universe.roboflow.com/trunghaidn/mangosteen-9lgvd`), 12,217 images, exported March 2024,
  **CC BY 4.0**.
- **Rambutan** — "deteksi rambutan" by `tes-4ynfo`
  (`universe.roboflow.com/tes-4ynfo/deteksi-rambutan-devp1`), 20 images; and "Rambutan Detection
  (Single Object)" by `vietnamese-fruit-dectection-xi3gb`
  (`universe.roboflow.com/vietnamese-fruit-dectection-xi3gb/rambutan-detection-single-object`),
  627 images. Merged into `rambutan_detect/` (647 images), **CC BY 4.0**.
- **Lychee** — public RGB-D lychee dataset by **Zhang et al. (2025)**, cited in `README.md`;
  **the exact bibliographic reference still has to be inserted before submission.**

CC BY requires attribution even after re-packaging. Keep the licence statement in the paper's data
availability section. No human-subject data, no personal images, no ethics approval needed — but say
so explicitly.

---

## 11. Limitations and threats to validity (write these yourself before the panel finds them)

1. **Small detection test sets.** Lychee 60 images / 1,614 instances; rambutan 65 images / 83 boxes.
   Confidence intervals are wide; no bootstrap or CI is reported.
2. **Single seed, single run.** No variance across seeds, no statistical significance tests. This is
   the single most likely methodological criticism.
3. **No baselines.** No YOLOv8s/m, no Faster R-CNN, no EfficientNet/ResNet classifier, no comparison
   to published lychee/rambutan results.
4. **No ablations.** The contributions — 10 % crop padding, class-weighted loss, scene grouping, warm-up
   freezing — are asserted, not measured.
5. **Mangosteen-only run incomplete.** Live run at epoch 10/40; its `test_metrics.json` is stale and
   refers to different weights. Do not quote it.
6. **Third-party preprocessing.** Stretch resizing to 640×640/416×416 and 3× export augmentation mean
   the models see pre-warped imagery; transfer to raw phone/camera photos is unmeasured.
7. **Inherited splits.** Mangosteen and rambutan splits come from the exporters, not from this
   project's scene-aware splitter. If those exports leaked, this project inherits the leak.
8. **Class imbalance.** Mangosteen 2.15:1, rambutan 2.23:1. Detection loss is unweighted (only the
   classifier uses class weights), so rare classes are under-optimised.
9. **Random lychee split.** `--split date` (held-out day) was not used for the reported results, so
   temporal/weather generalisation is unmeasured.
10. **Ripeness classifier is lychee-only.** Not validated cross-fruit; no ordinal modelling even
    though ripeness is ordinal (unripe < semi-ripe < ripe). An ordinal-loss variant is obvious future
    work and a good answer to "why treat grades as independent classes?".
11. **100 % identity accuracy** is an upper bound driven by visually distinct fruits and a small
    rambutan support (83). Not evidence of field robustness.
12. **Source annotation quality not independently audited.** Labels were verified visually on preview
    grids; no inter-annotator agreement, no re-annotation study.
13. **Legacy artefacts.** `prepared_lychee/data.yaml` declares 5 names for 3 populated classes;
    `results/audit.csv` still contains rows from a removed 23,573-image rambutan disease dataset and
    stale `preview_rambutan_id*.jpg` files. Clean these before archiving the artefact.
14. **No deployment/edge benchmark.** No ONNX/TensorRT export, no FPS on a phone, no latency budget
    for a packing line. Stated inference time is GPU-only.
15. **Single machine.** Numbers come from one GTX 1660; a prior RTX 3050 run differed slightly. State
    the exact hardware used for each reported number.

---

## 12. Verification notes / documentation discrepancies

Checked on 9 Dec 2026 against files on disk. Use the values in this document.

| Claim in `Info.md` / `README.md` | Actual artifact | Action |
|---|---|---|
| Lychee test mAP50 0.9058, mAP50-95 0.7529, P 0.8445, R 0.8299 | `results/lychee_yolov8n/test_metrics.json` = **0.9115 / 0.7620 / 0.8572 / 0.8251**; log agrees | Update paper abstract to 0.9115 |
| "Multi-fruit detector in progress (37/40)" | `results/fruits_ripeness2` **completed 40/40** with test mAP50 **0.8838** | Promote to a finished result |
| Mangosteen "stopped at 25/40, no test_metrics" | A **new run is live** (epoch 10/40); a stale `test_metrics.json` from 6 Dec exists | Re-evaluate after it finishes |
| Rambutan batch 8 / 512 px (`TRAINING.md`) | `args.yaml`: **batch 16 / 640 px** | Use args.yaml |
| `03_train_detect.py` has no `--resume` (`TRAINING.md`) | It **does** expose `--resume` | Fix docs |
| Lychee classifier data 11,042/1,561/1,601 | matches `test_report.txt` and `Info.md` ✔ | No change |
| Dataset totals 13,469 images / 33,446 boxes | verified against disk counts ✔ | No change |

---

## 13. Anticipated defense questions and prepared answers

**Q1. What is novel here? YOLO on fruit is not new.**
The novelty is *pipeline-level*: a declarative registry plus scene-aware splitting that turns any
YOLO-format fruit dataset into a multi-fruit ripeness detection task, with ripeness encoded in the
class names so detection and grading are one model. The 5-class lychee+mangosteen detector sharing
one head demonstrates the reuse claim: 0.884 mAP50 versus 0.911 for the single-fruit specialist,
with no per-fruit code.

**Q2. Why not a two-stage crop-then-classify system?**
Both are implemented and compared. Detection-with-grading is one pass and avoids cascade error;
crop classification reaches 85.3 % on three grades and gives calibrated per-class probabilities. The
paper can report both and argue the detector is preferable for field throughput while the classifier
is preferable when a grading station already has segmented fruit.

**Q3. Why is semi-ripe always the worst class?**
It is the class boundary: it is visually between the two neighbours, and the label set treats an
ordinal continuum as three discrete bins. Evidence: lowest recall in detection (0.756) and lowest
F1 in classification (0.787), consistent across both models. Mitigations: ordinal loss, label
smoothing across adjacent grades, or a regression head on a ripeness index.

**Q4. Could your reported metrics be inflated by leakage?**
That is exactly what the split design addresses. Splits are grouped by scene/copy key, and no
augmented image is ever written to disk — augmentation happens online. The residual risks are the
inherited mangosteen/rambutan export splits and the fact that crops from the same fruit appear in
only one split because they derive from the same scene-grouped images.

**Q5. Why YOLOv8n and MobileNetV2?**
Both are the smallest members of their families, chosen for a 6 GB consumer GPU and a plausible edge
deployment target. The trade-off — capacity versus deployability — should be stated, and a
YOLOv8s/m + EfficientNet-B0 comparison listed as immediate future work.

**Q6. Is 100 % identity accuracy credible?**
No, and the paper should say so. It is a three-way problem among visually very distinct fruits, with
crops from different source datasets, and only 83 rambutan test crops. It is an upper bound and a
sanity check that crops are separable by fruit, not a generalisation claim.

**Q7. What about unseen fruit and unseen conditions?**
Untested. The honest answer: the pipeline supports new fruit by configuration (`datasets.yaml` plus
`01_audit.py --preview` to confirm id mappings), and the held-out-day split (`--split date
--test-date 250612`) is the designed test for condition shift, currently future work.

**Q8. Why does augmentation exclude hue jitter?**
Because ripeness in these fruits is largely a hue phenomenon; hue jitter would teach invariance to
the target signal. Brightness, contrast and saturation jitter preserve the label semantics.

**Q9. How do you know the class-id mappings are right?**
`01_audit.py --preview` renders 12 crops per raw class id into `results/preview_<fruit>_id<n>.jpg`;
the mapping was confirmed visually and recorded in `datasets.yaml`. The previews are the evidence.

**Q10. What is the practical impact?**
A packhouse or extension worker can photograph a branch or table and get per-fruit grade boxes in
~7 ms per image on a GTX 1660. The same pipeline yields a training set for a new fruit in one config
edit, which matters for under-resourced crops with small public datasets.

---

## 14. Suggested manuscript structure (mapped to evidence)

1. **Abstract** — problem; pipeline; three fruits; mAP50 0.911 (lychee), 0.884 (multi-fruit), 0.902
   (rambutan); 85.3 % ripeness classification; scene-aware splitting.
2. **Introduction** — post-harvest grading economics; why bespoke per-fruit models do not scale.
3. **Related work** — YOLO family in agriculture; transfer learning for ripeness; multi-class /
   multi-task detection; dataset leakage in agricultural vision.
4. **Materials and methods** — §4 datasets (tables 4.1–4.5), §5.1 leakage control, §5.2 detection
   training, §5.3 classification training, §5.4 metrics.
5. **Results** — §6.1 lychee detector, §6.2 multi-fruit, §6.3 rambutan, §6.4 ripeness classifier,
   §6.5 identity classifier; §6.6 mangosteen only if the run finishes.
6. **Discussion** — semi-ripe ambiguity; single-pass grading vs crop classification; memory
   constraints; dataset bias; the 100 % caveat.
7. **Limitations** — §11, in the paper's own voice.
8. **Conclusion and future work** — finish mangosteen, held-out-day evaluation, multi-seed variance
   with confidence intervals, baselines and ablations, ordinal ripeness loss, ONNX/TensorRT edge
   benchmark, field-collected test set.
9. **Data availability, licence and ethics** — §10.

**Target-venue framing.** If the contribution is the pipeline + leakage-aware methodology, an
applied-agriculture or computing venue fits (e.g. *Computers and Electronics in Agriculture*,
*Smart Agricultural Technology*, or a conference such as ACRV/ICAR). If the contribution is framed as
benchmarking, a dataset/benchmark track is plausible — but only after baselines and multi-seed runs
exist.

---

## 15. Remaining work before submission (priority order)

1. **Let the mangosteen run finish**, then re-run test evaluation and record fresh
   `test_metrics.json`; do not reuse the 6 Dec file.
2. **Add multi-seed variance** (3 seeds × detectors) and report mean ± std with confidence intervals.
3. **Add at least two baselines** (YOLOv8s or YOLOv8m; ResNet-50 or EfficientNet-B0 classifier).
4. **Run the held-out-day lychee evaluation** (`--split date --test-date 250612`) to answer the
   domain-shift question.
5. **Ablate** crop padding (0 % vs 10 %), class weighting, and scene grouping (naive image split vs
   scene split) — this is the direct measurement of the leakage claim.
6. **Clean legacy artefacts** (`prepared_lychee/data.yaml` 5-vs-3 classes, stale audit rows,
   stale rambutan disease previews) so the archived repository matches the paper.
7. **Pin dependency versions** and archive code + weights with a DOI (Zenodo).
8. **Insert the Zhang et al. (2025) lychee citation** and finalise the CC BY attribution text.
9. **Adopt the corrected numbers** from §12 everywhere (abstract, tables, slides).

---

## 16. Glossary

| Term | Meaning |
|---|---|
| mAP50 | mean average precision at IoU 0.5 |
| mAP50-95 | mean AP averaged over IoU 0.50:0.95 in 0.05 steps (stricter) |
| Scene grouping | assigning all images derived from one photo/branch/day to a single split |
| Copy index | trailing `_01`, `_02` on filenames identifying augmented copies of one source photo |
| Canonical class | `<fruit>_<grade>` name (e.g. `mangosteen_ripe`) shared across datasets |
| Prepared set | output of `02_prepare.py`: YOLO detection folders + crop classification folders |
| Test pass | the single final evaluation of `best.pt` on the untouched test split |
| AMP | automatic mixed precision (FP16), disabled automatically when VRAM is tight |
| Identity task | classifying *which fruit* (lychee / mangosteen / rambutan), ignoring grade |

---

*Compiled from repository contents on 9 December 2026. Source of truth for every number:
`prepared*/summary.json`, `results/**/test_metrics.json`, `results/**/results.csv`,
`results/{classifier,fruit_id}/test_report.txt`, `results/**/args.yaml` and the training logs.*
