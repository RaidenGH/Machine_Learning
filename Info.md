# Project Information Dossier — Multi-Fruit Detection & Grading

Everything needed to write the paper: datasets, methodology, exact training setup,
measured results, reproducibility commands, artifact locations, limitations, and a
suggested manuscript outline. All numbers below come from files in this repository
(`prepared*/summary.json`, `results/audit.csv`, `results/**/results.csv`,
`results/classifier/test_report.txt`, `results/rambutan_detect/test_metrics.json`,
and the training logs).

---

## 1. Working title options

1. *A Unified YOLOv8 + MobileNetV2 Pipeline for Multi-Fruit Detection and Ripeness Grading: Lychee, Mangosteen and Rambutan*
2. *Scene-Aware Dataset Construction for Fruit Detection and Post-Harvest Disease Classification*
3. *From Tree to Grade: One Configurable Pipeline for Fruit Detection, Ripeness and Disease Recognition*

**One-sentence contribution.** A single configuration-driven pipeline that ingests
heterogeneous fruit datasets, performs leakage-free scene-aware splitting, trains
multi-class YOLOv8 detectors and a MobileNetV2 grader/identity classifier, and
reports detection and classification metrics, demonstrated on lychee ripeness
detection (mAP50 0.906), lychee ripeness classification (85.3% accuracy), a
completed rambutan detector (mAP50 0.902), a fruit-identity classifier
(100.0% accuracy on 883 crops), and prepared mangosteen/multi-fruit sets.

---

## 2. Research objectives

1. Build one reusable pipeline for several tropical fruits instead of one bespoke
   model per fruit.
2. Detect fruit and grade ripeness in a single pass where possible (detection
   classes encode ripeness).
3. Prevent data leakage from augmented copies and same-scene images across
   train/validation/test.
4. Quantify performance with standard detection (P, R, mAP50, mAP50-95) and
   classification (accuracy, per-class P/R/F1) metrics.

---

## 3. Datasets

### 3.1 Summary table

| Dataset | Images | Boxes | Classes | Split (train/val/test) | Source | License |
|---|---|---|---|---|---|---|
| Lychee (in-field RGB-D) | 605 | 14,303 fruit instances (1,614 test boxes) | 3: unripe, semi-ripe, ripe | 485 / 60 / 60 | Public RGB-D lychee dataset by Zhang et al. (2025) — verify full citation | See source |
| Mangosteen | 12,217 | 18,232 (ripe 12,445; unripe 5,787) | 2: ripe, unripe | 10,685 / 1,027 / 505 (kept from release) | Universe dataset `trunghaidn/mangosteen-9lgvd` | CC BY 4.0 |
| Rambutan (merged, `rambutan_detect`) | 647 | 911 (rambutan 629; rambutan-peel 282) | 2: rambutan, rambutan-peel | 519 / 63 / 65 (kept from release) | Merged from `tes-4ynfo/deteksi-rambutan` (20 images) + `vietnamese-fruit-dectection-xi3gb/rambutan-detection-single-object` (627 images) | CC BY 4.0 |

The two packaged datasets ship as YOLOv8-format exports:
- Mangosteen: 3 augmented versions per source image (50% h-flip, brightness ±15%;
  resize to 640×640 stretch, auto-orient/EXIF strip).
- `Rambutan Detection`: 627 images, auto-orient, resize to 416×416 stretch,
  3 augmented versions (50% h-flip, 90° rotations, ±25° rotation).
- Boxes are already split in `train/valid/test`; the pipeline uses those splits
  (`split: keep`).

### 3.2 Lychee dataset layout

Raw layout supported by the code:
`<date>/detection/raw/full/{images,labels}` with date folders `250605`,
`250610_table`, `250611_rain`, `250612`. Image filename pattern:
`group<N>_img<M>_sim-<value>_<date>_rgb_<id>.jpg`; copies of the same scene share
the `groupN` prefix.

Per-date counts (from `01_audit.py`):

| Date folder | Images | unripe (id 0) | semi-ripe (id 1) | ripe (id 2) |
|---|---|---|---|---|
| 250605 | 203 | 1,920 | 527 | 838 |
| 250610_table | 36 | 6 | 125 | 221 |
| 250611_rain | 166 | 144 | 2,282 | 3,631 |
| 250612 | 200 | 2,439 | 1,117 | 1,053 |
| TOTAL | 605 | 4,509 | 4,051 | 5,743 |

### 3.3 Class-ID mappings (`datasets.yaml`)

| Dataset | Raw ID | Canonical class |
|---|---|---|
| lychee | 0 / 1 / 2 | `lychee_unripe` / `lychee_semi-ripe` / `lychee_ripe` |
| mangosteen | 0 / 1 | `mangosteen_ripe` / `mangosteen_unripe` |
| rambutan_detect | 0 / 1 | `rambutan_detect_rambutan` / `rambutan_detect_rambutan-peel` |

ID→name mappings are dataset-specific and were verified visually via
`results/preview_<fruit>_id<id>.jpg`; they must be reported in the paper because
the same ID means different things per dataset.

### 3.4 Leakage control (methodological contribution)

- `02_prepare.py` splits by **scene**, not by image. `group:` selects the unit:
  `none` (image stem), `folder` (folder holding `images/`), or `date` (nearest
  `<date>` folder).
- Copy index grouping ensures augmented copies of one source photo never straddle
  splits.
- Online augmentation only during training; no pre-augmented files are written.
- Lychee: random split with scene grouping, seed 42 (`prepared/summary.json`).
  A stricter option is `--split date --test-date 250612` (held-out whole day),
  which was not used for the reported result and should be listed as future work.
- Mangosteen and rambutan_detect: release splits kept (`split: keep`), since they
  are already leak-free by scene/copy.

---

## 4. Pipeline architecture

| File | Role |
|---|---|
| `datasets.yaml` | Declarative dataset registry: root, layout, label map, split mode, scene grouping, target model |
| `common.py` | Config loading, sample discovery, YOLO label I/O, box cropping, canonical class naming |
| `01_audit.py` | Counts per scene/class, writes `results/audit.csv` and preview grids for visual label verification |
| `02_prepare.py` | Builds `prepared*/detection/{images,labels}/{train,val,test}` + `data.yaml`, and cropped classification folders |
| `03_train_detect.py` | YOLOv8n detection training + final test-set validation, writes `test_metrics.json` |
| `04_train_classify.py` | MobileNetV2 transfer-learning classifier on fruit crops, writes report/plots |
| `05_predict.py` | Inference demo for both modes |
| `merge_to_fruit_id.py` | Merges existing crop folders into a 3-class fruit-identity dataset (lychee / mangosteen / rambutan) |

Key design choices:
- One model per `model:` value in the config; classes are generated from the config,
  never hardcoded.
- Detection classes are namespaced `<fruit>_<grade>`, so one 5-class detector can
  serve lychee + mangosteen ripeness simultaneously.
- Crops are padded by 10% around each YOLO box for classification.
- `merge_to_fruit_id.py` collapses every ripeness/disease level into one fruit
  class by taking the part before the first underscore (aliases such as
  `rambutan_detect=rambutan` are supported).

### 4.1 Repository layout

```
.
├── datasets.yaml              # declarative dataset registry (roots, label maps, split mode)
├── common.py                  # config loading, discovery, YOLO I/O, cropping, class naming
├── 01_audit.py                # counts, audit.csv, preview grids
├── 02_prepare.py              # builds prepared*/detection + classification crops + data.yaml
├── 03_train_detect.py         # YOLOv8n training + final test validation -> test_metrics.json
├── 04_train_classify.py       # MobileNetV2 classifier on crops -> report/plots
├── 05_predict.py              # inference demo (classify / detect)
├── merge_to_fruit_id.py       # builds prepared_fruit_id from existing crop folders
├── Info.md                    # this dossier
├── TRAINING.md                # training cheat sheet
├── requirements.txt
├── yolov8n.pt                 # COCO-pretrained YOLOv8n backbone
│
├── 250605/ 250610_table/ 250611_rain/ 250612/   # lychee raw date folders
│   └── detection/raw/full/{images,labels}
├── mangosteen/{train,valid,test}/{images,labels}  # packaged YOLOv8 export
├── rambutan_detect/{train,valid,test}/{images,labels}  # merged rambutan export (647 images)
├── Rambutan Detection/{train}/images              # 627-image Roboflow export (source for merge)
│
├── prepared/                  # multi-fruit set (lychee + mangosteen, 5 classes)
│   ├── detection/{images,labels}/{train,val,test} + data.yaml
│   └── classification/{train,val,test}/<class>/
├── prepared_lychee/           # lychee-only set (legacy data.yaml declares 5 classes)
├── prepared_mangosteen/       # mangosteen-only set (2 classes)
├── prepared_rambutan_detect/  # rambutan detector set (2 classes, detection + crops)
├── prepared_fruit_id/         # fruit-identity set (3 classes, built via merge)
│
├── results/
│   ├── audit.csv, preview_*.jpg
│   ├── lychee_yolov8n/        # weights/best.pt, results.csv, plots, test_metrics.json
│   ├── lychee_yolov8n_test/   # held-out test visualisations
│   ├── fruits_ripeness/       # 5-class run (in progress, 37/40 epochs)
│   ├── mangosteen_yolov8n/    # partial run (25/40 epochs)
│   ├── rambutan_detect/       # completed 2-class run + test_metrics.json
│   ├── rambutan_detect_test/  # held-out test visualisations
│   ├── classifier/            # MobileNetV2 report, plots, history.json, best.pt
│   └── predict/
└── runs/                      # Ultralytics auto-created eval runs
```

---

## 5. Experimental setup

### 5.1 Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1660, 6 GB (6,144 MiB) |
| OS | Windows |
| Python | 3.14.6 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8 build) |
| Ultralytics | 8.4.227 |

> Note: an earlier lychee run was executed on an RTX 3050 Laptop (6 GB) with
> PyTorch 2.14.1+cu130 / Ultralytics 8.4.210; its numbers are retained as the
> "prior run" in Section 6.1. The figures below come from the current machine.
| Other | torchvision, Pillow, NumPy, Matplotlib, scikit-learn, PyYAML |

### 5.2 Detection (`03_train_detect.py`)

| Hyperparameter | Value |
|---|---|
| Backbone | YOLOv8n, COCO-pretrained (`yolov8n.pt`) |
| Epochs | 80 (lychee run); 40 configured for multi-fruit and rambutan runs |
| Image size | 640 (512 for the low-memory multi-fruit run) |
| Batch size | 16 (4 for the low-memory multi-fruit run) |
| Workers | 0 (Windows) |
| Optimizer | auto (SGD), lr0 0.01, lrf 0.01 |
| Momentum / weight decay | 0.937 / 0.0005 |
| Warmup | 3 epochs |
| Patience | 30 |
| Seed / determinism | 42 / deterministic |
| Augmentation | HSV (h 0.015, s 0.7, v 0.4), fliplr 0.5, mosaic 1.0, erasing 0.4, translate 0.1, scale 0.5 |
| AMP | enabled (auto-disabled by Ultralytics for the batch-4 / 512 run) |
| close_mosaic | 10 |
| Training time | ~0.44 h (1,586 s) for the 80-epoch lychee run |

### 5.3 Classification (`04_train_classify.py`)

| Hyperparameter | Value |
|---|---|
| Backbone | MobileNetV2, ImageNet-pretrained |
| Input | 224×224 |
| Batch size | 32 |
| Optimizer | Adam; lr 1e-3 (frozen backbone, epochs 1–3), 1e-4 (fine-tune) |
| Epochs | 10 |
| Loss | class-weighted cross-entropy (inverse-frequency weights) |
| Augmentation | horizontal/vertical flip, rotation ±25°, colour jitter (brightness/contrast 0.3, saturation 0.2; hue kept) |
| Seed | torch/NumPy 42 |
| Data | Lychee crops: 11,042 train / 1,561 val / 1,601 test |

---

## 6. Results

### 6.1 Lychee ripeness detection — YOLOv8n, 80 epochs

Re-executed on the current machine (GTX 1660, 80 epochs, batch 16, imgsz 640,
AMP on, seed 42) from `prepared_lychee/detection` (the run used a legacy
`data.yaml` that declares 5 classes; only 3 are populated — see Section 10).
A prior run on an RTX 3050 Laptop (recorded in `train_detect.log`) reported
test P/R/mAP50/mAP50-95 = 0.817/0.856/0.909/0.757; the difference is within
run-to-run variance and both are retained for comparison. The figures below are
from the current run.

Validation (last epoch, 60 images, 1,614 instances):

| Class | Instances | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| all | 1,614 | 0.852 | 0.821 | 0.905 | 0.747 |

Held-out test set (60 images, 1,614 instances) from `test_metrics.json`:

| Metric | Value |
|---|---|
| precision | 0.8445 |
| recall | 0.8299 |
| mAP50 | 0.9058 |
| mAP50-95 | 0.7529 |

Inference speed (logs): 0.6 ms preprocess, 7.8 ms inference, 4.1 ms postprocess
per image (GTX 1660). Model size: 73 layers, 3,133,193 parameters (3,133,679
fused), 8.6 GFLOPs.

Observations to write up: ripe is the easiest class (mAP50 0.941); semi-ripe is
consistently hardest (lowest recall/mAP across val and test), consistent with
visual ambiguity between semi-ripe and the two neighbouring classes.

### 6.2 Lychee ripeness classification — MobileNetV2, 10 epochs

Test set (1,601 crops):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| ripe | 0.847 | 0.853 | 0.850 | 618 |
| semi-ripe | 0.784 | 0.789 | 0.787 | 549 |
| unripe | 0.948 | 0.933 | 0.941 | 434 |
| **accuracy** | | | **0.853** | 1,601 |
| macro avg | 0.860 | 0.858 | 0.859 | 1,601 |
| weighted avg | 0.853 | 0.853 | 0.853 | 1,601 |

Training curve (validation accuracy): 0.736 → 0.632 → 0.773 after warm-up;
0.816, 0.812, 0.830, 0.845, 0.850, 0.838, 0.850. Train accuracy reached 0.838
and train loss fell 0.705 → 0.357. Best checkpoint selected on validation accuracy,
then evaluated once on test.

### 6.3 Multi-fruit ripeness detector (lychee + mangosteen) — in progress

Prepared dataset: 5 classes, 11,170 train / 1,087 val / 565 test images
(32,378 cropped fruit in total).

| Class | Train crops |
|---|---|
| lychee_ripe / lychee_unripe / lychee_semi-ripe | 4,408 / 3,561 / 3,073 |
| mangosteen_ripe / mangosteen_unripe | 10,907 / 5,061 |

Status: a low-memory re-run is **in progress** on the GTX 1660
(`python 03_train_detect.py --data prepared/detection/data.yaml --epochs 40
--batch 4 --imgsz 512 --name fruits_ripeness`, AMP auto-disabled by Ultralytics,
`--workers 0`). As of the last poll it had completed 37/40 epochs with no OOM;
validation at epoch 37: P 0.831, R 0.798, mAP50 0.869, mAP50-95 0.686.
Final test metrics will be appended to `results/fruits_ripeness/test_metrics.json`
when the run finishes. The earlier aborted run's epoch-1 numbers
(P 0.576, R 0.666, mAP50 0.636, mAP50-95 0.435) are **not** final and must
not be reported.

### 6.4 Rambutan detector — completed

Prepared dataset: 2 classes, 519 train / 63 val / 65 test images (647 images,
911 boxes, `prepared_rambutan_detect/detection/data.yaml`).

Training: 40 epochs, batch 16, imgsz 640, AMP on, seed 42, `yolov8n.pt`.

Held-out test set (from `results/rambutan_detect/test_metrics.json`):

| Metric | Value |
|---|---|
| precision | 0.9457 |
| recall | 0.8614 |
| mAP50 | 0.9024 |
| mAP50-95 | 0.8542 |

Classes: `rambutan_detect_rambutan`, `rambutan_detect_rambutan-peel`.

### 6.5 Mangosteen-only detector — partial

Prepared dataset: 2 classes, 10,685 / 1,027 / 505 images.

Status: stopped at epoch 25/40 (results.csv has 25 rows); val metrics at epoch 25:
P 0.955, R 0.845, mAP50 0.932, mAP50-95 0.739. Not a completed run; no
`test_metrics.json`.

### 6.6 Fruit-identity classifier — trained (MobileNetV2, 10 epochs)

Dataset: `prepared_fruit_id/` (lychee / mangosteen / rambutan), built with
`merge_to_fruit_id.py` from `prepared/classification` and
`prepared_rambutan_detect/classification` with `--max-per-class 1500`.

| Split | lychee | mangosteen | rambutan | total |
|---|---|---|---|---|
| train | 1,500 | 1,500 | 753 | 3,753 |
| val | 400 | 400 | 75 | 875 |
| test | 400 | 400 | 83 | 883 |

Held-out test set (from `results/fruit_id/test_report.txt`):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| lychee | 1.000 | 1.000 | 1.000 | 400 |
| mangosteen | 1.000 | 1.000 | 1.000 | 400 |
| rambutan | 1.000 | 1.000 | 1.000 | 83 |
| **accuracy** | | | **1.000** | 883 |
| macro avg | 1.000 | 1.000 | 1.000 | 883 |
| weighted avg | 1.000 | 1.000 | 1.000 | 883 |

Training: 10 epochs, warmup 3, batch 32, Adam lr 1e-3 (frozen) / 1e-4
(fine-tune), class-weighted cross-entropy, seed 42, MobileNetV2 ImageNet
pretrained. Validation accuracy reached 1.000 by epoch 8; test accuracy 1.000.

---

## 7. Evaluation methodology

- **Detection**: precision, recall, mAP@0.5, mAP@0.5:0.95 (Ultralytics `model.val`),
  reported on a held-out test split after training.
- **Classification**: accuracy, macro/weighted P/R/F1, per-class support,
  confusion matrix; best checkpoint by validation accuracy, one final test pass.
- **Split integrity**: scene/copy grouping to prevent near-duplicate leakage;
  augmentations only online.
- **Reproducibility**: fixed seeds (42), deterministic training flag, all
  hyperparameters logged to `results/<run>/args.yaml`.

---

## 8. Reproducibility commands

```bash
pip install -r requirements.txt

# 1. Audit datasets and generate label previews
python 01_audit.py --preview

# 2. Build datasets
python 02_prepare.py --model ripeness                 # lychee + mangosteen (5 classes)
python 02_prepare.py --model ripeness --fruit lychee  # lychee only (3 classes of images, legacy 5 names)
python 02_prepare.py --model rambutan-detect --out prepared_rambutan_detect
python merge_to_fruit_id.py --src prepared/classification prepared_rambutan_detect/classification \
  --out prepared_fruit_id --max-per-class 1500

# 3. Train detectors
python 03_train_detect.py --data prepared_lychee/detection/data.yaml --epochs 80 --name lychee_yolov8n
python 03_train_detect.py --data prepared_rambutan_detect/detection/data.yaml --epochs 40 --name rambutan_detect
# low-memory variant for the 5-class set on a 6 GB GPU:
python 03_train_detect.py --data prepared/detection/data.yaml --epochs 40 --batch 4 --imgsz 512 --name fruits_ripeness

# See TRAINING.md for the full cheat sheet (env check, monitoring, resume rules).

# 4. Train ripeness classifier (lychee-only crops for the 3-class result)
python 04_train_classify.py --data prepared_lychee/classification --epochs 10 --out results/classifier

# 5. Train fruit-identity classifier
python 04_train_classify.py --data prepared_fruit_id --epochs 10 --out results/fruit_id

# 6. Inference
python 05_predict.py --mode classify --image crop.jpg
python 05_predict.py --mode detect --image tree.jpg \
  --weights results/lychee_yolov8n/weights/best.pt
```

Note: the reported classifier results (3 classes, 11,042/1,561/1,601) were produced
from a lychee-only `prepared/classification`. If the same folder now contains
mangosteen crops, the run will become 5-class; keep a lychee-only copy to reproduce
the exact numbers.

---

## 9. Artifact map (figures/tables for the manuscript)

| Paper item | File |
|---|---|
| Dataset counts table | `results/audit.csv`, `prepared/summary.json`, `prepared_rambutan_detect/summary.json`, `prepared_fruit_id/summary.json` |
| Label mapping evidence | `results/preview_{lychee,mangosteen,rambutan}_id*.jpg` |
| Detection training curves | `results/lychee_yolov8n/results.png`, `results.csv` |
| PR / F1 / P / R curves | `results/lychee_yolov8n/Box*_curve.png` |
| Detection confusion matrices | `results/lychee_yolov8n/confusion_matrix{,_normalized}.png` |
| Test-set predictions | `results/lychee_yolov8n_test/val_batch*_{labels,pred}.jpg` |
| Rambutan detector artifacts | `results/rambutan_detect/*`, `results/rambutan_detect_test/*` |
| Classifier confusion matrix | `results/classifier/confusion_matrix.png` |
| Classifier curves | `results/classifier/training_curves.png` |
| Classifier report | `results/classifier/test_report.txt` |
| Classifier history | `results/classifier/history.json` |
| Raw training logs | `train_detect.log`, `train_classify.log`, `train_fruits_ripeness.log`, `train_fruits_ripeness_b4.log`, `train_rambutan.log` |
| Trained weights | `results/lychee_yolov8n/weights/best.pt`, `results/rambutan_detect/weights/best.pt`, `results/classifier/best.pt` |

---

## 10. Limitations & threats to validity

1. **Multi-fruit model still running.** The combined lychee+mangosteen detector
   (32,378 crops, 5 classes) is training with a low-memory recipe (batch 4,
   imgsz 512); final metrics are not yet available. Only the lychee-only
   detector has final metrics.
2. **Mangosteen-only run is incomplete/partial.** Mangosteen-only stopped at
   25/40 epochs; rambutan_detect is complete and the fruit-id classifier is now
   trained (see Section 6.6).
3. **Rambutan is now a 2-class detection problem** (rambutan vs. rambutan-peel),
   not the earlier 3-class disease problem; the 23,573-image disease dataset is
   no longer present in the working tree (only its audit rows and
   `preview_rambutan_id*.jpg` remain).
4. **Small lychee test set** (60 images, 1,614 instances), so detection confidence
   intervals are wide; report this explicitly.
5. **Single seed / single run** — no variance across seeds, no statistical tests.
6. **Third-party datasets** with export pre-processing (stretch to 640×640,
   auto-contrast) and 3× augmentation; results may not transfer to raw field
   imagery. Mangosteen/rambutan splits are inherited, not re-derived.
7. **Class imbalance**, especially rambutan (rambutan 629 vs. rambutan-peel 282).
8. **Ripeness classifier trained on lychee crops only**; not validated cross-fruit.
   (The fruit-identity classifier is cross-fruit and reached 100.0% on 883 crops.)
9. **Random split for lychee**, not a held-out day (`--split date`), so temporal
   generalization is unmeasured.
10. **No comparison baselines** (e.g. YOLOv8s/m, EfficientNet) and no ablation of
    the padding, class weights, or scene grouping.
11. **Labels were verified visually** on preview grids, but annotation quality of
    the source datasets was not independently audited.
12. **`02_prepare.py --fruit` class-name bug (fixed).** Earlier prepared sets
    built with `--fruit` declared all model classes in `data.yaml` while
    containing images for only the selected fruit (e.g. `prepared_lychee` declares
    5 classes but holds 3). The generator now filters class names to the selected
    fruits; legacy prepared folders may need a rebuild for a clean `data.yaml`.
13. **`prepared_rambutan_detect` filenames** use a single `rambutan_detect_`
    prefix.
14. Fruit-identity classifier reached 100% test accuracy on 883 crops (rambutan
    test support only 83); treat as an upper bound, not evidence of
    generalisation.

---

## 11. Suggested manuscript outline

1. **Abstract** — problem, pipeline, datasets, key numbers (mAP50 0.906 detection;
   85.3% classification; rambutan detector mAP50 0.902; fruit-identity 100.0%).
2. **Introduction** — post-harvest grading need for lychee/mangosteen/rambutan;
   limitations of per-fruit bespoke models.
3. **Related Work** — YOLO family for fruit detection; transfer learning for
   ripeness; multi-task/multi-class detection; leakage in agricultural datasets.
4. **Materials & Methods**
   - 4.1 Datasets and class mappings (Section 3)
   - 4.2 Scene-aware preparation and leakage control (Section 3.4)
   - 4.3 Detection model and training (Sections 4–5.2)
   - 4.4 Classification model and training (Sections 4–5.3)
   - 4.5 Metrics (Section 7)
5. **Results** — 6.1 and 6.2 tables/figures; 6.3–6.6 as partial/future results.
6. **Discussion** — semi-ripe ambiguity; crop-based vs detection-based grading;
   memory constraints of edge GPUs; dataset bias.
7. **Limitations** (Section 10).
8. **Conclusion & Future Work** — complete multi-fruit detector (in progress),
   day-held-out evaluation, multi-seed variance, edge deployment benchmarks.
   (Fruit-identity classifier completed: 100.0% accuracy on 883 crops.)
9. **Data Availability & Ethics** — see Section 12.

---

## 12. Data sources, attribution and licensing

The mangosteen and rambutan datasets are **third-party, CC BY 4.0** resources and
must be attributed in the paper (CC BY requires credit even after re-packaging):

- Mangosteen: "MangoSteen" dataset by `trunghaidn`, Universe
  (`universe.roboflow.com/trunghaidn/mangosteen-9lgvd`), 12,217 images, exported
  March 2024, CC BY 4.0.
- Rambutan (merged): "deteksi rambutan" by `tes-4ynfo`
  (`universe.roboflow.com/tes-4ynfo/deteksi-rambutan-devp1`), 20 images, and
  "Rambutan Detection (Single Object)" by `vietnamese-fruit-dectection-xi3gb`
  (`universe.roboflow.com/vietnamese-fruit-dectection-xi3gb/rambutan-detection-single-object`),
  627 images, merged into `rambutan_detect/` (647 images), CC BY 4.0.
- Export preprocessing: auto-orient/EXIF strip, resize 640×640 stretch
  (rambutan 416×416 for the 627-image export). Export augmentation: 3 versions/image.

- Lychee: public RGB-D lychee dataset by Zhang et al. (2025) as cited in
  `README.md`; insert the exact bibliographic reference before submission.

> The original export READMEs were removed from the dataset folders; the credit and
> license information above is the record to cite. Do not claim the mangosteen and
> rambutan data as newly collected.

---

## 13. Quick facts

- Fruits: 3 (lychee, mangosteen, rambutan).
- Models: 2 trained detectors (lychee ripeness, rambutan) + 2 classifiers
  (lychee ripeness, fruit-identity); 1 detector in progress (multi-fruit);
  1 partial (mangosteen).
- Total images across datasets: 13,469 (605 + 12,217 + 647).
- Total annotated boxes: 33,446 (14,303 lychee / 18,232 mangosteen / 911 rambutan).
- Best detection result: mAP50 0.906, mAP50-95 0.753 (lychee test; prior run
  0.909 / 0.757 on RTX 3050).
- Rambutan detector: mAP50 0.902, mAP50-95 0.854 (test).
- Best classification result: 85.3% accuracy, macro F1 0.859 (lychee test);
  fruit-identity classifier 100.0% accuracy (883 test crops).
- Seeds: 42 everywhere; deterministic training enabled.
- Code: 7 scripts + 1 YAML registry; no hardcoded fruit classes.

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

Output: `results/audit.csv` (per scene/fruit image and box counts by raw class id)
and `results/preview_<fruit>_id<id>.jpg` (12 crops per class id for visual label
verification).

### 02_prepare.py

| Flag | Default | Meaning |
|---|---|---|
| `--config` | `datasets.yaml` | path to the dataset registry |
| `--fruit` | (all in model) | repeatable; build only these fruits |
| `--model` | (all) | build only fruits of this model |
| `--no-crops` | false | skip classification crops (detection-only) |
| `--data-root` | (config) | override the lychee root folder |
| `--out` | `prepared` | output directory |
| `--split` | `random` | `random` or `date` (held-out day) |
| `--test-date` | `250612` | date folder held out with `--split date` |
| `--seed` | 42 | RNG seed for splitting |
| `--min-crop` | 24 | skip crops smaller than this (px) |

Behaviour: deletes and recreates `--out`; writes `detection/{images,labels}/{train,val,test}`
+ `data.yaml` and `classification/{train,val,test}/<class>/*.jpg` + `summary.json`.
Splitting is by scene so augmented copies of one photo never straddle splits;
augmentation is applied online during training.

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
| `--name` | `lychee_yolov8n` | run name (saved under results/) |
| `--resume` | false | resume from `results/<name>/weights/last.pt` |

Fixed (not CLI): patience 30, seed 42, deterministic, plots, exist_ok. After
training it runs `best.val(split='test')` and writes `test_metrics.json`.

### 04_train_classify.py

| Flag | Default | Meaning |
|---|---|---|
| `--data` | `prepared/classification` | folder with train/val/test subfolders |
| `--epochs` | 20 | training epochs |
| `--warmup-epochs` | 3 | epochs with frozen backbone (head only) |
| `--batch` | 32 | batch size |
| `--workers` | 0 on Windows / 2 else | DataLoader workers |
| `--out` | `results/classifier` | output directory |

Fixed: input 224x224, Adam lr 1e-3 (warmup) / 1e-4 (fine-tune),
class-weighted cross-entropy, seeds 42.

### 05_predict.py

| Flag | Default | Meaning |
|---|---|---|
| `--mode` | (required) | `classify` or `detect` |
| `--image` | (required) | path to an image |
| `--weights` | classifier/detect best | checkpoint path |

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

## 15. Audit results (from `results/audit.csv` and current audit)

Mangosteen is audited per split; rambutan_detect per split; lychee per date folder.
Raw class ids differ per dataset and were verified via
`results/preview_<fruit>_id<id>.jpg`.

### Mangosteen (raw ids 0=ripe, 1=unripe)

| Split | Images | ripe (id 0) | unripe (id 1) |
|---|---|---|---|
| train | 10,685 | 10,957 | 5,064 |
| valid | 1,027 | 1,013 | 492 |
| test | 505 | 475 | 231 |
| TOTAL | 12,217 | 12,445 | 5,787 |

### Rambutan_detect (raw ids 0=rambutan, 1=rambutan-peel)

| Split | Images | rambutan | rambutan-peel |
|---|---|---|---|
| train | 519 | 519 | 234 |
| valid | 63 | 51 | 24 |
| test | 65 | 59 | 24 |
| TOTAL | 647 | 629 | 282 |

### Lychee (RGB-D, per date folder)

Raw class ids 0=unripe, 1=semi-ripe, 2=ripe. See Section 3.2 for per-date counts.
Lychee totals: 605 images, 14,303 boxes, 485/60/60 split.

> `results/audit.csv` in this checkout only contains the legacy mangosteen and
> (removed) 23,573-image rambutan disease rows; the rambutan_detect and lychee
> counts above come from a fresh `01_audit.py` run.

---

## 16. Prepared dataset summaries

Generated by `02_prepare.py` and stored in each `prepared*/summary.json`.

### prepared/ (multi-fruit, `ripeness` model)

- Classes (5): `lychee_unripe, lychee_semi-ripe, lychee_ripe, mangosteen_unripe,
  mangosteen_ripe`
- Split mode: random, seed 42 (lychee auto-split by scene; mangosteen keep)
- Images: lychee 485/60/60, mangosteen 10685/1027/505
- Crops: 32,378 total
  - lychee_ripe 5,703; lychee_unripe 4,466; lychee_semi-ripe 4,035
  - mangosteen_ripe 12,390; mangosteen_unripe 5,784
- No boxes skipped.

### prepared_lychee/ (lychee only)

- Classes declared in `data.yaml`: 5 (legacy artefact of the pre-fix generator;
  only 3 are populated). After a rebuild with the fixed code this will be 3.
- Images: 485/60/60; crops: 14,204 total (ripe 5,703 / unripe 4,466 /
  semi-ripe 4,035).

### prepared_mangosteen/ (mangosteen only)

- Classes (2): `mangosteen_unripe, mangosteen_ripe`
- Images: 10685/1027/505; crops: 18,174 total (ripe 12,390 / unripe 5,784).

### prepared_rambutan_detect/ (rambutan detector)

- Classes (2): `rambutan_detect_rambutan, rambutan_detect_rambutan-peel`
- Images: 519/63/65; crops: 911 total (rambutan 629 / rambutan-peel 282).

### prepared_fruit_id/ (fruit identity)

- Classes (3): `lychee, mangosteen, rambutan`
- Train/val/test: see Section 6.6.

---

## 17. Training run history

### 17.1 Lychee ripeness detector — `results/lychee_yolov8n` (current)

- Data: `prepared_lychee/detection/data.yaml` (3 populated classes, legacy 5 names, 485/60/60 images)
- Hyperparameters: 80 epochs, batch 16, imgsz 640, AMP on, seed 42,
  `yolov8n.pt` backbone, patience 30.
- Training time: 1,586 s (~0.44 h); final val metrics P 0.852 / R 0.821 /
  mAP50 0.905 / mAP50-95 0.747.
- Test metrics (from `test_metrics.json`): P 0.8445, R 0.8299, mAP50 0.9058,
  mAP50-95 0.7529.
- Inference speed: 0.6 ms preprocess / 7.8 ms inference / 4.1 ms postprocess per image.
- Model size: 73 layers, 3,133,193 params (3,133,679 fused), 8.6 GFLOPs.
- Prior run (RTX 3050, `train_detect.log`): test P/R/mAP50/mAP50-95 =
  0.817/0.856/0.909/0.757.

### 17.2 Lychee ripeness classifier — `results/classifier` (MobileNetV2)

- Data: lychee crops 11,042 train / 1,561 val / 1,601 test (3 classes).
- 10 epochs, warmup 3, batch 32, Adam lr 1e-3 (frozen) / 1e-4 (fine-tune),
  class-weighted cross-entropy, seed 42.
- Validation accuracy curve: 0.736, 0.632, 0.773, 0.816, 0.812, 0.830,
  0.845, 0.850, 0.838, 0.850.
- Train accuracy 0.838; train loss 0.705 -> 0.357; val loss 0.591 -> 0.339.
- Test (1,601 crops): accuracy 0.853, macro F1 0.859.
  - ripe: P 0.847 R 0.853 F1 0.850 (support 618)
  - semi-ripe: P 0.784 R 0.789 F1 0.787 (support 549)
  - unripe: P 0.948 R 0.933 F1 0.941 (support 434)
- Artifacts: `confusion_matrix.png`, `training_curves.png`, `test_report.txt`,
  `history.json`, `best.pt`.

### 17.3 Multi-fruit ripeness detector — `results/fruits_ripeness` (in progress)

- Data: `prepared/detection/data.yaml` (5 classes, 11,170/1,087/565 images).
- Recipe: 40 epochs, batch 4, imgsz 512, `--workers 0`, AMP auto-disabled.
- Progress as of last poll (epoch 37/40): val P 0.831, R 0.798, mAP50 0.869,
  mAP50-95 0.686. No OOM so far; estimated total ~5-6 h. Final
  `test_metrics.json` pending.
- Epoch-1 metrics from the aborted high-memory run (P 0.576, R 0.666, mAP50
  0.636, mAP50-95 0.435) are NOT final and must not be reported.

### 17.4 Rambutan detector — `results/rambutan_detect` (complete)

- Data: `prepared_rambutan_detect/detection/data.yaml` (2 classes, 519/63/65 images).
- Recipe: 40 epochs, batch 16, imgsz 640, AMP on, seed 42.
- Test metrics (from `test_metrics.json`): P 0.9457, R 0.8614, mAP50 0.9024,
  mAP50-95 0.8542.
- Artifacts: `results/rambutan_detect/*`, `results/rambutan_detect_test/*`.

### 17.5 Mangosteen-only detector — `results/mangosteen_yolov8n` (partial)

- Data: `prepared_mangosteen/detection/data.yaml` (2 classes), 40 epochs,
  batch 4, imgsz 512.
- Stopped at epoch 25 (results.csv has 25 rows); val metrics at epoch 25:
  P 0.955, R 0.845, mAP50 0.932, mAP50-95 0.739. Not a completed run.

### 17.6 Fruit-identity classifier — `results/fruit_id` (complete)

- Data: `prepared_fruit_id/` (3 classes, 3,753 / 875 / 883 images).
- Recipe: 10 epochs, warmup 3, batch 32, Adam lr 1e-3 (frozen) / 1e-4
  (fine-tune), class-weighted cross-entropy, seed 42, MobileNetV2 ImageNet
  pretrained.
- Validation accuracy curve: 0.979, 0.989, 0.990, 0.998, 0.997, 0.997,
  0.995, 1.000, 1.000, 0.999.
- Test (883 crops): accuracy 1.000, macro F1 1.000.
  - lychee: P 1.000 R 1.000 F1 1.000 (support 400)
  - mangosteen: P 1.000 R 1.000 F1 1.000 (support 400)
  - rambutan: P 1.000 R 1.000 F1 1.000 (support 83)
- Artifacts: `results/fruit_id/{confusion_matrix.png, training_curves.png,
  test_report.txt, history.json, best.pt}`.

---

## 18. Environment

- OS: Windows; shell: bash (Git Bash).
- GPU: NVIDIA GeForce GTX 1660, 6 GB (6,144 MiB) VRAM.
- Python 3.14.6; PyTorch 2.11.0+cu128 (CUDA 12.8); Ultralytics 8.4.227.
- Dependencies (requirements.txt): torch, torchvision, ultralytics, pillow,
  numpy, matplotlib, scikit-learn. Plus PyYAML (used by common.py).
- Working directory note: git requires `-c safe.directory=...` on this machine.
- A prior lychee run was executed on an RTX 3050 Laptop (6 GB) with PyTorch
  2.14.1+cu130 / Ultralytics 8.4.210; its log is `train_detect.log`.

---

## 19. Known issues and caveats

1. Multi-fruit and mangosteen-only runs are incomplete; do not quote partial
   metrics as final.
2. (resolved) Fruit-identity classifier trained; see Section 6.6 / 17.6.
3. Lychee test set is small (60 images / 1,614 instances) -> wide confidence
   intervals.
4. Single seed / single run; no variance across seeds or statistical tests.
5. Third-party datasets with export preprocessing (stretch to 640x640,
   auto-contrast) and 3x augmentation; mangosteen/rambutan splits inherited.
6. Class imbalance, especially rambutan (rambutan 629 vs. rambutan-peel 282).
7. Classifier trained on lychee crops only; not validated cross-fruit.
8. Lychee split is random, not held-out day (`--split date`); temporal
   generalisation unmeasured.
9. No baselines (YOLOv8s/m, EfficientNet) and no ablation of padding, class
   weights, or scene grouping.
10. Labels verified visually on preview grids; source annotation quality not
    independently audited.
11. `02_prepare.py --fruit` class-name bug (fixed): earlier prepared sets built
    with `--fruit` declared all model classes in `data.yaml` while containing
    images for only the selected fruit (e.g. `prepared_lychee` declares 5 classes
    but holds 3). The generator now filters class names to the selected fruits;
    legacy prepared folders may need a rebuild for a clean `data.yaml`.
12. `prepared_rambutan_detect` image filenames use a single `rambutan_detect_`
    prefix.
13. Ultralytics auto-creates `runs/` eval directories; some `results/*_test`
    folders are generated by `03_train_detect.py`.
14. The legacy 23,573-image rambutan disease dataset is no longer present in
    the working tree; `results/audit.csv` and `preview_rambutan_id*.jpg` are
    stale artifacts from it.

---

## 20. Quick reference: where things live

| Want | Location |
|---|---|
| Dataset registry | `datasets.yaml` |
| Shared helpers | `common.py` |
| Audit table | `results/audit.csv` |
| Label verification | `results/preview_<fruit>_id<id>.jpg` |
| Lychee detector weights | `results/lychee_yolov8n/weights/best.pt` |
| Lychee detector metrics | `results/lychee_yolov8n/test_metrics.json` |
| Lychee curves/CM | `results/lychee_yolov8n/results.png`, `confusion_matrix*.png`, `Box*_curve.png` |
| Rambutan detector weights | `results/rambutan_detect/weights/best.pt` |
| Rambutan detector metrics | `results/rambutan_detect/test_metrics.json` |
| Classifier report | `results/classifier/test_report.txt` |
| Classifier history | `results/classifier/history.json` |
| Classifier weights | `results/classifier/best.pt` |
| Fruit-identity artifacts | `results/fruit_id/{confusion_matrix.png, training_curves.png, test_report.txt, history.json, best.pt}` |
| Multi-fruit run (live) | `results/fruits_ripeness/results.csv` |
| Mangosteen run (partial) | `results/mangosteen_yolov8n/results.csv` |
| Training cheat sheet | `TRAINING.md` |
| Research dossier | `Info.md` (this file) |
