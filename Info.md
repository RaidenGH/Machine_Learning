# Project Information Dossier — Multi-Fruit Detection & Ripeness/Disease Grading

Everything needed to write the paper: datasets, methodology, exact training setup,
measured results, reproducibility commands, artifact locations, limitations, and a
suggested manuscript outline. All numbers below come from files in this repository
(`prepared*/summary.json`, `results/audit.csv`, `results/**/results.csv`,
`results/classifier/test_report.txt`, and the training logs).

---

## 1. Working title options

1. *A Unified YOLOv8 + MobileNetV2 Pipeline for Multi-Fruit Detection and Ripeness Grading: Lychee, Mangosteen and Rambutan*
2. *Scene-Aware Dataset Construction for Fruit Detection and Post-Harvest Disease Classification*
3. *From Tree to Grade: One Configurable Pipeline for Fruit Detection, Ripeness and Disease Recognition*

**One-sentence contribution.** A single configuration-driven pipeline that ingests
heterogeneous fruit datasets, performs leakage-free scene-aware splitting, trains a
multi-class YOLOv8 detector and a MobileNetV2 grader, and reports detection and
classification metrics, demonstrated on lychee ripeness detection (mAP50 0.906),
lychee ripeness classification (85.3% accuracy) and prepared mangosteen/rambutan sets.

---

## 2. Research objectives

1. Build one reusable pipeline for several tropical fruits instead of one bespoke
   model per fruit.
2. Detect fruit and grade ripeness/disease in a single pass where possible
   (detection classes encode ripeness).
3. Prevent data leakage from augmented copies and same-scene images across
   train/validation/test.
4. Quantify performance with standard detection (P, R, mAP50, mAP50-95) and
   classification (accuracy, per-class P/R/F1) metrics.

---

## 3. Datasets

### 3.1 Summary table

| Dataset | Images | Boxes | Classes | Split (train/val/test) | Source | License |
|---|---|---|---|---|---|---|
| Lychee (in-field RGB-D) | 605 | 14,204 fruit crops (1,614 test boxes) | 3: unripe, semi-ripe, ripe | 485 / 60 / 60 | Public RGB-D lychee dataset by Zhang et al. (2025) — verify full citation | See source |
| Mangosteen | 12,217 | 18,232 (ripe 12,445; unripe 5,787) | 2: ripe, unripe | 10,685 / 1,027 / 505 (kept from release) | Universe dataset `trunghaidn/mangosteen-9lgvd` | CC BY 4.0 |
| Rambutan | 23,573 | 66,344 (anthracnose 45,627; fruit-rot 12,290; powdery-mildew 8,427) | 3: anthracnose, fruit-rot, powdery-mildew | 20,622 / 1,969 / 982 (kept from release) | Universe dataset `macky/rambutan-3f26s` | CC BY 4.0 |

The two packaged datasets ship as YOLOv8-format exports:
- 3 augmented versions per source image (± horizontal/vertical flips, rotation
  ±15°, resize to 640×640 stretch, auto-orient/EXIF strip; rambutan additionally
  auto-contrast). Copies are grouped by the trailing copy index in filenames
  (`mangosteen_00042_01.jpg`), so all copies of one photo can be kept in one split.
- Boxes are already split in `train/valid/test`; the pipeline uses those splits
  (`split: keep`).

### 3.2 Lychee dataset layout

Raw layout supported by the code:
`<date>/detection/raw/full/{images,labels}` with date folders `250605`,
`250610_table`, `250611_rain`, `250612`. Image filename pattern:
`group<N>_img<M>_sim-<value>_<date>_rgb_<id>.jpg`; copies of the same scene share
the `groupN` prefix.

### 3.3 Class-ID mappings (`datasets.yaml`)

| Dataset | Raw ID | Canonical class |
|---|---|---|
| lychee | 0 / 1 / 2 | `lychee_unripe` / `lychee_semi-ripe` / `lychee_ripe` |
| mangosteen | 0 / 1 | `mangosteen_ripe` / `mangosteen_unripe` |
| rambutan | 0 / 1 / 2 | `rambutan_anthracnose` / `rambutan_fruit-rot` / `rambutan_powdery-mildew` |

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
- Mangosteen and rambutan: release splits kept (`split: keep`), since they are
  already leak-free by scene/copy.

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

Key design choices:
- One model per `model:` value in the config; classes are generated from the config,
  never hardcoded.
- Detection classes are namespaced `<fruit>_<grade>`, so one 5-class detector can
  serve lychee + mangosteen ripeness simultaneously.
- Crops are padded by 10% around each YOLO box for classification.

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
├── Info.md                    # this dossier
├── TRAINING.md                # training cheat sheet
├── requirements.txt
├── yolov8n.pt                 # COCO-pretrained YOLOv8n backbone
│
├── 250605/ 250610_table/ 250611_rain/ 250612/   # lychee raw date folders
│   └── detection/raw/full/{images,labels}
├── mangosteen/{train,valid,test}/{images,labels}  # packaged YOLOv8 export
├── rambutan/{train,valid,test}/{images,labels}    # packaged YOLOv8 export
│
├── prepared/                  # multi-fruit set (lychee + mangosteen, 5 classes)
│   ├── detection/{images,labels}/{train,val,test} + data.yaml
│   └── classification/{train,val,test}/<class>/
├── prepared_lychee/           # lychee-only set (3 classes)  [rebuild with --fruit lychee]
├── prepared_mangosteen/       # mangosteen-only set (2 classes)
├── prepared_rambutan/         # rambutan disease set (3 classes, detection only)
│
├── results/
│   ├── audit.csv, preview_*.jpg
│   ├── lychee_yolov8n/        # weights/best.pt, results.csv, plots, test_metrics.json
│   ├── lychee_yolov8n_test/   # held-out test visualisations
│   ├── fruits_ripeness/       # 5-class run (in progress)
│   ├── mangosteen_yolov8n/    # (if trained)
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
| Epochs | 80 (lychee run); 40 configured for multi-fruit run |
| Image size | 640 |
| Batch size | 16 |
| Workers | 0 (Windows) |
| Optimizer | auto (SGD), lr0 0.01, lrf 0.01 |
| Momentum / weight decay | 0.937 / 0.0005 |
| Warmup | 3 epochs |
| Patience | 30 |
| Seed / determinism | 42 / deterministic |
| Augmentation | HSV (h 0.015, s 0.7, v 0.4), fliplr 0.5, mosaic 1.0, erasing 0.4, translate 0.1, scale 0.5 |
| AMP | enabled |
| close_mosaic | 10 |
| GPU memory used | not recorded for this run |
| Training time | ~0.44 h (1,586 s) for 80 epochs |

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
AMP on, seed 42) from `prepared_lychee/detection` after the class-name fix in
`02_prepare.py` (3 classes). A prior run on an RTX 3050 Laptop (recorded in
`train_detect.log`) reported test P/R/mAP50/mAP50-95 = 0.817/0.856/0.909/0.757;
the difference is within run-to-run variance and both are retained for
comparison. The figures below are from the current run.

Validation (best epoch, 60 images, 1,571 instances):

| Class | Instances | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| all | 1,571 | 0.853 | 0.818 | 0.904 | 0.750 |
| unripe | 475 | 0.858 | 0.870 | 0.919 | 0.730 |
| semi-ripe | 415 | 0.832 | 0.737 | 0.866 | 0.737 |
| ripe | 681 | 0.870 | 0.847 | 0.928 | 0.784 |

Held-out test set (60 images, 1,614 instances):

| Class | Instances | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| all | 1,614 | 0.845 | 0.830 | 0.906 | 0.753 |
| unripe | 442 | 0.793 | 0.873 | 0.892 | 0.723 |
| semi-ripe | 550 | 0.861 | 0.742 | 0.884 | 0.739 |
| ripe | 622 | 0.879 | 0.875 | 0.941 | 0.797 |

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
`--workers 0`). As of the last poll it had completed 7/40 epochs with no OOM;
validation at epoch 7: P 0.761, R 0.705, mAP50 0.781, mAP50-95 0.573.
Final test metrics will be appended to `results/fruits_ripeness/test_metrics.json`
when the run finishes (estimated ~5–6 h total). The earlier aborted run's
epoch-1 numbers (P 0.576, R 0.666, mAP50 0.636, mAP50-95 0.435) are **not**
final and must not be reported.

### 6.4 Rambutan disease detector — not trained

The dataset is prepared (23,573 images, 3 disease classes, 66,344 boxes,
`prepared_rambutan/detection/data.yaml`) but no run exists in `results/`.
Image/label filenames now use a single `rambutan_` prefix (the doubled
`rambutan_rambutan_` prefix produced by the old `02_prepare.py` was removed
from both the existing files and the generator). Report as
prepared-but-not-yet-trained, or train before submission.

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

# 2. Build datasets (use --fruit for a single-fruit subset; class names now follow the filter)
python 02_prepare.py --model ripeness                 # lychee + mangosteen (5 classes)
python 02_prepare.py --model ripeness --fruit lychee  # lychee only (3 classes)
python 02_prepare.py --model rambutan-disease --out prepared_rambutan --no-crops

# 3. Train detectors
python 03_train_detect.py --data prepared/detection/data.yaml --epochs 80 --name lychee_yolov8n
python 03_train_detect.py --data prepared_rambutan/detection/data.yaml --epochs 40 --name rambutan_disease
# low-memory variant for the 5-class set on a 6 GB GPU:
python 03_train_detect.py --data prepared/detection/data.yaml --epochs 40 --batch 4 --imgsz 512 --name fruits_ripeness

# See TRAINING.md for the full cheat sheet (env check, monitoring, resume rules).

# 4. Train ripeness classifier (crops must contain only lychee folders for the 3-class result)
python 04_train_classify.py --data prepared/classification --epochs 10

# 5. Inference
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
| Dataset counts table | `results/audit.csv`, `prepared/summary.json`, `prepared_rambutan/summary.json` |
| Label mapping evidence | `results/preview_{lychee,mangosteen,rambutan}_id*.jpg` |
| Detection training curves | `results/lychee_yolov8n/results.png`, `results.csv` |
| PR / F1 / P / R curves | `results/lychee_yolov8n/Box*_curve.png` |
| Detection confusion matrices | `results/lychee_yolov8n/confusion_matrix{,_normalized}.png` |
| Test-set predictions | `results/lychee_yolov8n_test/val_batch*_{labels,pred}.jpg` |
| Classifier confusion matrix | `results/classifier/confusion_matrix.png` |
| Classifier curves | `results/classifier/training_curves.png` |
| Classifier report | `results/classifier/test_report.txt` |
| Classifier history | `results/classifier/history.json` |
| Raw training logs | `train_detect.log`, `train_classify.log`, `train_fruits_ripeness.log`, `train_fruits_ripeness_b4.log` |
| Trained weights | `results/lychee_yolov8n/weights/best.pt`, `results/classifier/best.pt` |

---

## 10. Limitations & threats to validity

1. **Multi-fruit model still running.** The combined lychee+mangosteen detector
   (32,378 crops, 5 classes) is training with a low-memory recipe (batch 4,
   imgsz 512); final metrics are not yet available. Only the lychee-only
   detector has final metrics.
2. **Rambutan not trained.** Disease recognition is prepared but unmeasured.
3. **Small lychee test set** (60 images, 1,614 instances), so detection confidence
   intervals are wide; report this explicitly.
4. **Single seed / single run** — no variance across seeds, no statistical tests.
5. **Third-party datasets** with export pre-processing (stretch to 640×640,
   auto-contrast) and 3× augmentation; results may not transfer to raw field
   imagery. Mangosteen/rambutan splits are inherited, not re-derived.
6. **Class imbalance**, especially rambutan (anthracnose ≈ 69% of boxes).
7. **Classifier trained on lychee crops only**; not validated cross-fruit.
8. **Random split for lychee**, not a held-out day (`--split date`), so temporal
   generalization is unmeasured.
9. **No comparison baselines** (e.g. YOLOv8s/m, EfficientNet) and no ablation of
   the padding, class weights, or scene grouping.
10. **Labels were verified visually** on preview grids, but annotation quality of
    the source datasets was not independently audited.
11. **`02_prepare.py --fruit` class-name bug (fixed).** Earlier prepared sets
    built with `--fruit` declared all model classes in `data.yaml` while
    containing images for only the selected fruit (e.g. `prepared_lychee` had 5
    class names but 3 classes of images). The generator now filters class names
    to the selected fruits; legacy prepared folders may need a rebuild for a clean
    `data.yaml`.

---

## 11. Suggested manuscript outline

1. **Abstract** — problem, pipeline, datasets, key numbers (mAP50 0.906 detection;
   85.3% classification).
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
5. **Results** — 6.1 and 6.2 tables/figures; 6.3–6.4 as partial/future results.
6. **Discussion** — semi-ripe ambiguity; crop-based vs detection-based grading;
   memory constraints of edge GPUs; dataset bias.
7. **Limitations** (Section 10).
8. **Conclusion & Future Work** — complete multi-fruit detector at reduced batch
   size, train rambutan, day-held-out evaluation, multi-seed variance, edge
   deployment benchmarks.
9. **Data Availability & Ethics** — see Section 12.

---

## 12. Data sources, attribution and licensing

The mangosteen and rambutan datasets are **third-party, CC BY 4.0** resources and
must be attributed in the paper (CC BY requires credit even after re-packaging):

- Mangosteen: "MangoSteen" dataset by `trunghaidn`, Universe
  (`universe.roboflow.com/trunghaidn/mangosteen-9lgvd`), 12,217 images, exported
  March 2024, CC BY 4.0.
- Rambutan: "Rambutan" dataset by `macky`, Universe
  (`universe.roboflow.com/macky/rambutan-3f26s`), 23,573 images, exported July
  2026, CC BY 4.0.
- Export preprocessing: auto-orient/EXIF strip, resize 640×640 stretch;
  rambutan also auto-contrast. Export augmentation: 3 versions/image (mangosteen:
  50% h-flip, brightness ±15%; rambutan: 50% h- and v-flip, rotation ±15°).

- Lychee: public RGB-D lychee dataset by Zhang et al. (2025) as cited in
  `README.md`; insert the exact bibliographic reference before submission.

> The original export READMEs were removed from the dataset folders; the credit and
> license information above is the record to cite. Do not claim the mangosteen and
> rambutan data as newly collected.

---

## 13. Quick facts

- Fruits: 3 (lychee, mangosteen, rambutan).
- Models: 2 trained (lychee ripeness detector, lychee ripeness classifier);
  1 in progress (multi-fruit ripeness detector); 1 prepared (rambutan disease
  detector).
- Total images across datasets: 36,395 (605 + 12,217 + 23,573).
- Total annotated boxes: 98,780 (14,204 lychee crops / 18,232 mangosteen / 66,344 rambutan).
- Best detection result: mAP50 0.906, mAP50-95 0.753 (lychee test; prior run
  0.909 / 0.757 on RTX 3050).
- Best classification result: 85.3% accuracy, macro F1 0.859 (lychee test).
- Seeds: 42 everywhere; deterministic training enabled.
- Code: 6 scripts + 1 YAML registry; no hardcoded fruit classes.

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

---

## 15. Audit results (from `results/audit.csv`)

Lychee is audited per date folder by `01_audit.py`; the released mangosteen and
rambutan exports are audited per split. Raw class ids differ per dataset and
were verified via `results/preview_<fruit>_id<id>.jpg`.

### Mangosteen (raw ids 0=ripe, 1=unripe)

| Split | Images | ripe (id 0) | unripe (id 1) |
|---|---|---|---|
| train | 10,685 | 10,957 | 5,064 |
| valid | 1,027 | 1,013 | 492 |
| test | 505 | 475 | 231 |
| TOTAL | 12,217 | 12,445 | 5,787 |

### Rambutan (raw ids 0=anthracnose, 1=fruit-rot, 2=powdery-mildew)

| Split | Images | anthracnose | fruit-rot | powdery-mildew |
|---|---|---|---|---|
| train | 20,622 | 39,423 | 10,777 | 7,361 |
| valid | 1,969 | 4,026 | 1,052 | 702 |
| test | 982 | 2,178 | 461 | 364 |
| TOTAL | 23,573 | 45,627 | 12,290 | 8,427 |

### Lychee (RGB-D, per date folder)

Raw class ids 0=unripe, 1=semi-ripe, 2=ripe. Per-date image/box counts are in
`results/audit.csv` (lychee rows were generated on the original machine and are
not in the current checkout's audit.csv, which only contains mangosteen and
rambutan). Lychee totals: 605 images, 14,204 boxes, 485/60/60 split.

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

### prepared_rambutan/ (rambutan disease, detection only)

- Classes (3): `rambutan_anthracnose, rambutan_fruit-rot, rambutan_powdery-mildew`
- Images: 20622/1969/982; crops: none (`--no-crops`).
- Filenames use a single `rambutan_` prefix (doubled prefix removed).

---

## 17. Training run history

### 17.1 Lychee ripeness detector — `results/lychee_yolov8n` (current)

- Data: `prepared_lychee/detection/data.yaml` (3 classes, 485/60/60 images)
- Hyperparameters: 80 epochs, batch 16, imgsz 640, AMP on, seed 42,
  `yolov8n.pt` backbone, patience 30.
- Training time: 1,586 s (~0.44 h); final val metrics P 0.853 / R 0.818 /
  mAP50 0.904 / mAP50-95 0.750.
- Test metrics (from `test_metrics.json`): P 0.8445, R 0.8299, mAP50 0.9058,
  mAP50-95 0.7529.
- Per-class test: unripe 0.793/0.873/0.892/0.723; semi-ripe 0.861/0.742/0.884/0.739;
  ripe 0.879/0.875/0.941/0.797 (P/R/mAP50/mAP50-95).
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
- Progress as of last poll (epoch 8/40): val P 0.764, R 0.753, mAP50 0.801,
  mAP50-95 0.579. Epoch 7 val: P 0.761, R 0.705, mAP50 0.781, mAP50-95 0.573.
- No OOM so far; estimated total ~5-6 h. Final `test_metrics.json` pending.
- Epoch-1 metrics from the aborted high-memory run (P 0.576, R 0.666, mAP50
  0.636, mAP50-95 0.435) are NOT final and must not be reported.

### 17.4 Mangosteen-only detector — `results/mangosteen_yolov8n` (partial)

- Data: `prepared_mangosteen/detection/data.yaml` (2 classes), 40 epochs,
  batch 4, imgsz 512.
- Stopped at epoch 5 (results.csv has 5 rows); val metrics at epoch 5:
  P 0.921, R 0.746, mAP50 0.837, mAP50-95 0.562. Not a completed run.

### 17.5 Rambutan disease detector — not trained

- Prepared (`prepared_rambutan/detection/data.yaml`, 3 classes, 23,573 images)
  but no run in `results/`.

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
2. Rambutan detector is prepared but untrained.
3. Lychee test set is small (60 images / 1,614 instances) -> wide confidence
   intervals.
4. Single seed / single run; no variance across seeds or statistical tests.
5. Third-party datasets with export preprocessing (stretch to 640x640,
   auto-contrast) and 3x augmentation; mangosteen/rambutan splits inherited.
6. Class imbalance, especially rambutan (anthracnose ~69% of boxes).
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
12. `prepared_rambutan` image filenames previously carried a doubled
    `rambutan_rambutan_` prefix; removed from both files and generator.
13. Ultralytics auto-creates `runs/` eval directories; some `results/*_test`
    folders are generated by `03_train_detect.py`.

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
| Classifier report | `results/classifier/test_report.txt` |
| Classifier history | `results/classifier/history.json` |
| Classifier weights | `results/classifier/best.pt` |
| Multi-fruit run (live) | `results/fruits_ripeness/results.csv`, `train_fruits_ripeness_b4.log` |
| Training cheat sheet | `TRAINING.md` |
| Research dossier | `Info.md` (this file) |
