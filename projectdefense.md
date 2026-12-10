# Project Defense Dossier — Multi-Fruit Detection and Grading

**Project:** Configurable YOLOv8 + MobileNetV2 pipeline for mangosteen, rambutan and avocado
**Repository:** `Machine_Learning` (branch `master`)
**Document purpose:** Everything needed to write, defend and publish. Every number below was read
from the artifact files in this checkout (`prepared*/summary.json`, `results/audit.csv`,
`results/**/results.csv`, `results/**/test_metrics.json`, `results/**/test_report.txt`, training
logs) — not copied from prose.

> **Read this first.** All four models now have completed, trustworthy held-out test results:
> rambutan and avocado (40/40 epochs), the 3-fruit identity classifier (10 epochs), and the
> **mangosteen detector, whose interrupted run was resumed and finished 40/40 on 10 December 2026**
> with a fresh test pass. Every number in this document is verified against files on disk (§12);
> the mangosteen figures quoted here come from the new `test_metrics.json`, not the stale one.

---

## 0. Status snapshot (December 2026)

| Model | Run directory | Epochs | Held-out test result | Status |
|---|---|---|---|---|
| Rambutan detector (2 classes) | `results/rambutan_detect/` | 40/40 | P 0.9457 · R 0.8614 · mAP50 **0.9024** · mAP50-95 **0.8542** | ✅ complete |
| Avocado disease detector (5 classes) | `results/avocado_detect/` | 40/40 | P 0.7595 · R 0.7381 · mAP50 **0.7913** · mAP50-95 **0.5359** | ✅ complete |
| Fruit-identity classifier (3 classes) | `results/fruit_id/` | 10/10 | accuracy **0.994** · macro F1 0.991 | ✅ complete |
| Mangosteen ripeness detector (2 classes) | `results/mangosteen_yolov8n/` | 40/40 | P 0.9475 · R 0.8615 · mAP50 **0.9266** · mAP50-95 **0.7505** | ✅ complete |
| Legacy multi-fruit detector (on-disk evidence) | `results/fruits_ripeness2/` | 40/40 | P 0.8374 · R 0.8080 · mAP50 0.8838 · mAP50-95 0.6901 | no longer used by the GUI; kept on disk, lychee output suppressed |

Desktop demo: `python 06_gui.py` (Tkinter, local only, dark inspector UI, drag-and-drop and
clipboard input — §3.5).

---

## 1. One-paragraph abstract (defense version)

Manual post-harvest inspection of tropical fruit is slow, subjective and inconsistent. This project
builds a **single configuration-driven pipeline** that ingests heterogeneous fruit datasets, performs
**scene-aware, leakage-free splitting**, crops every annotated fruit, trains **YOLOv8n detectors** and
**MobileNetV2 transfer-learning classifiers**, and reports standard detection and classification
metrics. It is demonstrated on three fruits — **mangosteen (ripeness), rambutan (whole fruit vs.
peel) and avocado (five post-harvest diseases)** — covering 19,754 images and 29,444 annotated boxes.
Completed held-out results are **mangosteen mAP50 0.9266** (mAP50-95 0.7505), **rambutan mAP50
0.9024** (mAP50-95 0.8542), **avocado mAP50 0.7913** (mAP50-95 0.5359), and a **3-fruit identity
classifier at 99.4 % accuracy** that routes each photo to the matching detector. The
engineering claim is **reuse**: adding a fruit means editing a YAML entry, not writing a new model.

**One-sentence contribution.** A reusable, declarative pipeline that turns any YOLO-format fruit
dataset into a leakage-free detection task whose class names carry the graded state, demonstrated on
three fruits with one codebase and an interactive local demo.

---

## 2. Problem statement and objectives

**Domain problem.** Market value and shelf life depend on the state of the fruit at packing:
mangosteen is graded by ripeness, rambutan by whole fruit vs. peel, and avocado by post-harvest
disease (anthracnose, cercospora spot, stem-end rot, sunblotch). All three are judged visually by
hand, which is fatiguing and grader-dependent.

**Technical problem.** Published fruit-vision work is usually one model per fruit, one class list per
script, with splits that mix augmented copies of the same photo across train and test — which
inflates reported accuracy.

**Objectives**

1. One reusable pipeline for several fruits instead of one bespoke model per fruit.
2. Encode the graded state in the detection class list (`mangosteen_ripe`, `avocado_anthracnose`) so
   detection and grading are one forward pass.
3. Prevent data leakage from augmented copies and same-scene photographs across train/validation/test.
4. Quantify performance with standard detection (P, R, mAP50, mAP50-95) and classification (accuracy,
   per-class P/R/F1, confusion matrix) metrics on held-out test splits.
5. Keep the whole thing reproducible on one 6 GB consumer GPU with a fixed seed.
6. Provide a usable local demo that needs no server, account or upload.

**Research questions**

- RQ1: Can one class namespace and one pipeline serve several fruits, including disease classes,
  without per-fruit code?
- RQ2: How well does YOLOv8n detect and grade fruit state in field/export imagery?
- RQ3: How much do scene-aware splits and no on-disk augmentation change the honesty of the numbers?

---

## 3. System architecture

### 3.1 Scripts (8 Python files + 1 YAML registry)

| File | Role | Key behaviour |
|---|---|---|
| `datasets.yaml` | Declarative registry | root, layout, label map, split mode, scene grouping, target model |
| `common.py` | Shared library | config validation, sample discovery, YOLO label I/O, padded box cropping, canonical class naming, scene keys |
| `01_audit.py` | Dataset audit | per-scene image/box counts, `results/audit.csv`, `preview_<fruit>_id<n>.jpg` label grids |
| `02_prepare.py` | Dataset builder | `detection/{images,labels}/{train,val,test}` + `data.yaml`, `classification/<split>/<class>/`, `summary.json` |
| `03_train_detect.py` | YOLOv8n training | trains, then `best.val(split='test')` → `test_metrics.json`; `--resume` continues from `last.pt` |
| `04_train_classify.py` | MobileNetV2 training | frozen-backbone warm-up, then fine-tune; report, history, plots; also trains the identity model |
| `05_predict.py` | CLI inference | `--mode classify` (softmax) or `--mode detect` (annotated image); hides retired classes |
| `06_gui.py` | Desktop demo | Tkinter inspector: file dialog, drag-and-drop, clipboard paste, Auto detector routing, annotated boxes, results panel |
| `merge_to_fruit_id.py` | Identity-set builder | collapses `<fruit>_<state>` folders into `<fruit>` classes, with train/eval caps and aliases |

### 3.2 Data flow

```
raw datasets ──► 01_audit.py ──► audit.csv + preview grids (verify id→class mapping)
                     │
                     ▼
              datasets.yaml (id→label, split mode, group, model)
                     │
                     ▼
              02_prepare.py ──► detection/ (YOLO) + classification/ (crops) + summary.json
                     │
        ┌────────────┴─────────────┐
        ▼                          ▼
03_train_detect.py         04_train_classify.py
(YOLOv8n, P/R/mAP)         (MobileNetV2, acc/F1)
        │                          │
        │                  merge_to_fruit_id.py ──► prepared_fruit_id
        │                          │                  └─► identity classifier
        └────────────┬─────────────┘
                     ▼
        05_predict.py  /  06_gui.py
        (boxes + state)    (Auto: identity → matching detector)
```

### 3.3 Design decisions worth defending

**a. Declarative configuration over code duplication.** `common.py::class_names` generates the class
list from the registry; `label_map` maps each dataset's own class ids to canonical
`<fruit>_<state>` names. Consequence: a 2-class mangosteen model, a 2-class rambutan model and a
5-class avocado model come from the *same* code and differ only in which fruits are selected.

**b. Namespaced classes instead of many heads.** One detector outputs `mangosteen_ripe` and
`mangosteen_unripe` side by side, and the avocado model outputs its five diseases the same way.
Detection and grading are therefore one task, not two chained models, which avoids cascading errors
and halves inference cost.

**c. Scene-aware splitting.** `02_prepare.py::split_samples` splits by **scene key**, not by image:
`group: none` (image stem — groups `_01`, `_02` augmented copies of one photo), `folder`, or `date`.
Whole groups go into one split. This is the methodological contribution that most directly
distinguishes the work from a naive `train_test_split` on image files.

**d. Online augmentation only.** No augmented JPEGs are ever written to disk; Ultralytics and
torchvision apply flips/HSV/rotation/mosaic during training. This removes the most common source of
near-duplicate leakage in agricultural datasets.

**e. Padding for crops.** Crops use a 10 % box-relative pad (`common.py::crop_box`) so classifiers
see boundary context (colour change at the calyx/skin edge) rather than a tight inner patch. Crops
smaller than `--min-crop 24` px are dropped; that is why a prepared set can have slightly fewer crops
than annotated boxes (e.g. avocado 10,290 crops from 10,301 boxes).

**f. Determinism.** Seed 42 in the splitter, in Ultralytics (`seed=42`, `deterministic=True`) and in
torch/NumPy. Hyperparameters are persisted by Ultralytics to `results/<run>/args.yaml`.

**g. One fruit per model.** Rambutan and avocado each get their own detector rather than being merged
into one 9-class model, because their label spaces are unrelated (fruit part vs. disease) and their
class counts are lopsided. Merging is supported by the registry but was not used.

**h. Identity classifier as a router.** Different fruits share no visual class space, so a single
detector would have to learn an ever-growing, unbalanced label set. Instead a small 3-class
MobileNetV2 decides *which fruit* the photo shows, and only that fruit's detector runs. This is what
makes "one pipeline, several fruits" work without cross-fruit false labels.

**i. Local-only demo.** The GUI loads weights from `results/` and runs inference on the machine; it
has no network calls, no telemetry and no upload path, which matters for a farm/packhouse setting.

### 3.4 Configuration schema (`datasets.yaml`)

| Field | Values | Meaning |
|---|---|---|
| `root` | path | dataset folder, relative to the YAML or absolute |
| `layout` | `lychee_raw` \| `yolo` | `yolo` = any folder named `images` with a sibling `labels`; `lychee_raw` = the older `<date>/detection/raw/full/{images,labels}` layout |
| `labels` | `{raw_id: name}` | dataset-specific class id → state name |
| `split` | `auto` \| `keep` | re-split by scene, or trust the dataset's own train/valid/test |
| `group` | `none` \| `folder` \| `date` | what counts as one scene when splitting |
| `model` | `ripeness` \| `rambutan-detect` \| `avocado-detect` | which trained model this fruit belongs to |

Current registry contents:

| Fruit | Root | Label map | Split | Group | Model |
|---|---|---|---|---|---|
| mangosteen | `mangosteen` | `0: ripe, 1: unripe` | `keep` | `none` | `ripeness` |
| rambutan_detect | `rambutan_detect` | `0: rambutan, 1: rambutan-peel` | `keep` | `none` | `rambutan-detect` |
| avocado | `avocado` | `0: anthracnose, 1: cercospora-spot, 2: healthy, 3: stem-end-rot, 4: sunblotch` | `keep` | `folder` | `avocado-detect` |

The retired `lychee` entry is kept commented out in `datasets.yaml` so the old 605 photos,
`prepared_lychee/` and `results/lychee_*` remain reproducible without contributing to the current
fruit set.

### 3.5 Desktop application (`06_gui.py`)

**Purpose.** A local inspector so a user can photograph/select a fruit photo and see the boxes,
fruit, state and confidence — no server or upload.

**Layout (1280×820 default, 1080×680 minimum).**

| Region | Contents |
|---|---|
| Header | Product name, one-line description, coloured chips for the fruits this build supports |
| Left rail — PHOTO | `Open photo` and `Paste` buttons, current file name / dimensions, or "From clipboard" |
| Left rail — ACTION | Primary `Analyze photo` button (disabled until an image is loaded; shows "Analyzing..." while running) |
| Left rail — SETTINGS | Mode dropdown, confidence slider (0.05–0.90, default 0.25) with live value |
| Left rail — MODELS | Readiness of each weight file (`ready` / `missing`) |
| Centre stage | Dark 1-px-framed canvas; empty state; photo re-fits on window resize |
| Results panel | Live count chip (`idle`/`ready`/`running`/`N found`/`none`/`error`) and scrollable analysis text |
| Status bar | Coloured state dot (idle/working/success/error), one-line result, local-only note |

**Input methods**

1. **File dialog** — `Open photo` (or Ctrl+O).
2. **Drag and drop** — a photo dragged from Explorer onto the window; the stage border turns accent
   purple while dragging over it. Multiple dropped files and paths containing spaces are handled
   (`root.tk.splitlist`); the first image wins; non-image drops produce a status message.
3. **Clipboard** — `Paste` (or Ctrl+V). Accepts a copied image/screenshot, or files copied in
   Explorer (uses the first image). Empty clipboard or a clipboard with no image shows a clear
   status message.

Drag-and-drop uses **`tkinterdnd2` (TkDND plugin, 0.7.0)**, which is declared in
`requirements.txt`. The import is optional: without it the window still opens, file dialog and
clipboard paste still work, and only OS drag-and-drop is unavailable.

**Modes and detector routing**

| Mode | Detector used | Notes |
|---|---|---|
| `Auto (fruit + state)` | identity classifier → matching detector | `mangosteen` → `results/mangosteen_yolov8n/`; `rambutan` → `rambutan_detect`; `avocado` → `avocado_detect`; the legacy `fruits_ripeness2` weights are only a fallback |
| `Mangosteen ripeness` | `results/mangosteen_yolov8n/` | explicit mode, no identity step |
| `Rambutan only` | `results/rambutan_detect/` | |
| `Avocado disease` | `results/avocado_detect/` | offered only when its weights exist |

Inference settings: `imgsz=640`, confidence from the slider, YOLO defaults otherwise. If the fruit is
recognised but its detector file is missing, the photo is still named and the result says no
individual fruit was outlined (it is **not** re-labelled by a different fruit's model).

**Class suppression.** Old checkpoints carry a retired `lychee` class (`fruits_ripeness2`, the legacy
classifier, `lychee_yolov8n`). The GUI and `05_predict.py` drop any prediction whose class starts
with `lychee`, so it is never drawn, named or counted. The current identity model has no lychee class.

**Runtime behaviour**

- The photo is scaled to fit the stage and **re-fitted after a 140 ms debounce** when the window is
  resized, so text/boxes stay crisp instead of stretching.
- An analysis is pinned to the image it started with; if the user loads another photo mid-run, the
  stale result is discarded rather than drawn on the new photo.
- First use loads a model lazily (a few seconds); subsequent runs reuse the cached YOLO/MobileNet
  objects.
- Errors (missing weights, unreadable file, model failure) appear in the results panel and status bar
  instead of crashing the window.
- Model readiness in the rail reflects actual files on disk; the Avocado mode appears only when its
  weights exist.

---

## 4. Datasets

### 4.1 Master table

| Dataset | Images | Annotated boxes | Classes | Split (train/val/test) | Source | Licence |
|---|---|---|---|---|---|---|
| Mangosteen | 12,217 | 18,232 (ripe 12,445; unripe 5,787) | 2: ripe / unripe | 10,685 / 1,027 / 505 (inherited) | Roboflow `trunghaidn/mangosteen-9lgvd` | CC BY 4.0 |
| Rambutan (merged) | 647 | 911 (rambutan 629; peel 282) | 2: rambutan / rambutan-peel | 519 / 63 / 65 (inherited) | `tes-4ynfo/deteksi-rambutan` (20) + `vietnamese-fruit-dectection-xi3gb/rambutan-detection-single-object` (627) | CC BY 4.0 |
| Avocado | 6,890 | 10,301 (anthracnose 3,492; cercospora spot 2,727; healthy 2,897; stem-end rot 21; sunblotch 1,164) | 5 diseases | 6,081 / 541 / 268 (inherited) | Roboflow `yaiinternsproject/avocado-foo4c` v1 | CC BY 4.0 |
| **Total** | **19,754** | **29,444** | | | | |

Counts verified on disk with `01_audit.py` (`results/audit.csv`).

### 4.2 Mangosteen — per-split composition

| Split | Images | ripe (id 0) | unripe (id 1) |
|---|---|---|---|
| train | 10,685 | 10,957 | 5,064 |
| valid | 1,027 | 1,013 | 492 |
| test | 505 | 475 | 231 |
| **TOTAL** | **12,217** | **12,445** | **5,787** |

Class imbalance ≈ 2.15 : 1 (ripe : unripe).

### 4.3 Rambutan — per-split composition

| Split | Images | rambutan | rambutan-peel |
|---|---|---|---|
| train | 519 | 519 | 234 |
| valid | 63 | 51 | 24 |
| test | 65 | 59 | 24 |
| **TOTAL** | **647** | **629** | **282** |

Class imbalance ≈ 2.23 : 1, and a small test split (65 images / 83 boxes) — report as a limitation.

### 4.4 Avocado — per-split composition

| Split | Images | anthracnose | cercospora-spot | healthy | stem-end-rot | sunblotch |
|---|---|---|---|---|---|---|
| train | 6,081 | 3,060 | 2,397 | 2,574 | 21 | 1,080 |
| valid | 541 | 299 | 216 | 220 | 0 | 58 |
| test | 268 | 133 | 114 | 103 | 0 | 26 |
| **TOTAL** | **6,890** | **3,492** | **2,727** | **2,897** | **21** | **1,164** |

`stem-end-rot` occurs only in the training split (21 boxes), so its held-out score is undefined.
Report the class as "insufficient data" rather than inventing a number.

### 4.5 Class-ID mappings (must appear in the paper)

| Dataset | Raw id | Canonical class |
|---|---|---|
| mangosteen | 0 / 1 | `mangosteen_ripe` / `mangosteen_unripe` |
| rambutan_detect | 0 / 1 | `rambutan_detect_rambutan` / `rambutan_detect_rambutan-peel` |
| avocado | 0 / 1 / 2 / 3 / 4 | `avocado_anthracnose` / `avocado_cercospora-spot` / `avocado_healthy` / `avocado_stem-end-rot` / `avocado_sunblotch` |

**The same raw id means different things in different datasets** (id 0 is `ripe` for mangosteen but
`anthracnose` for avocado). Mappings were confirmed visually on
`results/preview_<fruit>_id<n>.jpg`, and this figure set is the evidence to cite.

### 4.6 Third-party export preprocessing (declare it)

- **Mangosteen**: 3 augmented versions per source photo (50 % h-flip, brightness ±15 %), resize to
  640×640 **stretch**, auto-orient/EXIF strip.
- **Rambutan 627-image export**: auto-orient, resize to 416×416 stretch, 3 augmented versions
  (50 % h-flip, 90° rotations, ±25° rotation).
- **Avocado**: exported 25 Jul 2025, auto-orient/EXIF strip, resize to 640×640 **stretch**,
  3 augmented versions (50 % h-flip, 90° rotations, Gaussian blur 0–2.5 px, salt-and-pepper noise
  on 1.5 % of pixels).
- Export READMEs are kept in `avocado/README.roboflow.txt` and `avocado/README.dataset.txt`.
  **Do not claim these datasets as newly collected.**

### 4.7 Prepared detection/classification sets (from `prepared*/summary.json`)

| Prepared set | Model | Classes | Images (train/val/test) | Crops |
|---|---|---|---|---|
| `prepared_mangosteen/` | ripeness | 2 | 10,685 / 1,027 / 505 | **18,174** (ripe 12,390; unripe 5,784) |
| `prepared_rambutan_detect/` | rambutan-detect | 2 | 519 / 63 / 65 | **911** (rambutan 629; peel 282) |
| `prepared_avocado/` | avocado-detect | 5 | 6,081 / 541 / 268 | **10,290** (anthracnose 3,491; cercospora 2,727; healthy 2,896; sunblotch 1,155; stem-end-rot 21) |

`skipped_boxes` is empty in every prepared set — no annotation was silently dropped. The small
box-vs-crop differences come from the 24 px minimum crop size.

### 4.8 Fruit-identity set (`prepared_fruit_id/`, from `summary.json`)

Built by merging the three prepared classification folders, collapsing states into fruits
(`rambutan_detect` aliased to `rambutan`), then capping:

| Split | avocado | mangosteen | rambutan | Total |
|---|---|---|---|---|
| train (cap 1,500/fruit) | 1,500 | 1,500 | 753 | **3,753** |
| val (cap 400/fruit) | 400 | 400 | 75 | **875** |
| test (cap 400/fruit) | 376 | 400 | 83 | **859** |

Rambutan has only 753 train crops available (rambutan + rambutan-peel boxes from the 647-image
dataset), which is why it is below the 1,500 cap. This small class is also the hardest (F1 0.982).

---

## 5. Methodology detail

### 5.1 Leakage control (the methodological contribution)

1. **Scene grouping.** `group: none` groups by image stem (catches `_01`/`_02` augmented copies);
   `group: folder` groups by the folder holding `images/`; `group: date` groups by the nearest
   `<date>` folder. Whole groups are assigned to one split.
2. **No on-disk augmentation.** Only originals are copied into `prepared*/detection/images/`.
3. **Inherited splits where they are already leak-free.** All three current datasets use `split: keep`
   because their exports are already grouped by scene/copy.
4. **Ratio and seed.** Random split with `test_frac = 0.1`, `val_frac = 0.1`, `seed = 42`.
5. **Stricter alternative.** `--split date` holds out a whole capture day; it is supported but only
   meaningful for date-organised datasets, so it is listed as future work.

### 5.2 Detection training (`03_train_detect.py`)

| Hyperparameter | Value (from `args.yaml`) |
|---|---|
| Architecture | YOLOv8n, COCO-pretrained `yolov8n.pt` |
| Params / FLOPs | 3,133,193 parameters, 73 layers, 8.6 GFLOPs |
| Epochs | 40 |
| Image size / batch | 640 / 16 (rambutan); 512 / 4 (mangosteen); 512 / 8 (avocado) |
| Workers | 0 (Windows) |
| Optimizer | auto → SGD; `lr0 0.01`, `lrf 0.01` |
| Momentum / weight decay | 0.937 / 0.0005 |
| Warm-up / patience | 3 / 30 |
| Seed / determinism | 42 / deterministic |
| Augmentation | mosaic 1.0, HSV (h .015, s .7, v .4), h-flip 0.5, erasing 0.4, translate 0.1, scale 0.5 |
| close_mosaic | 10 |

After training the script always evaluates `best.pt` once on `split='test'`, saving plots to
`results/<name>_test/` and metrics to `results/<name>/test_metrics.json`.

### 5.3 Classification training (`04_train_classify.py`)

| Hyperparameter | Value |
|---|---|
| Architecture | MobileNetV2, ImageNet-pretrained |
| Input | 224×224, ImageNet mean/std normalisation |
| Batch | 32 |
| Optimiser | Adam, lr 1e-3 with backbone **frozen** (epochs 1–3), lr 1e-4 fine-tune |
| Loss | class-weighted cross-entropy, weights = inverse frequency |
| Epochs | 10 |
| Augmentation | h-flip, v-flip, rotation ±25°, colour jitter (brightness/contrast 0.3, saturation 0.2, **hue kept**) |
| Checkpointing | best validation accuracy; one final test pass |
| Seeds | torch/NumPy 42 |

**Why hue is excluded from jitter** is a good defense answer: ripeness and disease expression are
largely colour phenomena, so jittering hue would teach invariance to the very signal being graded.

**Identity model specifics.** Same recipe, trained on `prepared_fruit_id` (3 classes). It exists only
to choose a detector; it is not a grading model. Rebuild it whenever the fruit set changes.

### 5.4 Evaluation methodology

- **Detection:** precision, recall, mAP@0.5, mAP@0.5:0.95 (Ultralytics `model.val`) on a held-out
  test split, after selecting the best checkpoint on validation.
- **Classification:** accuracy, per-class and macro/weighted precision, recall, F1, support, and a
  confusion matrix; best checkpoint by validation accuracy, single final test evaluation.
- **Integrity:** scene/copy grouping, online-only augmentation, no test data in training.
- **Reproducibility:** fixed seeds, deterministic flag, saved `args.yaml`, saved `results.csv`.

---

## 6. Results (from artifact files)

### 6.1 Rambutan detector — YOLOv8n, 40 epochs ✅ complete

Data: `prepared_rambutan_detect/detection` (2 classes, 519/63/65 images, 911 boxes). Recipe: batch 16,
imgsz 640, AMP, seed 42.

Held-out test set — 65 images / 83 boxes (`results/rambutan_detect/test_metrics.json`):

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.9457 | 0.8614 | **0.9024** | **0.8542** |

Last validation epoch (epoch 40) reached P 0.963 / R 0.951 / mAP50 0.990 / mAP50-95 0.948. The gap
to the test figures is a sampling effect of a 65-image test split and should be disclosed, not hidden
— it is the honest reason the headline number is 0.90 and not 0.99.

### 6.2 Mangosteen ripeness detector — YOLOv8n, 40 epochs ✅ complete

Data: `prepared_mangosteen/detection` (2 classes, 10,685 / 1,027 / 505 images, 18,174 crops).
Recipe: batch 4, imgsz 512, workers 0. The run stopped at epoch 26 and was resumed with `--resume`
from `weights/last.pt`, which restored the original schedule; the last 14 epochs continued from the
saved checkpoint, so the run is one continuous 40-epoch schedule, not two short runs.

Held-out test set, 505 images (`results/mangosteen_yolov8n/test_metrics.json`):

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.9475 | 0.8615 | **0.9266** | **0.7505** |

Validation at epoch 40 reached P 0.944 / R 0.876 / mAP50 0.938 / mAP50-95 0.771 — also the best
epoch by mAP50-95, so the checkpoint taken into the test pass is the strongest one. The val→test gap
is about 0.01 mAP50, the smallest of the three detectors and consistent with a 505-image test split.
Both the GUI's explicit "Mangosteen ripeness" mode and Auto now use these weights; the legacy
multi-fruit checkpoint is no longer referenced by the app (§6.6).

### 6.3 Avocado disease detector — YOLOv8n, 40 epochs ✅ complete

Data: `prepared_avocado/detection` (5 classes, 6,081 / 541 / 268 images, 10,290 crops). Recipe:
batch 8, imgsz 512, workers 0, run `avocado_detect`.

Held-out test set, 268 images (`results/avocado_detect/test_metrics.json`):

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.7595 | 0.7381 | **0.7913** | **0.5359** |

`stem-end-rot` has 21 train boxes and none in test, so it has no per-class test score. Validation at
epoch 40 reached P 0.703 / R 0.740 / mAP50 0.734 / mAP50-95 0.497 — close to test, so there is no
large val/test gap to explain here.

### 6.4 Fruit-identity classifier — MobileNetV2, 10 epochs ✅ complete

Data: `prepared_fruit_id` (3 classes, 3,753 / 859 crops; §4.8). Same classification recipe as §5.3.

Held-out test set — 859 crops (`results/fruit_id/test_report.txt`):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| avocado | 1.000 | 0.987 | 0.993 | 376 |
| mangosteen | 0.995 | 1.000 | 0.998 | 400 |
| rambutan | 0.965 | 1.000 | 0.982 | 83 |
| **accuracy** | | | **0.994** | 859 |
| macro avg | 0.987 | 0.996 | 0.991 | 859 |

**Why this model exists.** A 30-image spot check showed the *previous* identity checkpoint (classes
lychee/mangosteen/rambutan, no avocado) read avocado photos as mangosteen 27/30 and rambutan 3/30.
Training a threshold for the avocado detector instead was ruled out: its top-box confidence on
mangosteen negatives (median 0.757, max 0.831) was statistically indistinguishable from real avocado
(median 0.772, min 0.143). The retrained 3-class identity model reaches 98.7 % recall on avocado
test crops (371/376) at 100 % precision, so Auto routing is driven by a model that actually knows
the avocado class.

### 6.5 Summary table for the paper

| Model | Task | Classes | Data (test) | mAP50 | mAP50-95 | P | R | Status |
|---|---|---|---|---|---|---|---|---|
| Rambutan (YOLOv8n) | detect + part | 2 | 65 img / 83 boxes | **0.9024** | **0.8542** | 0.9457 | 0.8614 | ✅ |
| Mangosteen (YOLOv8n) | detect + grade | 2 | 505 img | **0.9266** | **0.7505** | 0.9475 | 0.8615 | ✅ |
| Avocado (YOLOv8n) | detect disease | 5 | 268 img | 0.7913 | 0.5359 | 0.7595 | 0.7381 | ✅ |
| Fruit identity (MobileNetV2) | classify fruit | 3 | 859 crops | — | — | acc 0.994 | — | ✅ |

For reference, the validation curves and confusion matrices for every completed run are in
`results/<run>/`; the held-out test visualisations are in `results/<run>_test/`.

### 6.6 Legacy artifacts kept on disk (not part of the reported results)

| Artifact | What it is | Numbers | Status |
|---|---|---|---|
| `results/fruits_ripeness2/` | 5-class YOLOv8n (3 lychee + 2 mangosteen ripeness) | P 0.8374 · R 0.8080 · mAP50 0.8838 · mAP50-95 0.6901 (test) | Retired from the GUI; lychee output hidden |
| `results/lychee_yolov8n/` | 3-class lychee ripeness detector | P 0.817 · R 0.856 · mAP50 0.909 · mAP50-95 0.757 (test) | Retired fruit; not part of the current project |
| `results/classifier/` | MobileNetV2 ripeness classifier (lychee) | 85.3 % accuracy, macro F1 0.859 | Retired |
| `results/fruits_ripeness/` | Interrupted 5-class multi-fruit run (lychee + mangosteen) | — | Stopped at epoch 37; no final test pass |
| `results/fruit_id_legacy_lychee/` | Previous identity model (lychee/mangosteen/rambutan) | — | Superseded by `results/fruit_id/` |

The GUI and CLI suppress the retired `lychee` class, so none of it can leak into the demo output.

---

## 7. Hardware, software and environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1660, 6 GB (6,144 MiB) |
| OS | Windows, shell Git Bash |
| Python | 3.14.6 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8) |
| Ultralytics | 8.4.227 |
| Other libraries | torchvision, Pillow 12.3.0, NumPy, Matplotlib, scikit-learn, PyYAML, tkinterdnd2 0.7.0 |
| Working directory | `D:\Project\Machine_Learning\Machine_Learning` |

`requirements.txt` pins nothing — for publication, pin exact versions, otherwise the reported numbers
may not reproduce.

**Memory note to defend:** the mangosteen and avocado runs fit in 6 GB only at batch 4–8 / 512 px;
batch 16 / 640 px exhausted VRAM on the larger sets (one earlier multi-fruit run died with an
OpenCV `OutOfMemoryError`). Ultralytics also auto-scales `nbs=64` gradient accumulation, so effective
batch differs from nominal batch. The avocado run was resumed from `last.pt` after an interruption
and completed 40/40.

---

## 8. Reproducibility

```bash
pip install -r requirements.txt

python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"

# 1. Audit + visual label verification
python 01_audit.py --preview

# 2. Build datasets (each call deletes and recreates --out)
python 02_prepare.py --model ripeness --fruit mangosteen --out prepared_mangosteen
python 02_prepare.py --model rambutan-detect --out prepared_rambutan_detect
python 02_prepare.py --model avocado-detect --out prepared_avocado

# 3. Train detectors (always use a fresh --name; exist_ok=True overwrites)
python 03_train_detect.py --data prepared_rambutan_detect/detection/data.yaml --epochs 40 --batch 16 --imgsz 640 --name rambutan_detect
python 03_train_detect.py --data prepared_mangosteen/detection/data.yaml --epochs 40 --batch 4 --imgsz 512 --name mangosteen_yolov8n
python 03_train_detect.py --data prepared_avocado/detection/data.yaml --epochs 40 --batch 8 --imgsz 512 --name avocado_detect

# 4. Train a crop classifier (one --out per dataset)
python 04_train_classify.py --data prepared_avocado/classification --epochs 10 --out results/avocado_cls

# 5. Build + train the 3-fruit identity classifier used by the GUI
python merge_to_fruit_id.py --src prepared_mangosteen/classification prepared_rambutan_detect/classification prepared_avocado/classification --out prepared_fruit_id --max-per-class 1500
python 04_train_classify.py --data prepared_fruit_id --epochs 10 --out results/fruit_id

# 6. Inference / demo
python 05_predict.py --mode detect --image photo.jpg --weights results/rambutan_detect/weights/best.pt
python 06_gui.py
```

**Reproduction caveats to state honestly**

- `02_prepare.py` deletes `--out` first, so re-running is destructive to that folder only.
- `03_train_detect.py` exposes `--resume` (continues from `results/<name>/weights/last.pt`).
- Ultralytics writes extra eval runs to `runs/`; `results/<name>_test/` is what the script generates.
- A run that was interrupted leaves `results.csv` rows but an untrustworthy or stale
  `test_metrics.json`. Check the last epoch number before quoting anything.
- `merge_to_fruit_id.py` rebuilds `prepared_fruit_id` from scratch; retrain `results/fruit_id`
  afterwards whenever a source classification set changes.

---

## 9. Artifact map — figures and tables for the manuscript

| Paper item | File |
|---|---|
| Dataset counts table | `results/audit.csv`, `prepared*/summary.json` |
| Label-mapping evidence figure | `results/preview_{mangosteen,rambutan_detect,avocado}_id<n>.jpg` |
| Rambutan curves | `results/rambutan_detect/results.png`, `results.csv` |
| Rambutan PR / F1 / P / R curves | `results/rambutan_detect/Box{P,R,F1,PR}_curve.png` |
| Rambutan confusion matrices | `results/rambutan_detect/confusion_matrix{,_normalized}.png` |
| Rambutan test predictions | `results/rambutan_detect_test/val_batch*_{labels,pred}.jpg` |
| Mangosteen curves (partial) | `results/mangosteen_yolov8n/*` |
| Avocado curves / CM / predictions | `results/avocado_detect/*`, `results/avocado_detect_test/*` |
| Identity classifier report / CM / curves | `results/fruit_id/{test_report.txt,confusion_matrix.png,training_curves.png,history.json}` |
| Trained weights | `results/rambutan_detect/weights/best.pt`, `results/mangosteen_yolov8n/weights/best.pt`, `results/avocado_detect/weights/best.pt`, `results/fruit_id/best.pt` |
| Retired models (do not cite as results) | `results/fruits_ripeness2/`, `results/lychee_yolov8n/`, `results/classifier/`, `results/fruit_id_legacy_lychee/` |
| Raw logs | `train_rambutan.log`, `train_mangosteen_clean.log`, `prep_*.log`, `merge_prep.log` |
| Demo (supplementary material) | `06_gui.py` (screenshots can be regenerated by running it) |

**Figure/table checklist:** (1) dataset table, (2) per-class composition tables, (3) label preview
grid, (4) pipeline diagram, (5) training curves per model, (6) PR curves, (7) confusion matrices,
(8) test-metric summary table, (9) qualitative predictions, (10) failure-case figure.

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
- **Avocado** — "avocado" v1 by `yaiinternsproject`, Roboflow Universe
  (`universe.roboflow.com/yaiinternsproject/avocado-foo4c`), 6,890 images, exported 25 July 2025,
  **CC BY 4.0**. Classes: anthracnose, cercospora spot, healthy, stem end rot, sunblotch.

CC BY requires attribution even after re-packaging. Keep the licence statement in the data
availability section. No human-subject data and no personal images — say so explicitly.

---

## 11. Limitations and threats to validity (write these before the panel finds them)

1. **The identity router has a domain gap on real-world photos.** Its 99.4 % test accuracy is on
   dataset crops. On three real photos (hand-held cut fruit, fruits on a wooden table, fruits on
   wood) it classified two of three correctly: the hand-held cut fruit was read as rambutan
   (97.8 %) and the table shot as avocado (92.5 %), while 45/45 random dataset crops were right.
   Multi-crop averaging did not fix this (2/3, and it cost one dataset crop). Auto mode is therefore
   reliable on dataset-style images but can hand a real photo to the wrong detector; the explicit
   modes avoid it. The fix is real-world training photos, not more epochs.
2. **Small test splits.** Rambutan 65 images / 83 boxes; avocado 268 images with **zero**
   `stem-end-rot` examples. Wide confidence intervals, no bootstrap CI reported.
3. **Single seed, single run.** No variance across seeds, no significance tests — the most likely
   methodological criticism.
4. **No baselines.** No YOLOv8s/m, no Faster R-CNN, no EfficientNet/ResNet classifier, no comparison
   to published fruit-detection numbers.
5. **No ablations.** The contributions — 10 % crop padding, class-weighted loss, scene grouping,
   warm-up freezing — are asserted, not measured.
6. **Inherited splits.** All three datasets use the exporters' train/valid/test folders. If an export
   leaked, this project inherits the leak.
7. **Stretch preprocessing.** 640×640 / 416×416 stretch resizing plus 3× export augmentation mean the
   models see pre-warped, pre-degraded imagery; transfer to raw phone/camera photos is unmeasured.
8. **Class imbalance and a rare class.** Mangosteen 2.15:1, rambutan 2.23:1, avocado strongly
   imbalanced with `stem-end-rot` at 21 boxes (train only). Detection loss is unweighted, so rare
   classes are under-optimised.
9. **Validation–test gap.** Rambutan fell from mAP50 0.990 (val) to 0.902 (test) on 63 vs 65 images;
   do not quote validation numbers as results.
10. **Source annotation quality not independently audited.** Labels were verified visually on preview
    grids; no inter-annotator agreement study.
11. **Legacy detector checkpoint.** The multi-fruit detector `results/fruits_ripeness2/` predates the
    current fruit set and still contains a retired lychee class, which the GUI and CLI suppress from
    all output. The GUI no longer routes mangosteen to it (Auto uses the dedicated mangosteen weights),
    but `05_predict.py` still defaults to it for `--mode detect`. The identity classifier has been
    retrained on the current 3-fruit set.
12. **No deployment/edge benchmark.** No ONNX/TensorRT export, no phone FPS, no latency budget for a
    packing line; stated inference times are GPU-only.
13. **Identity router is only as good as the fruit set.** The Auto path knows exactly the three
    trained fruits. An unknown fruit photo will be forced into one of those classes and then handed
    to that detector; the GUI reports low confidence but does not implement an "unknown" class.
14. **Desktop demo scope.** Single images only (no video, batch or camera stream), no installer or
    signed executable, no latency measurement. Drag-and-drop depends on the optional `tkinterdnd2`
    package (file dialog and clipboard still work without it), and clipboard reading uses Pillow's
    Windows `ImageGrab`. A real Explorer drag was exercised only via simulated TkDND drop events in
    testing, not with a physical mouse.

---

## 12. Verification notes

Checked against files on disk (10 December 2026).

| Claim | Evidence on disk | Verdict |
|---|---|---|
| Rambutan detector | `results/rambutan_detect/test_metrics.json`: P 0.9457, R 0.8614, mAP50 0.9024, mAP50-95 0.8542; `results.csv` last epoch 40 | Safe to report |
| Avocado detector | `results/avocado_detect/test_metrics.json`: P 0.7595, R 0.7381, mAP50 0.7913, mAP50-95 0.5359; `results.csv` last epoch 40 | Safe to report |
| Identity classifier | `results/fruit_id/test_report.txt`: accuracy 0.994, classes avocado/mangosteen/rambutan, 859 test crops; current `best.pt` loads with those classes | Safe to report |
| Mangosteen detector | `results/mangosteen_yolov8n/test_metrics.json`: P 0.9475, R 0.8615, mAP50 0.9266, mAP50-95 0.7505; `results.csv` last epoch 40 | Safe to report |
| Dataset totals 19,754 images / 29,444 boxes | matches `results/audit.csv` and disk counts | No change |
| Avocado `stem-end-rot` | 21 boxes, train only; 0 in valid/test | State as insufficient data |
| `prepared*/summary.json` crop counts | match the prepared folders (`prepared_avocado` 10,290, `prepared_mangosteen` 18,174, `prepared_rambutan_detect` 911) | No change |
| Identity set counts | `prepared_fruit_id/summary.json`: train 1,500/1,500/753; val 400/400/75; test 376/400/83 | No change |
| GUI opens and analyses | `python -m py_compile 06_gui.py`; window instantiated at 1280×820 and 1080×680; real analysis on mangosteen/rambutan/avocado test images returned the expected fruit and boxes | Works in this environment |
| GUI input paths | Simulated TkDND drop (braced path), clipboard image, clipboard file list, empty clipboard, and Ctrl+V all behaved as designed; a path-less pasted image produced 2 avocado boxes | Works; real mouse drag not tested |
| GUI layout at minimum size | Screenshot at 1080×680 shows all rail controls and the 4-row model list without clipping | Fits |

---

## 13. Anticipated defense questions and prepared answers

**Q1. What is novel here? YOLO on fruit is not new.**
The novelty is *pipeline-level*: a declarative registry plus scene-aware splitting that turns any
YOLO-format fruit dataset — ripeness, fruit part, or disease — into one detection task, with the
graded state encoded in the class names. Three fruits with unrelated label spaces (2-class ripeness,
2-class part, 5-class disease) run on identical code, and an identity router keeps their outputs
separate.

**Q2. Why not a two-stage crop-then-classify system?**
Both are implemented. Detection-with-grading is one pass and avoids cascade error; crop
classification gives calibrated per-class probabilities. The detector suits field throughput, the
classifier suits a grading station that already has segmented fruit. The identity model is the one
case where a classifier is deliberately used in front of a detector, because *which fruit* is a
global property of the photo, not of a box.

**Q3. Why was one run interrupted, and how was it finished?**
Resources. On a 6 GB GPU the larger datasets need batch 4–8 at 512 px, and the mangosteen run was
paused at epoch 26 when GPU time was needed for the avocado run. It was later resumed with
`--resume` from `weights/last.pt`, which restores the saved schedule (40 epochs, batch 4, imgsz 512)
and continued the remaining 14 epochs; the final test pass ran with the same prepared data file.
All four models are now complete. The interruption is a scheduling fact, not a modelling result, and
no partial-run numbers are quoted anywhere in this document.

**Q4. Could your reported metrics be inflated by leakage?**
That is what the split design addresses. Splits are grouped by scene/copy key, and no augmented image
is ever written to disk — augmentation happens online. The residual risk is the inherited export
splits, which is stated as a limitation.

**Q5. Why YOLOv8n and MobileNetV2?**
Both are the smallest members of their families, chosen for a 6 GB consumer GPU and a plausible edge
deployment target. The capacity/deployability trade-off should be stated, with YOLOv8s/m and
EfficientNet-B0 as immediate future work.

**Q6. How do you handle a class with almost no data (`stem-end-rot`)?**
We report it as insufficient rather than fabricating a score: 21 boxes, all in train, none in
validation or test. Options are more data, or merging it into a broader "rot" class — both future
work.

**Q7. What about unseen fruit and unseen conditions?**
The pipeline supports new fruit by configuration (`datasets.yaml` plus `01_audit.py --preview` to
confirm id mappings). The Auto router currently has no "unknown fruit" class, so an unseen fruit is
forced into the nearest known fruit — stated as a limitation. Condition shift (weather, lighting,
device) is untested and listed as future work.

**Q8. Why does augmentation exclude hue jitter?**
Because ripeness and disease expression in these fruits are largely colour phenomena; hue jitter
would teach invariance to the target signal. Brightness, contrast and saturation jitter preserve the
label semantics.

**Q9. How do you know the class-id mappings are right?**
`01_audit.py --preview` renders 12 crops per raw class id into `results/preview_<fruit>_id<n>.jpg`;
the mapping was confirmed visually and recorded in `datasets.yaml`. The previews are the evidence.

**Q10. What is the practical impact?**
A packhouse worker can open the demo, drag in a photo (or paste a screenshot) and get per-fruit state
boxes locally in seconds on a GTX 1660, and the same pipeline gives a training set for a new fruit in
one config edit — which matters for under-resourced crops with small public datasets. Everything runs
offline, with no image leaving the machine.

**Q11. Could the GUI label a mangosteen as an avocado?**
Yes — this is a measured limitation, not a hypothetical. With the old identity checkpoint (no
avocado class), avocado photos were routed to the mangosteen detector 27/30 times, which is why the
model was retrained. Thresholding the avocado detector instead was ruled out: a 30-image check put
its top-box confidence at median 0.757 on mangosteen negatives versus 0.772 on real avocado
(negatives reached 0.831). The 3-class model reaches 99.4 % on held-out dataset crops, but on three
real-world photos it still misrouted two (hand-held cut fruit → rambutan 97.8 %, table of fruits →
avocado 92.5 %). So cross-fruit labels are unusual on dataset-style images and possible on real
photos; the explicit modes bypass the router entirely. The durable fix is training on real-world
photos (§11.1), not more epochs on the existing crops. The unknown-fruit case is Q7.

**Q12. Why a desktop app rather than a web app?**
The demo is for a local, offline setting: no server, no accounts, no upload, and the weights already
sit in `results/`. Tkinter ships with Python, so the only extra dependency is TkDND for OS
drag-and-drop (optional; clipboard paste uses Pillow). The UI was rebuilt as a dark inspector with a
control rail, model-readiness list and a resize-aware image stage; it was smoke-tested at 1280×820
and at the 1080×680 minimum, and its input paths were exercised programmatically. It is a usability
artifact, not a deployment benchmark.

---

## 14. Suggested manuscript structure (mapped to evidence)

1. **Abstract** — problem; pipeline; three fruits; mangosteen mAP50 0.927, rambutan mAP50 0.902,
   avocado mAP50 0.791, identity accuracy 0.994; composed datasets of 19,754 images / 29,444 boxes.
2. **Introduction** — post-harvest grading economics; why bespoke per-fruit models do not scale.
3. **Related work** — YOLO in agriculture; transfer learning for ripeness and disease; multi-class
   detection; dataset leakage in agricultural vision.
4. **Materials and methods** — §4 datasets, §5.1 leakage control, §5.2 detection training, §5.3
   classification/identity training, §5.4 metrics.
5. **Results** — §6.1 rambutan, §6.2 mangosteen, §6.3 avocado, §6.4 identity; include the
   val→test gaps and the small-split caveat.
6. **Discussion** — rare-class behaviour; validation-vs-test spread on small splits; identity routing
   and unknown fruit; memory constraints; dataset bias.
7. **Limitations** — §11, in the paper's own voice.
8. **Conclusion and future work** — multi-seed variance with confidence intervals, baselines and
   ablations, real-world photos for the identity router, ONNX/TensorRT edge benchmark,
   field-collected test set.
9. **Supplementary material / demo** — `06_gui.py` screenshots and a short usage note.
10. **Data availability, licence and ethics** — §10.

---

## 15. Remaining work before submission (priority order)

1. **Add multi-seed variance** (3 seeds per detector) and report mean ± std with confidence intervals.
2. **Add at least two baselines** (YOLOv8s or YOLOv8m; ResNet-50 or EfficientNet-B0 classifier).
3. **Ablate** crop padding (0 % vs 10 %), class weighting, and scene grouping versus a naive image split.
4. **Collect real-world photos per fruit** (30–50 hand-held / table / tree shots) and fine-tune the
   identity router, which currently misroutes two of three real photos (§11.1).
5. **Pin dependency versions** and archive code + weights with a DOI (Zenodo).
6. **Finalise the CC BY attribution text** for all three datasets.
7. **Test the desktop demo on a clean Windows machine**, including a physical Explorer drag, and add
   an "unknown fruit" outcome or packaging step if it is to be shipped.

---

## 16. Glossary

| Term | Meaning |
|---|---|
| mAP50 | mean average precision at IoU 0.5 |
| mAP50-95 | mean AP averaged over IoU 0.50:0.95 in 0.05 steps (stricter) |
| Scene grouping | assigning all images derived from one photo/branch/day to a single split |
| Copy index | trailing `_01`, `_02` on filenames identifying augmented copies of one source photo |
| Canonical class | `<fruit>_<state>` name (e.g. `avocado_anthracnose`) shared across datasets |
| Prepared set | output of `02_prepare.py`: YOLO detection folders + crop classification folders |
| Test pass | the single final evaluation of `best.pt` on the untouched test split |
| AMP | automatic mixed precision (FP16), auto-disabled when VRAM is tight |
| Identity task | classifying *which fruit* is in a crop, ignoring its state |
| Auto mode | GUI mode: identity classifier first, then only the matching fruit's detector |
| Model readiness | whether a weight file referenced by the GUI exists on disk |
| TkDND / `tkinterdnd2` | optional Tk plugin enabling native drag-and-drop of files into the window |
| Clipboard paste | reading an image (or image files) from the OS clipboard via Pillow `ImageGrab` |
| Legacy checkpoint | a model trained for the retired lychee fruit set, kept on disk but hidden in outputs |

---

*Compiled from repository contents on 10 December 2026. Source of truth for every number:
`prepared*/summary.json`, `results/**/test_metrics.json`, `results/**/test_report.txt`,
`results/**/results.csv`, `results/**/args.yaml`, `results/audit.csv` and the training logs.*
