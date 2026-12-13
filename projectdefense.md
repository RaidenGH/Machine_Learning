# Project Defense Dossier — Multi-Fruit Detection and Grading

**Project:** Configurable YOLOv8 + MobileNetV2 pipeline for mangosteen, rambutan and avocado
**Repository:** `Machine_Learning` (branch `master`)
**Document purpose:** Everything needed to write, defend and publish. Every number below was read
from the artifact files in this checkout (`prepared*/summary.json`, `results/audit.csv`,
`results/**/results.csv`, `results/**/test_metrics.json`, `results/**/test_report.txt`, training
logs) — not copied from prose.

> **Read this first.** Six models now have completed, trustworthy held-out test results:
> mangosteen ripeness (40/40), **mangosteen grade (60/60, trained on the new `Mangosteen1` photos
> only)**, rambutan (40/40), avocado (40/40), **stone / hand ground truth (60/60)** and the
> **5-class identity classifier (10/10)**. A planned 5-class mangosteen run that mixed the old and
> the new data was stopped on purpose at epoch 3; the old ripeness model was never touched.
> Every number in this document is verified against files on disk (§12).
>
> The desktop demo is also packaged as a portable Windows folder
> (`dist/MangosteenInspector/`, built by `build_app.py`): models load and one inference runs inside
> the packaged `.exe` (its own `--check` report). The window itself was not opened by the build.

---

## 0. Status snapshot (December 2026)

| Model | Run directory | Epochs | Held-out test result | Status |
|---|---|---|---|---|
| Rambutan detector (2 classes) | `results/rambutan_detect/` | 40/40 | P 0.9457 · R 0.8614 · mAP50 **0.9024** · mAP50-95 **0.8542** | ✅ complete |
| Avocado disease detector (5 classes) | `results/avocado_detect/` | 40/40 | P 0.7595 · R 0.7381 · mAP50 **0.7913** · mAP50-95 **0.5359** | ✅ complete |
| Fruit-identity classifier (5 classes) | `results/fruit_id/` | 10/10 | accuracy **0.985** · macro F1 0.982 | ✅ complete |
| Mangosteen ripeness detector (2 classes) | `results/mangosteen_yolov8n/` | 40/40 | P 0.9475 · R 0.8615 · mAP50 **0.9266** · mAP50-95 **0.7505** | ✅ complete |
| Mangosteen grade detector (3 classes) | `results/mangosteen_grade_only/` | 60/60 | P 0.9219 · R 0.9563 · mAP50 **0.9730** · mAP50-95 **0.7441** | ✅ complete |
| Stone / hand detector (2 classes) | `results/other_detect/` | 60/60 | P 0.8616 · R 0.6000 · mAP50 **0.6114** · mAP50-95 **0.4947** | ✅ complete (4 stone test images) |
| Legacy multi-fruit detector (on-disk evidence) | `results/fruits_ripeness2/` | 40/40 | P 0.8374 · R 0.8080 · mAP50 0.8838 · mAP50-95 0.6901 | no longer used by the GUI; kept on disk, lychee output suppressed |

Desktop demo: `python 06_gui.py` (Tkinter, local only, dark inspector UI, drag-and-drop and
clipboard input — §3.5), or the packaged folder `dist/MangosteenInspector/MangosteenInspector.exe`
(no Python needed on the target PC).

---

## 1. One-paragraph abstract (defense version)

Manual post-harvest inspection of tropical fruit is slow, subjective and inconsistent. This project
builds a **single configuration-driven pipeline** that ingests heterogeneous fruit datasets, performs
**scene-aware, leakage-free splitting**, crops every annotated fruit, trains **YOLOv8n detectors** and
**MobileNetV2 transfer-learning classifiers**, and reports standard detection and classification
metrics. It is demonstrated on three fruits — **mangosteen (ripeness and market grade), rambutan
(whole fruit vs. peel) and avocado (five post-harvest diseases)** — plus **stone and hand as
ground-truth negatives**, covering 20,247 images and 30,421 annotated boxes. Completed held-out
results are **mangosteen ripeness mAP50 0.9266** (mAP50-95 0.7505), **mangosteen grade mAP50
0.9730** (mAP50-95 0.7441, on 200 new photos), **rambutan mAP50 0.9024** (mAP50-95 0.8542),
**avocado mAP50 0.7913** (mAP50-95 0.5359), **stone / hand mAP50 0.6114** (mAP50-95 0.4947, small
test split), and a **5-class identity classifier at 98.5 % accuracy** that routes each photo to the
matching detector. The engineering claim is **reuse**: adding a fruit means editing a YAML entry,
not writing a new model.

**One-sentence contribution.** A reusable, declarative pipeline that turns any YOLO-format fruit
dataset into a leakage-free detection task whose class names carry the graded state, demonstrated on
three fruits with one codebase, an interactive local demo and a portable Windows build.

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

### 3.1 Scripts (9 Python files + 1 YAML registry)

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
| `build_app.py` | Packager | PyInstaller one-folder build of `06_gui.py`, copies the weights into `dist/MangosteenInspector/results/`, then runs the packaged app with `--check` |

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
| `Auto (fruit + state)` | identity classifier → matching detector | `mangosteen` → **both** mangosteen models (`mangosteen_yolov8n` for ripe/unripe, `mangosteen_grade_only` for export/develop/steam); `rambutan` → `rambutan_detect`; `avocado` → `avocado_detect`; `stone` / `hand` → `other_detect`, reported as not fruit; the legacy `fruits_ripeness2` weights are only a fallback |
| `Mangosteen ripeness` | `results/mangosteen_yolov8n/` | explicit mode, no identity step |
| `Rambutan only` | `results/rambutan_detect/` | |
| `Avocado disease` | `results/avocado_detect/` | offered only when its weights exist |

Stone and hand are **not** a GUI mode and do not appear in the fruit chips. They are training ground
truth: the identity model has both classes, so a stone on the table is named `Stone` instead of being
forced into a fruit class, and Auto then sends it to the `other_detect` boxes rather than to a fruit
detector.

Two mangosteen models run on one photo. Their boxes are merged: two boxes with IoU ≥ 0.5 become one
box whose label holds both states, e.g. "Ripe, Grade Export Mangosteen 90%". Two trained YOLO
checkpoints cannot be merged into one weight file, so they stay separate and run together.

The identity classifier is trained on **tight single-fruit crops**, so a full photo of a pile does
not match its training distribution. `identify()` therefore reads the photo plus nine overlapping
windows and keeps the best score per fruit. Measured on the new test photos, whole-photo reading
failed (mangosteen read as hand or avocado, mangosteen probability 0.00) while the windowed read
named 6/6 mangosteen photos, 4/4 stone photos and 4/4 hand photos correctly.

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

**Portable build.** `python build_app.py` produces `dist/MangosteenInspector/`, a one-folder
PyInstaller bundle (about 5 GB, of which 4 GB is torch with CUDA). The weights are copied to
`results/` inside that folder, and the app resolves its model paths next to the `.exe` when
`sys.frozen` is set, so a `best.pt` can be swapped without a rebuild. The build ends by running
`MangosteenInspector.exe --check`, which loads all six models, runs one inference on a blank image
and writes `check.txt`; a failure stops the build. A single-file `.exe` was rejected: it would
unpack 5 GB into a temp folder on every start.

---

## 4. Datasets

### 4.1 Master table

| Dataset | Images | Annotated boxes | Classes | Split (train/val/test) | Source | Licence |
|---|---|---|---|---|---|---|
| Mangosteen | 12,217 | 18,232 (ripe 12,445; unripe 5,787) | 2: ripe / unripe | 10,685 / 1,027 / 505 (inherited) | Roboflow `trunghaidn/mangosteen-9lgvd` | CC BY 4.0 |
| Rambutan (merged) | 647 | 911 (rambutan 629; peel 282) | 2: rambutan / rambutan-peel | 519 / 63 / 65 (inherited) | `tes-4ynfo/deteksi-rambutan` (20) + `vietnamese-fruit-dectection-xi3gb/rambutan-detection-single-object` (627) | CC BY 4.0 |
| Avocado | 6,890 | 10,301 (anthracnose 3,492; cercospora spot 2,727; healthy 2,897; stem-end rot 21; sunblotch 1,164) | 5 diseases | 6,081 / 541 / 268 (inherited) | Roboflow `yaiinternsproject/avocado-foo4c` v1 | CC BY 4.0 |
| Mangosteen grade | 200 | 527 (export 102; develop 149; steam 276) | 3 grades | 140 / 40 / 20 (inherited) | Roboflow `sate/mangosteen-enucg` v1 | CC BY 4.0 |
| Stones | 113 | 270 | 1: stone | re-split by scene (84 / 25 / 4 prepared) | Roboflow `college-fyp/stones-b5ass` (28) + `arman-936uu/stone-myibp` (85) | CC BY 4.0 |
| Hand | 180 | 180 (polygons converted to boxes) | 1: hand | re-split by scene (159 / 15 / 6 prepared) | Roboflow `ground-detection-q5qpv/hand-l1nc9` | CC BY 4.0 |
| **Total** | **20,247** | **30,421** | | | | |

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
| mangosteen_grade | 0 / 1 / 2 | `mangosteen_grade_export` / `mangosteen_grade_develop` / `mangosteen_grade_steam` |
| stones | 0 | `stone_detect` |
| hand | 0 | `hand_detect` |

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
| `prepared_other/` | other-detect | 2 | stone 84 / 25 / 4 + hand 159 / 15 / 6 | **449** (stone 269; hand 180) |
| `prepared_mangosteen_grade/` | ripeness (grade) | 3 | 140 / 40 / 20 | 0 (detection only, `--no-crops`) |

`skipped_boxes` is empty in every prepared set — no annotation was silently dropped. The small
box-vs-crop differences come from the 24 px minimum crop size.

### 4.8 Fruit-identity set (`prepared_fruit_id/`, from `summary.json`)

Built by merging the three prepared classification folders, collapsing states into fruits
(`rambutan_detect` aliased to `rambutan`), then capping:

| Split | avocado | mangosteen | rambutan | hand | stone | Total |
|---|---|---|---|---|---|---|
| train (cap 1,500/fruit) | 1,500 | 1,500 | 753 | 159 | 190 | **4,102** |
| val (cap 400/fruit) | 400 | 400 | 75 | 15 | 59 | **949** |
| test (cap 400/fruit) | 376 | 400 | 83 | 6 | 20 | **885** |

Rambutan has only 753 train crops available (rambutan + rambutan-peel boxes from the 647-image
dataset), which is why it is below the 1,500 cap. Hand and stone are small by nature (159 and 190
train crops), and their test support is tiny (6 and 20 crops), so their per-class scores are noisy.
Mangosteen now also draws on the 200 `Mangosteen1` photos; the new crops go into the `mangosteen`
fruit class through the prefix split at the first `_`.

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

**Identity model specifics.** Same recipe, trained on `prepared_fruit_id` (5 classes: three fruits,
stone and hand). It exists only to choose a detector; it is not a grading model. Rebuild it whenever
the fruit set changes. At inference the GUI reads the photo plus nine overlapping windows and keeps
the best score per class, because the model was trained on tight crops.

### 5.4 Evaluation methodology

- **Detection:** precision, recall, mAP@0.5, mAP@0.5:0.95 (Ultralytics `model.val`) on a held-out
  test split, after selecting the best checkpoint on validation.
- **Classification:** accuracy, per-class and macro/weighted precision, recall, F1, support, and a
  confusion matrix; best checkpoint by validation accuracy, single final test evaluation.
- **Integrity:** scene/copy grouping, online-only augmentation, no test data in training.
- **Reproducibility:** fixed seeds, deterministic flag, saved `args.yaml`, saved `results.csv`.

### 5.5 What an epoch is, and how one is done

**Epoch.** One epoch is **one complete pass over the whole training split**. If the split has 10,685
images and every image is shown once, that is 1 epoch. `--epochs 40` means "show the training set 40
times, in a different shuffled order each time". The model does not see the test images during any
epoch.

**Batch and iteration.** The encoder cannot hold all images at once, so an epoch is cut into
**batches**. One batch is one **iteration** = one step of the optimiser = one small change of the
weights.

```
iterations per epoch = number of training images / batch size
```

The real numbers of this project (from `args.yaml` and the run logs):

| Run | Train images | Batch | Iterations per epoch | Epochs | Total iterations |
|---|---|---|---|---|---|
| Rambutan | 519 | 16 | 33 | 40 | 1,320 |
| Mangosteen ripeness | 10,685 | 4 | 2,672 | 40 | 106,880 |
| Avocado | 6,081 | 8 | 761 | 40 | 30,440 |
| Stone / hand (stone+hand) | 243 | 4 | 61 | 60 | 3,660 |
| Mangosteen grade | 140 | 4 | 35 | 60 | 2,100 |

This table is also the answer to "why 40 epochs for one model and 60 for another": an epoch is not a
fixed amount of learning, it is one pass over a specific dataset. 40 epochs of 2,672 iterations
(106,880 updates) is a far longer training than 60 epochs of 35 iterations (2,100 updates).

**Inside one iteration**, in order:

1. Take the next batch of images (4 images). Ultralytics applies augmentation on the fly — flips, HSV
   shift without hue, scale, mosaic — so no augmented copy is ever written to disk.
2. **Forward pass:** the network predicts boxes, objectness and class scores for that batch.
3. **Loss:** three parts are summed — `box_loss` (how far the predicted boxes are from the labels),
   `cls_loss` (wrong class or wrong class confidence) and `dfl_loss` (fine box-edge quality). These
   are the three loss columns in the training log and in `results.csv`.
4. **Backward pass:** gradients of that loss with respect to every weight.
5. **Optimiser step:** the weights move a small amount. Ultralytics picks the optimiser and learning
   rate itself (`optimizer: auto`), starts high and lowers it over the run. AMP (FP16) is on.

**After each epoch** the script runs the **validation split** (not the test split) and computes
precision, recall, mAP50 and mAP50-95. Two files matter:

- `weights/last.pt` — the state at the end of the current epoch, used by `--resume`.
- `weights/best.pt` — a copy saved only when validation mAP50-95 improves. This is the file that is
  tested at the end and shipped to the GUI.

`results/<run>/results.csv` holds one line per epoch with those losses and validation metrics; that
is what the curves in `results.png` are drawn from. A healthy run shows losses falling and mAP rising,
then flattening.

**Stopping.** `03_train_detect.py` passes `patience=30`: if validation mAP50-95 does not improve for
30 epochs in a row, training stops early (early stopping) and keeps the best checkpoint. With 40–60
epoch runs and patience 30, none of the runs here stopped early; the 40/40 and 60/60 statuses mean
the full schedule ran. `close_mosaic: 10` turns mosaic augmentation off for the last 10 epochs, so the
final epochs see normal, un-mosaiced images and the model settles on realistic scenes. Seed 42 and
`deterministic: true` make the order and the augmentation repeatable.

**After training, one test pass.** The script loads `best.pt` and calls `val(split='test')` **once**,
which writes `test_metrics.json`. The test split is not used for any decision, so those numbers are
the honest held-out ones quoted in §6. Training never ran longer than the reported epochs: the only
interrupted run (mangosteen ripeness) was resumed from `last.pt`, which restores the epoch counter and
the learning-rate schedule, so it is still one 40-epoch schedule.

**On the classifier** (`04_train_classify.py`) the same idea applies: 1 epoch = one pass over all
training crops, batch 32, with a frozen-backbone warm-up first and fine-tuning after; `best.pt` is
chosen by validation accuracy and tested once.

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
Both the GUI's explicit "Mangosteen ripeness" mode and Auto now use these weights, and Auto adds the
grade model below (§6.6) to the same boxes; the legacy multi-fruit checkpoint is no longer referenced
by the app (§6.8).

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

Data: `prepared_fruit_id` (5 classes, 4,102 / 949 / 885 crops; §4.8). Same classification recipe as
§5.3, 10 epochs.

Held-out test set — 885 crops (`results/fruit_id/test_report.txt`):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| avocado | 0.992 | 0.973 | 0.983 | 376 |
| mangosteen | 0.985 | 0.993 | 0.989 | 400 |
| rambutan | 0.976 | 1.000 | 0.988 | 83 |
| hand | 1.000 | 1.000 | 1.000 | 6 |
| stone | 0.909 | 1.000 | 0.952 | 20 |
| **accuracy** | | | **0.985** | 885 |
| macro avg | 0.973 | 0.993 | 0.982 | 885 |

Hand and stone were added when the ground-truth folders arrived, so a photo of a stone on the table
is named `Stone` instead of being forced into a fruit class. Their test support is small (6 and 20
crops), which is why the stone F1 is the least stable number in the table.

**Why this model exists.** A 30-image spot check showed the *previous* identity checkpoint (classes
lychee/mangosteen/rambutan, no avocado) read avocado photos as mangosteen 27/30 and rambutan 3/30.
Training a threshold for the avocado detector instead was ruled out: its top-box confidence on
mangosteen negatives (median 0.757, max 0.831) was statistically indistinguishable from real avocado
(median 0.772, min 0.143). The retrained identity model reaches 97.3 % recall on avocado test crops
(366/376) at 99.2 % precision, so Auto routing is driven by a model that actually knows the avocado
class.

**Domain gap and the windowed read.** This accuracy is on tight dataset crops. On full photos of a
pile, the same model scored mangosteen 0.00 and answered hand or avocado at 0.55–0.68, because the
whole scene is outside its training distribution. `identify()` in the GUI now reads the photo plus
nine overlapping windows and keeps the best score per fruit. Re-measured that way: 6/6 mangosteen
photos, 4/4 stone photos, 4/4 hand photos named correctly, and the same photos produce the expected
boxes (mangosteen grade + ripeness, stone, hand). The classifier weights did not change; only the
input does.

### 6.5 Stone / hand detector — YOLOv8n, 60 epochs ✅ complete

Data: `prepared_other/detection` (2 classes, stone 84 / 25 / 4 + hand 159 / 15 / 6 images, 449
crops). Recipe: batch 4, imgsz 512, workers 0, 60 epochs, run `other_detect`.

Held-out test set (`results/other_detect/test_metrics.json`):

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.8616 | 0.6000 | **0.6114** | **0.4947** |

This is the weakest model of the six, and the reason is the data: the test split holds **4 stone
images and 6 hand images**. Report it as a ground-truth helper, not as a result. On 5 new stone
photos outside the dataset it found the stone in 4.

Stone and hand are training ground truth only. They are not a GUI mode, they are not in the fruit
chips, and the old "Stone & hand only" mode was removed. In Auto they still matter: when the
identity model says `stone` or `hand`, the result is reported as **not fruit** instead of being
named avocado or mangosteen.

### 6.6 Mangosteen grade detector — YOLOv8n, 60 epochs ✅ complete

Data: `prepared_mangosteen_grade/detection` — **only the 200 new `Mangosteen1` photos**
(140 / 40 / 20, 527 boxes), classes export / develop / steam. Recipe: batch 4, imgsz 512, workers 0,
60 epochs, run `mangosteen_grade_only`.

Held-out test set — 20 images / 45 boxes (`results/mangosteen_grade_only/test_metrics.json`):

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.9219 | 0.9563 | **0.9730** | **0.7441** |

Per class on test: export mAP50 1.000 (mAP50-95 0.832), steam 0.988 (0.715), develop 0.931 (0.686).

**Why a second mangosteen model instead of a retrain on all data.** The 5-class run that mixed the
12,217 old photos with the 200 new ones was started and then stopped at epoch 3 by choice, so the old
ripeness model and its 0.9266 test result stay valid and untouched. The two models are used together
in Auto mode: the old one names ripe/unripe, the new one names the grade, and boxes with IoU ≥ 0.5
are merged into one label. This is not a merge of weight files — YOLO has no operation that
combines two trained detectors — it is two models run on one photo.

Caveat for the defense: 20 test images is a small split, and the three grade classes come from one
video source, so the 0.973 should be read as "works on this kind of footage", not as a general
grade accuracy.

### 6.7 Summary table for the paper

| Model | Task | Classes | Data (test) | mAP50 | mAP50-95 | P | R | Status |
|---|---|---|---|---|---|---|---|---|
| Rambutan (YOLOv8n) | detect + part | 2 | 65 img / 83 boxes | **0.9024** | **0.8542** | 0.9457 | 0.8614 | ✅ |
| Mangosteen (YOLOv8n) | detect ripeness | 2 | 505 img | **0.9266** | **0.7505** | 0.9475 | 0.8615 | ✅ |
| Avocado (YOLOv8n) | detect disease | 5 | 268 img | 0.7913 | 0.5359 | 0.7595 | 0.7381 | ✅ |
| Mangosteen grade (YOLOv8n) | detect grade | 3 | 20 img / 45 boxes | **0.9730** | **0.7441** | 0.9219 | 0.9563 | ✅ |
| Stone / hand (YOLOv8n) | ground truth | 2 | 10 img | 0.6114 | 0.4947 | 0.8616 | 0.6000 | ⚠ small split |
| Fruit identity (MobileNetV2) | classify fruit | 5 | 885 crops | — | — | acc 0.985 | — | ✅ |

For reference, the validation curves and confusion matrices for every completed run are in
`results/<run>/`; the held-out test visualisations are in `results/<run>_test/`.

### 6.8 Legacy artifacts kept on disk (not part of the reported results)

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
| Packaging | PyInstaller 6.22.3, one-folder build, no code signing |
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

# 5. Build + train the 5-class identity classifier used by the GUI
python merge_to_fruit_id.py --src prepared_mangosteen/classification prepared_rambutan_detect/classification prepared_avocado/classification prepared_other/classification --out prepared_fruit_id --max-per-class 1500
python 04_train_classify.py --data prepared_fruit_id --epochs 10 --out results/fruit_id

# 5b. ground truth (stone / hand) and the mangosteen grade detector
python 02_prepare.py --model other-detect --out prepared_other
python 03_train_detect.py --data prepared_other/detection/data.yaml --epochs 60 --batch 4 --imgsz 512 --name other_detect
python 02_prepare.py --fruit mangosteen_grade --no-crops --out prepared_mangosteen_grade
python 03_train_detect.py --data prepared_mangosteen_grade/detection/data.yaml --epochs 60 --batch 4 --imgsz 512 --name mangosteen_grade_only

# 6. Inference / demo
python 05_predict.py --mode detect --image photo.jpg --weights results/rambutan_detect/weights/best.pt
python 06_gui.py

# 7. Packaged Windows build (about 7 min; writes dist/MangosteenInspector/)
python build_app.py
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
| Mangosteen ripeness curves | `results/mangosteen_yolov8n/*` |
| Mangosteen grade curves / CM / predictions | `results/mangosteen_grade_only/*`, `results/mangosteen_grade_only_test/*` |
| Stone / hand curves / CM | `results/other_detect/*`, `results/other_detect_test/*` |
| Avocado curves / CM / predictions | `results/avocado_detect/*`, `results/avocado_detect_test/*` |
| Identity classifier report / CM / curves | `results/fruit_id/{test_report.txt,confusion_matrix.png,training_curves.png,history.json}` |
| Trained weights | `results/rambutan_detect/weights/best.pt`, `results/mangosteen_yolov8n/weights/best.pt`, `results/mangosteen_grade_only/weights/best.pt`, `results/avocado_detect/weights/best.pt`, `results/other_detect/weights/best.pt`, `results/fruit_id/best.pt` |
| Retired models (do not cite as results) | `results/fruits_ripeness2/`, `results/lychee_yolov8n/`, `results/classifier/`, `results/fruit_id_legacy_lychee/` |
| Raw logs | `train_rambutan.log`, `train_mangosteen_clean.log`, `prep_*.log`, `merge_prep.log` |
| Demo (supplementary material) | `06_gui.py` (screenshots can be regenerated by running it) |
| Packaged demo | `build_app.py` → `dist/MangosteenInspector/`; build report in its `check.txt` |
| Raw logs (new) | `train_other_v2.log`, `train_fruit_id_v2.log`, `train_grade_only.log` |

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
- **Mangosteen grade** — "mangosteen" by `sate` (`universe.roboflow.com/sate/mangosteen-enucg`),
  200 images, **CC BY 4.0**. Classes: for-export, for-develop, for-steam.
- **Stones** — "stones" by `college-fyp` (`universe.roboflow.com/college-fyp/stones-b5ass`), 28
  images, merged with "stone" by `arman-936uu` (`universe.roboflow.com/arman-936uu/stone-myibp`),
  85 images, **CC BY 4.0**. Class: stone.
- **Hand** — "hand" by `ground-detection-q5qpv`
  (`universe.roboflow.com/ground-detection-q5qpv/hand-l1nc9`), 180 images, polygon labels,
  **CC BY 4.0**. Class: hand.

Stone, hand and the grade set were added later as ground truth; they are project additions on top of
the three fruit datasets, not newly collected data.

CC BY requires attribution even after re-packaging. Keep the licence statement in the data
availability section. No human-subject data and no personal images — say so explicitly.

---

## 11. Limitations and threats to validity (write these before the panel finds them)

1. **The identity router has a domain gap between crops and whole photos.** Its 98.5 % test
   accuracy is on dataset crops. Fed a full photo of a pile, the same weights scored mangosteen
   0.00 and answered hand or avocado. Two partial fixes are in place and measured: the 5-class set
   now includes stone and hand, and `identify()` reads nine overlapping windows plus the whole
   photo instead of only the whole photo (6/6 mangosteen, 4/4 stone, 4/4 hand photos correct).
   Still open: a photo taken in a new setting (shop table, different lighting) can be routed wrong,
   and there is no "unknown fruit" class. The real fix is training photos from the target setting.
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
    retrained on the current 5-class set (three fruits + stone + hand).
12. **No deployment/edge benchmark.** No ONNX/TensorRT export, no phone FPS, no latency budget for a
    packing line. The packaged build ships the CUDA torch of the training machine (about 5 GB) and
    there is no measurement of its start-up time or per-photo time on a machine without a GPU.
13. **Identity router is only as good as the fruit set.** The Auto path knows three fruits, stone and
    hand. An unknown fruit photo will be forced into one of those classes and then handed to that
    detector; the GUI reports low confidence but does not implement an "unknown" class.
14. **Desktop demo scope.** Single images only (no video, batch or camera stream). There is a portable
    folder (`dist/MangosteenInspector/`, ~5 GB) but no installer and no code signing, so Windows shows
    the usual "unknown publisher" prompt; the packaged `.exe` was verified by its own `--check` report
    (all six models load, one inference runs) and its window was not opened in the build. Drag-and-drop
    depends on the optional `tkinterdnd2` package (file dialog and clipboard still work without it),
    and clipboard reading uses Pillow's Windows `ImageGrab`. A real Explorer drag was exercised only via
    simulated TkDND drop events in testing, not with a physical mouse.

---

## 12. Verification notes

Checked against files on disk (13 December 2026).

| Claim | Evidence on disk | Verdict |
|---|---|---|
| Rambutan detector | `results/rambutan_detect/test_metrics.json`: P 0.9457, R 0.8614, mAP50 0.9024, mAP50-95 0.8542; `results.csv` last epoch 40 | Safe to report |
| Avocado detector | `results/avocado_detect/test_metrics.json`: P 0.7595, R 0.7381, mAP50 0.7913, mAP50-95 0.5359; `results.csv` last epoch 40 | Safe to report |
| Identity classifier | `results/fruit_id/test_report.txt`: accuracy 0.985, 5 classes avocado/mangosteen/rambutan/hand/stone, 885 test crops; current `best.pt` loads with those classes | Safe to report |
| Mangosteen grade detector | `results/mangosteen_grade_only/test_metrics.json`: P 0.9219, R 0.9563, mAP50 0.9730, mAP50-95 0.7441; `results.csv` last epoch 60; `prepared_mangosteen_grade/summary.json` shows 140/40/20 from `Mangosteen1` only | Safe to report, with the 20-image test caveat |
| Stone / hand detector | `results/other_detect/test_metrics.json`: P 0.8616, R 0.6000, mAP50 0.6114, mAP50-95 0.4947; `prepared_other/summary.json` test = 4 stone + 6 hand images | Report as ground truth only |
| Packaged app | `dist/MangosteenInspector/check.txt` written by `MangosteenInspector.exe --check`: six models ok, one inference ok, `frozen=True` | Bundle works; window not opened |
| Mangosteen detector | `results/mangosteen_yolov8n/test_metrics.json`: P 0.9475, R 0.8615, mAP50 0.9266, mAP50-95 0.7505; `results.csv` last epoch 40 | Safe to report |
| Dataset totals 20,247 images / 30,421 boxes | `results/audit.csv` for the three fruit sets; `Mangosteen1` 200 images / 527 boxes, stones 113 / 270 and hand 180 / 180 from their folders | No change |
| Avocado `stem-end-rot` | 21 boxes, train only; 0 in valid/test | State as insufficient data |
| `prepared*/summary.json` crop counts | match the prepared folders (`prepared_avocado` 10,290, `prepared_mangosteen` 18,174, `prepared_rambutan_detect` 911) | No change |
| Identity set counts | `prepared_fruit_id/summary.json`: train 1,500/1,500/753; val 400/400/75; test 376/400/83 | No change |
| GUI opens and analyses | `python -m py_compile 06_gui.py`; window instantiated at 1280×820 and 1080×680; real analysis on mangosteen/rambutan/avocado test images returned the expected fruit and boxes | Works in this environment |
| GUI input paths | Simulated TkDND drop (braced path), clipboard image, clipboard file list, empty clipboard, and Ctrl+V all behaved as designed; a path-less pasted image produced 2 avocado boxes | Works; real mouse drag not tested |
| GUI layout at minimum size | Screenshot at 1080×680 shows all rail controls without clipping; the model rail now lists 5 rows (ripeness, grade, rambutan, avocado, identity) | Fits |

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
All six reported models are now complete. The interruption is a scheduling fact, not a modelling
result, and no partial-run numbers are quoted anywhere in this document. One further run — a 5-class
mangosteen model on all old and new data — was started and then abandoned at epoch 3 on purpose, so
its folder was deleted and it contributes nothing to these results.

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
(negatives reached 0.831). The current 5-class model reaches 98.5 % on held-out dataset crops
(avocado F1 0.983), and the windowed read in `identify()` keeps whole photos usable: 6/6 mangosteen,
4/4 stone and 4/4 hand photos now name correctly, where the whole-photo read scored mangosteen at
0.00. So cross-fruit labels are rare on dataset-style photos and are the known risk in a new
setting; the explicit modes bypass the router entirely, and stone/hand are now their own classes so
they are no longer forced into a fruit. The durable fix is training on photos from the target
setting (§11.1). The unknown-fruit case is Q7.

**Q12. Why a desktop app rather than a web app?**
The demo is for a local, offline setting: no server, no accounts, no upload, and the weights already
sit in `results/`. Tkinter ships with Python, so the only extra dependency is TkDND for OS
drag-and-drop (optional; clipboard paste uses Pillow). The UI was rebuilt as a dark inspector with a
control rail, model-readiness list and a resize-aware image stage; it was smoke-tested at 1280×820
and at the 1080×680 minimum, and its input paths were exercised programmatically. It is a usability
artifact, not a deployment benchmark.

---

## 14. Suggested manuscript structure (mapped to evidence)

1. **Abstract** — problem; pipeline; three fruits plus stone/hand ground truth; mangosteen ripeness
   mAP50 0.927, mangosteen grade 0.973, rambutan mAP50 0.902, avocado mAP50 0.791, stone/hand 0.611
   (small split), identity accuracy 0.985; composed datasets of 20,247 images / 30,421 boxes.
2. **Introduction** — post-harvest grading economics; why bespoke per-fruit models do not scale.
3. **Related work** — YOLO in agriculture; transfer learning for ripeness and disease; multi-class
   detection; dataset leakage in agricultural vision.
4. **Materials and methods** — §4 datasets, §5.1 leakage control, §5.2 detection training, §5.3
   classification/identity training, §5.4 metrics.
5. **Results** — §6.1 rambutan, §6.2 mangosteen ripeness, §6.3 avocado, §6.4 identity, §6.5
   stone/hand, §6.6 mangosteen grade; include the val→test gaps and the small-split caveats.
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
7. **Test the packaged app on a clean Windows machine** (no Python, no GPU), open its window yourself,
   try a physical Explorer drag, and add an "unknown fruit" outcome. Packaging itself is done
   (`build_app.py`).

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
| Epoch | one complete pass over the whole training split (§5.5) |
| Iteration / step | one batch through the network and one optimiser update |
| Batch size | images processed together in one iteration |
| Loss | error number the model minimises; here box + class + dfl |
| Early stopping / patience | stop when validation stops improving for N epochs |
| `best.pt` / `last.pt` | best-validation checkpoint / end-of-epoch checkpoint for `--resume` |
| Mosaic | augmentation that joins 4 images into one training picture, off in the last 10 epochs |
| Identity task | classifying *which fruit* is in a crop, ignoring its state |
| Auto mode | GUI mode: identity classifier first, then only the matching fruit's detector |
| Model readiness | whether a weight file referenced by the GUI exists on disk |
| TkDND / `tkinterdnd2` | optional Tk plugin enabling native drag-and-drop of files into the window |
| Clipboard paste | reading an image (or image files) from the OS clipboard via Pillow `ImageGrab` |
| Windowed read | identity input = whole photo + 3×3 overlapping windows, best score per class |
| Portable build | `dist/MangosteenInspector/`, a one-folder PyInstaller bundle with the weights inside |
| Ground truth (stone/hand) | datasets used to teach the models what is *not* fruit; not a GUI mode |
| Legacy checkpoint | a model trained for the retired lychee fruit set, kept on disk but hidden in outputs |

---

*Compiled from repository contents on 13 December 2026. Source of truth for every number:
`prepared*/summary.json`, `results/**/test_metrics.json`, `results/**/test_report.txt`,
`results/**/results.csv`, `results/**/args.yaml`, `results/audit.csv` and the training logs.*
