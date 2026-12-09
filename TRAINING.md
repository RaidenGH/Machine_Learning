# Training cheat sheet

Copy-paste commands for retraining every model in this project. Run from the repository root.

## Before you start

```bash
python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```

You need CUDA available (a 6 GB GPU is enough with the low-memory settings below).

## What is already prepared

| Prepared set | Contents | Classes |
| --- | --- | --- |
| `prepared/detection` | lychee + mangosteen, 5 classes | ripeness + fruit |
| `prepared/classification` | lychee + mangosteen crops | 5 class folders |
| `prepared_rambutan_detect/detection` | rambutan + rambutan-peel, 2 classes | rambutan, rambutan-peel |
| `prepared_rambutan_detect/classification` | rambutan + rambutan-peel crops | 2 class folders |
| `prepared_lychee/*` | lychee only (build with recipe 1) | 3 ripeness classes |
| `prepared_fruit_id/*` | lychee + mangosteen + rambutan crops | 3 fruit classes (build via merge) |

`prepared/` is the **multi-fruit** set (lychee + mangosteen). Rambutan is its own model (`rambutan-detect`) and its own identity class for the fruit-id classifier.

## Recipes

### 1. Lychee ripeness detector (3 classes, YOLOv8n)

```bash
python 02_prepare.py --model ripeness --fruit lychee --out prepared_lychee
python 03_train_detect.py --data prepared_lychee/detection/data.yaml --epochs 80 --name lychee_yolov8n
```

Recorded result: mAP50 0.906, mAP50-95 0.753 (current run; prior run 0.909 / 0.757).

### 2. Lychee ripeness classifier (MobileNetV2)

```bash
python 04_train_classify.py --data prepared_lychee/classification --epochs 10 --out results/classifier
```

Recorded result: test accuracy 0.853, macro F1 0.859. Input size is fixed at 224, so there is no `--imgsz` flag.

### 3. Multi-fruit ripeness detector (5 classes) — low memory

```bash
python 03_train_detect.py --data prepared/detection/data.yaml --epochs 40 --batch 4 --imgsz 512 --name fruits_ripeness
```

This is the run that previously stopped with `Insufficient memory` at batch 16 / 640 px.

### 4. Rambutan detector (2 classes: rambutan + rambutan-peel) — low memory

```bash
python 03_train_detect.py --data prepared_rambutan_detect/detection/data.yaml --epochs 40 --batch 8 --imgsz 512 --name rambutan_detect
```

Prepared from the merged `rambutan_detect/` dataset (original 18 images + 627-image "Rambutan Detection" set split 80/10/10).

Recorded result: mAP50 0.902, mAP50-95 0.854 (test; P 0.946, R 0.861).

### 5. Fruit-identity classifier (lychee / mangosteen / rambutan)

```bash
python merge_to_fruit_id.py --src prepared/classification prepared_rambutan_detect/classification --out prepared_fruit_id --max-per-class 1500
python 04_train_classify.py --data prepared_fruit_id --epochs 10 --out results/fruit_id
```

Note: rambutan crops come from `prepared_rambutan_detect/classification`, so they include both rambutan and rambutan-peel boxes (both treated as the `rambutan` fruit class via the `rambutan_detect=rambutan` alias).

Recorded result: test accuracy 1.000, macro F1 1.000 (lychee 400, mangosteen 400, rambutan 83 crops).

### Rebuild everything from raw images

```bash
python 01_audit.py --preview
python 02_prepare.py --model ripeness
python 02_prepare.py --model rambutan-detect --out prepared_rambutan_detect
python merge_to_fruit_id.py --src prepared/classification prepared_rambutan_detect/classification --out prepared_fruit_id --max-per-class 1500
```

## Low-memory settings

The GPU has 6 GB. Detection is the bottleneck; reduce in this order until the run starts:

| Setting | Try |
| --- | --- |
| `--batch` | `16` (only for 1 fruit / 3 classes) → `8` → `4` → `2` |
| `--imgsz` | `640` → `512` → `416` |
| `--workers` | `0` on Windows to avoid DataLoader hangs |

The classifier is lighter: `--batch 32` usually fits, drop to `16` if not.

## Watching a run

- Progress and per-epoch metrics: `results/<name>/results.csv`
- Curves and confusion matrix: `results/<name>/results.png`, `results/<name>/confusion_matrix.png`
- Final test metrics: printed at the end and written to `results/<name>/test_metrics.json`

## Rules of thumb

- **Always use a new `--name`.** Runs are saved with `exist_ok=True`, so reusing a name overwrites that folder.
- Training stops safely with Ctrl+C, but the scripts do not expose `--resume`; restarting starts a fresh run.
- `--fraction 0.1` gives a fast smoke test before committing to a full run.
- Report only completed runs. The 5-class run is still in progress; do not quote its partial metrics as final.

## After training

```bash
python 05_predict.py --mode detect --image path/to/image.jpg --weights results/<name>/weights/best.pt
python 05_predict.py --mode classify --image path/to/image.jpg
```

## Known environment caveats

- The logged runs used torch 2.14.1+cu130 / ultralytics 8.4.210; the current environment may differ. Expect close but not bit-identical numbers — state the versions actually used in the paper.
- Mapping names are `<fruit>_<class>` in `data.yaml`, so a 5-class prepared set always differs from a 3-class one; rebuild with `--fruit` when you need the narrow set.
- Recursive shell searches over the dataset folders are slow (~35k images); restrict greps to config and script files.
