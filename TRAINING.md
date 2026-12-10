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
| `prepared_avocado/detection` | avocado diseases, 5 classes | anthracnose, cercospora-spot, healthy, stem-end-rot, sunblotch |
| `prepared_avocado/classification` | avocado disease crops | 5 class folders |
| `prepared_mangosteen/*` | mangosteen ripe / unripe | 2 classes |
| `prepared_rambutan_detect/detection` | rambutan + rambutan-peel, 2 classes | rambutan, rambutan-peel |
| `prepared_rambutan_detect/classification` | rambutan + rambutan-peel crops | 2 class folders |
| `prepared_fruit_id/*` | fruit-identity crops | 3 fruit classes (build via merge) |

Each fruit is its own model (`ripeness`, `rambutan-detect`, `avocado-detect`), chosen by the
`model:` field in `datasets.yaml`.

## Recipes

### 1. Avocado disease detector (5 classes, YOLOv8n) — low memory

```bash
python 02_prepare.py --model avocado-detect --out prepared_avocado
python 03_train_detect.py --data prepared_avocado/detection/data.yaml --epochs 40 --batch 8 --imgsz 512 --name avocado_detect
```

Drop to `--batch 4` if the run stops with `Insufficient memory`. Completed 40/40: **mAP50 0.7913,
mAP50-95 0.5359** (test; P 0.760, R 0.738). `stem-end-rot` has no test boxes, so it has no
per-class score.

### 2. Rambutan detector (2 classes: rambutan + rambutan-peel)

```bash
python 02_prepare.py --model rambutan-detect --out prepared_rambutan_detect
python 03_train_detect.py --data prepared_rambutan_detect/detection/data.yaml --epochs 40 --batch 16 --imgsz 640 --name rambutan_detect
```

Prepared from the merged `rambutan_detect/` dataset (original 20 images + 627-image "Rambutan
Detection" set). Recorded result: **mAP50 0.9024, mAP50-95 0.8542** (test; P 0.946, R 0.861).

### 3. Mangosteen ripeness detector (2 classes) — low memory

```bash
python 02_prepare.py --model ripeness --fruit mangosteen --out prepared_mangosteen
python 03_train_detect.py --data prepared_mangosteen/detection/data.yaml --epochs 40 --batch 4 --imgsz 512 --name mangosteen_yolov8n
```

Completed 40/40: **mAP50 0.9266, mAP50-95 0.7505** (test; P 0.948, R 0.862, 505 test images).
The first attempt stopped at epoch 26; it was finished with
`python 03_train_detect.py --resume --name mangosteen_yolov8n --data prepared_mangosteen/detection/data.yaml`,
which restores the saved schedule and continues the remaining 14 epochs. Always pass `--data` on a
resume: the final test pass uses it, and its default points at the old `prepared/detection/data.yaml`.

### 4. Disease / ripeness classifier (MobileNetV2)

```bash
python 04_train_classify.py --data prepared_avocado/classification --epochs 10 --out results/avocado_cls
python 04_train_classify.py --data prepared_mangosteen/classification --epochs 10 --out results/mangosteen_cls
```

Input size is fixed at 224, so there is no `--imgsz` flag. Use one `--out` per dataset so the
reports do not overwrite each other.

### 5. Fruit-identity classifier (which fruit is in the photo)

```bash
python merge_to_fruit_id.py --src prepared_mangosteen/classification prepared_rambutan_detect/classification prepared_avocado/classification --out prepared_fruit_id --max-per-class 1500
python 04_train_classify.py --data prepared_fruit_id --epochs 10 --out results/fruit_id
```

Recorded result: **99.4% test accuracy** (avocado F1 0.993, mangosteen 0.998, rambutan 0.982,
859 test crops). The 3-class set is what Auto mode in `06_gui.py` uses to pick a detector, so
rebuild it whenever the fruit set changes.

Note: rambutan crops come from `prepared_rambutan_detect/classification`, so they include both
rambutan and rambutan-peel boxes (both treated as the `rambutan` fruit class via the
`rambutan_detect=rambutan` alias).

### Rebuild everything from raw images

```bash
python 01_audit.py --preview
python 02_prepare.py --model avocado-detect --out prepared_avocado
python 02_prepare.py --model rambutan-detect --out prepared_rambutan_detect
python 02_prepare.py --model ripeness --fruit mangosteen --out prepared_mangosteen
python merge_to_fruit_id.py --src prepared_mangosteen/classification prepared_rambutan_detect/classification --out prepared_fruit_id --max-per-class 1500
```

## Low-memory settings

The GPU has 6 GB. Detection is the bottleneck; reduce in this order until the run starts:

| Setting | Try |
| --- | --- |
| `--batch` | `16` (only for the 2-class rambutan set) → `8` → `4` → `2` |
| `--imgsz` | `640` → `512` → `416` |
| `--workers` | `0` on Windows to avoid DataLoader hangs |

The classifier is lighter: `--batch 32` usually fits, drop to `16` if not.

## Watching a run

- Progress and per-epoch metrics: `results/<name>/results.csv`
- Curves and confusion matrix: `results/<name>/results.png`, `results/<name>/confusion_matrix.png`
- Final test metrics: printed at the end and written to `results/<name>/test_metrics.json`

## Rules of thumb

- **Always use a new `--name`.** Runs are saved with `exist_ok=True`, so reusing a name overwrites that folder.
- `Ctrl+C` stops safely, and `--resume` continues from `results/<name>/weights/last.pt` (the flag exists; it is not just `--name` reuse).
- `--fraction 0.1` gives a fast smoke test before committing to a full run.
- Report only completed runs. A run that was interrupted has `results.csv` rows but no trustworthy
  `test_metrics.json`; check the last epoch number first.
- The avocado `stem-end-rot` class has only 21 boxes in train and none in test, so it cannot be
  evaluated on the test split; say so in the report.

## After training

```bash
python 05_predict.py --mode detect --image path/to/image.jpg --weights results/<name>/weights/best.pt
python 05_predict.py --mode classify --image path/to/image.jpg
```

## Known environment caveats

- Earlier runs used torch 2.14.1+cu130 / ultralytics 8.4.210; the current environment is newer.
  Expect close but not bit-identical numbers — state the versions actually used in the paper.
- Mapping names are `<fruit>_<class>` in `data.yaml`, so a 5-class prepared set always differs from
  a 2-class one; rebuild with `--fruit` when you need the narrow set.
- Recursive shell searches over the dataset folders are slow (~20k images); restrict greps to config
  and script files.
