# Fruit Detection and Grading (mangosteen / rambutan / avocado)

**What this is for.** This project finds fruit in photos and grades its state using
computer vision: ripeness for mangosteen, whole fruit vs. peel for rambutan, and
post-harvest disease for avocado. It detects fruit in field photos, crops each
fruit, and classifies ripeness/disease. The goal is a reusable,
configuration-driven pipeline that can absorb new fruits without rewriting code.

**What we did.** We built one pipeline (`datasets.yaml` + 7 scripts) that audits,
prepares (leakage-free, scene-aware splits), trains YOLOv8n detectors and a
MobileNetV2 classifier, and reports standard metrics. Current status:

| Model | Classes | Status | Test result |
|---|---|---|---|
| `rambutan-detect` | 2 | complete, 40 epochs | mAP50 **0.9024**, mAP50-95 0.8542 |
| `ripeness` (mangosteen) | 2 | complete, 40 epochs | mAP50 **0.9266**, mAP50-95 0.7505 |
| `avocado-detect` | 5 | complete, 40 epochs | mAP50 **0.7913**, mAP50-95 0.5359 |
| `other-detect` | 2 | complete, 60 epochs | mAP50 **0.6114**, mAP50-95 0.4947 |
| `ripeness` (mangosteen grade) | 3 | complete, 60 epochs | mAP50 **0.9730**, mAP50-95 0.7441 |
| fruit identity | 5 | complete, 10 epochs | 98.5% accuracy (test) |

One pipeline, five classes:

| model | classes | fruit |
|---|---|---|
| `ripeness` | 2 | mangosteen unripe / ripe |
| `ripeness` | 3 | mangosteen grade: export / develop / steam (new `Mangosteen1` photos only) |
| `rambutan-detect` | 2 | rambutan / rambutan-peel |
| `avocado-detect` | 5 | anthracnose / cercospora-spot / healthy / stem-end-rot / sunblotch |
| `other-detect` | 2 | stone / hand (training ground truth, not a GUI mode) |

Every dataset is declared in **`datasets.yaml`**; nothing is hardcoded to one
fruit and the class list is generated from the config.

## Datasets
```
mangosteen/{train,valid,test}/{images,labels}  # 12,217 images, 2 ripeness classes
rambutan_detect/{train,valid,test}/{images,labels}  # 647 images, 2 classes (rambutan / rambutan-peel)
Rambutan Detection/{train}/images              # 627-image Roboflow export (source for the merge)
avocado/{train,valid,test}/{images,labels}     # 6,890 images, 5 disease classes
stones/{train,valid,test}/{images,labels}      # 113 images, 270 stone boxes
stone1/{train,valid}/{images,labels}          # 85-image Roboflow stone set (merged into stones/)
hand/{train,valid,test}/{images,labels}       # 180 images, 1 hand each (polygons)
Mangosteen1/{train,valid,test}/{images,labels}  # 200 images, 3 grade classes (export/develop/steam)
```
Image and label files share a name (`mangosteen_00042_01.jpg` +
`mangosteen_00042_01.txt`); the trailing number is the copy index, so all
copies of one source photo stay grouped. The rambutan set is merged from two
Roboflow exports (20 + 627 images) into `rambutan_detect/`; the avocado set is a
single Roboflow export (6,890 images, CC BY 4.0). Both are attributed in
`Info.md`.

## Run
```
pip install -r requirements.txt

python 01_audit.py --preview            # counts + preview_<fruit>_id<id>.jpg
python 02_prepare.py --model ripeness --fruit mangosteen --out prepared_mangosteen
python 02_prepare.py --model rambutan-detect --out prepared_rambutan_detect
python 02_prepare.py --model avocado-detect --out prepared_avocado
python 02_prepare.py --model other-detect --out prepared_other

python 03_train_detect.py --data prepared_rambutan_detect/detection/data.yaml --epochs 40 --name rambutan_detect
python 03_train_detect.py --data prepared_avocado/detection/data.yaml --epochs 40 --batch 8 --imgsz 512 --name avocado_detect
python 03_train_detect.py --data prepared_other/detection/data.yaml --epochs 60 --batch 8 --imgsz 640 --name other_detect
python 04_train_classify.py --data prepared_avocado/classification --epochs 10 --out results/avocado_cls

python 05_predict.py --mode classify --image crop.jpg
python 05_predict.py --mode detect --image tree.jpg --weights results/avocado_detect/weights/best.pt
```
`02_prepare.py` never mixes copies of one photo across splits, and augmentation
happens during training instead of on disk. It prints the total number of
cropped fruit samples = your dataset size.

For a fruit-identity classifier (which fruit is in the photo), merge the prepared
crop folders first:
```
python merge_to_fruit_id.py --src prepared_mangosteen/classification prepared_rambutan_detect/classification \
  prepared_avocado/classification prepared_other/classification \
  --out prepared_fruit_id --max-per-class 1500
python 04_train_classify.py --data prepared_fruit_id --epochs 10 --out results/fruit_id
```
Older checkpoints trained before the fruit set changed (the multi-fruit detector
`results/fruits_ripeness2/`) still contain a retired lychee class. It is never
shown: `06_gui.py` and `05_predict.py` drop it from the output.

## Desktop demo
```
python 06_gui.py
```
A window opens: **Open image…** → **Analyze** (drag a photo onto the window or
press Ctrl+V to use the clipboard). Pick a mode (Auto, Mangosteen ripeness,
Rambutan only, Avocado disease) and a confidence threshold. In
Auto mode the identity classifier decides which fruit is in the photo, then only
the matching detector runs, so one fruit model never labels another fruit.
The classifier reads the photo plus nine overlapping windows and keeps the best
score per fruit, because it was trained on tight fruit crops and a whole photo
of a pile confuses it.

Mangosteen has two detectors: the old 2-class model names ripe/unripe and the
new 3-class model (`results/mangosteen_grade_only`) names the grade. Auto mode
runs both and puts the two labels on one box, e.g. "Ripe, Grade Export
Mangosteen 90%". Two trained YOLO models cannot be merged into one file, so they
stay separate and run together.

## Portable Windows app
```
python build_app.py
```
This makes `dist/MangosteenInspector/`. Copy that folder to any Windows PC and
double-click `MangosteenInspector.exe`. No Python and no install step is needed.
The folder holds the models in `results/`, so you can swap a `best.pt` and the
app picks it up on the next start.

It is a folder, not one file, on purpose: torch with CUDA and the CV libraries
are about 5 GB, and a single-file build must unpack all of it into a temp folder
on every start. The folder is about 5 GB; it runs on another PC without Python.
The build ends with a self check: it runs
`MangosteenInspector.exe --check`, which loads all six models and writes
`dist/MangosteenInspector/check.txt`.

**Weight initialisation.** Detection starts from the COCO-pretrained
`yolov8n.pt` (fast convergence). Add `--model yolov8n.yaml` to
`03_train_detect.py` to train from randomly initialised weights instead - fully
self-trained, but it needs far more epochs and finishes noticeably worse on
datasets this size. Same story for `models.MobileNet_V2_Weights` in
`04_train_classify.py`.

## Adding a fruit
1. Put the files in place:
   ```
   <fruit>/images/*.jpg + <fruit>/labels/*.txt       # any folder named "images"
   ```
   An existing `train/valid/test` layout is used as-is when `split: keep`.
2. Add an entry under `fruits:` in `datasets.yaml` (folder, layout, `model`).
3. Find that dataset's class ids:
   ```
   python 01_audit.py --fruit <fruit> --preview
   ```
   Open `results/preview_<fruit>_id0.jpg`, `id1`, ... and note which id is
   unripe / semi-ripe / ripe. IDs differ per dataset - confirm them visually.
4. Put the mapping in `datasets.yaml`, e.g. `labels: {0: ripe, 1: unripe}`.
5. Re-run `02_prepare.py --model <model>`; the class list grows automatically.

`group:` controls what counts as one scene when splitting (`none` / `folder` /
`date`), so augmented copies or photos of one branch stay in a single split.

## Notes
- Outputs: `results/audit.csv`, `results/classifier/{confusion_matrix.png,
  training_curves.png,test_report.txt,best.pt}`, `results/rambutan_detect/...`,
  and per-run `results/<name>/{weights/best.pt,test_metrics.json}`.
- Add your own labelled photos to any of the folders to extend the dataset.
- Datasets are third-party Roboflow exports (CC BY 4.0) - keep the attribution
  when you reuse or publish the numbers.
