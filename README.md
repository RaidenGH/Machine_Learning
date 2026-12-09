# Multi-fruit Detection and Grading (lychee / mangosteen / rambutan)

**What this is for.** This project grades tropical fruit (lychee, mangosteen,
rambutan) for ripeness and identity using computer vision. It detects fruit in
field photos, crops each fruit, and classifies its ripeness (and, for rambutan,
distinguishes whole fruit from peel). The goal is a reusable, configuration-
driven pipeline that can absorb new fruits without rewriting code.

**What we did.** We built one pipeline (`datasets.yaml` + 7 scripts) that audits,
prepares (leakage-free, scene-aware splits), trains YOLOv8n detectors and a
MobileNetV2 classifier, and reports standard metrics. Concrete results:
- Lychee ripeness detector: mAP50 0.906 (test).
- Lychee ripeness classifier: 85.3% accuracy (macro F1 0.859).
- Rambutan detector: mAP50 0.902 (test).
- Fruit-identity classifier (lychee/mangosteen/rambutan): 100.0% accuracy.
- Multi-fruit and mangosteen-only detectors are in progress/partial.

One pipeline, three fruits, three models:

| model | classes | fruit |
|---|---|---|
| `ripeness` | 5 | lychee unripe / semi-ripe / ripe + mangosteen unripe / ripe |
| `rambutan-detect` | 2 | rambutan / rambutan-peel |

Every dataset is declared in **`datasets.yaml`**; nothing is hardcoded to one
fruit and the class list is generated from the config.

## Datasets
```
250605/ 250610_table/ 250611_rain/ 250612/   # lychee: <date>/detection/raw/full/{images,labels}
mangosteen/{train,valid,test}/{images,labels}  # 12,217 images, 2 ripeness classes
rambutan_detect/{train,valid,test}/{images,labels}  # 647 images, 2 classes (rambutan / rambutan-peel)
Rambutan Detection/{train}/images              # 627-image Roboflow export (source for the merge)
```
Image and label files share a name (`mangosteen_00042_01.jpg` +
`mangosteen_00042_01.txt`); the trailing number is the copy index, so all
copies of one source photo stay grouped. Lychee images come from the public
RGB-D dataset by Zhang et al. (2025) - cite it in the report. The rambutan
set is merged from two Roboflow exports (20 + 627 images) into `rambutan_detect/`.

## Run
```
pip install -r requirements.txt

python 01_audit.py --preview            # counts + preview_<fruit>_id<id>.jpg
python 02_prepare.py --model ripeness   # -> prepared/ (detection set + crops)
python 02_prepare.py --model rambutan-detect --out prepared_rambutan_detect

python 03_train_detect.py --data prepared/detection/data.yaml --epochs 40 --name fruits_ripeness
python 03_train_detect.py --data prepared_rambutan_detect/detection/data.yaml --epochs 40 --name rambutan_detect
python 04_train_classify.py --data prepared/classification --epochs 20

python 05_predict.py --mode classify --image crop.jpg
python 05_predict.py --mode detect --image tree.jpg --weights results/fruits_ripeness/weights/best.pt
```
`02_prepare.py` never mixes copies of one photo across splits, and augmentation
happens during training instead of on disk. It prints the total number of
cropped fruit samples = your dataset size.

For a fruit-identity classifier (lychee / mangosteen / rambutan), merge the
prepared crop folders first:
```
python merge_to_fruit_id.py --src prepared/classification prepared_rambutan_detect/classification \
  --out prepared_fruit_id --max-per-class 1500
python 04_train_classify.py --data prepared_fruit_id --epochs 10 --out results/fruit_id
```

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
   An existing `train/valid/test` layout is used as-is when `split: keep`, and
   the lychee `<date>/detection/raw/full/{images,labels}` layout is supported.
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
