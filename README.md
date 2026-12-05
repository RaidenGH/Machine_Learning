# Multi-fruit Detection and Grading (lychee / mangosteen / rambutan)

One pipeline, three fruits, two trained models:

| model | classes | fruit |
|---|---|---|
| `ripeness` | 5 | lychee unripe / semi-ripe / ripe + mangosteen unripe / ripe |
| `rambutan-disease` | 3 | anthracnose / fruit-rot / powdery-mildew |

Every dataset is declared in **`datasets.yaml`**; nothing is hardcoded to one
fruit and the class list is generated from the config.

## Datasets
```
250605/ 250610_table/ 250611_rain/ 250612/   # lychee: <date>/detection/raw/full/{images,labels}
mangosteen/{train,valid,test}/{images,labels}  # 12,217 images, 2 ripeness classes
rambutan/{train,valid,test}/{images,labels}    # 23,573 images, 3 disease classes
```
Image and label files share a name (`mangosteen_00042_01.jpg` +
`mangosteen_00042_01.txt`); the trailing number is the copy index, so all
copies of one source photo stay grouped. Lychee images come from the public
RGB-D dataset by Zhang et al. (2025) - cite it in the report.

## Run
```
pip install -r requirements.txt

python 01_audit.py --preview            # counts + preview_<fruit>_id<id>.jpg
python 02_prepare.py --model ripeness   # -> prepared/ (detection set + crops)
python 02_prepare.py --model rambutan-disease --out prepared_rambutan --no-crops

python 03_train_detect.py --data prepared/detection/data.yaml --epochs 40 --name fruits_ripeness
python 03_train_detect.py --data prepared_rambutan/detection/data.yaml --epochs 40 --name rambutan_disease
python 04_train_classify.py --data prepared/classification --epochs 20

python 05_predict.py --mode classify --image crop.jpg
python 05_predict.py --mode detect --image tree.jpg --weights results/fruits_ripeness/weights/best.pt
```
`02_prepare.py` never mixes copies of one photo across splits, and augmentation
happens during training instead of on disk. It prints the total number of
cropped fruit samples = your dataset size.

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
  training_curves.png,test_report.txt,best.pt}`, and per-run
  `results/<name>/{weights/best.pt,test_metrics.json}`.
- Add your own labelled photos to any of the folders to extend the dataset.
