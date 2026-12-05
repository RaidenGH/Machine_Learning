"""Step 2 - Build clean train/val/test sets for every fruit in datasets.yaml.

Only ORIGINAL photos are used (the released lychee split mixes in augmented
copies of the same image, which leaks between train and test). Splitting happens
per scene - see 'group' in datasets.yaml - and augmentation is applied on the
fly during training, so nothing leaks.

Creates:
  <out>/detection/{images,labels}/{train,val,test} + data.yaml   (for YOLO)
  <out>/classification/{train,val,test}/<fruit>_<ripeness>/*.jpg (cropped fruit)

Usage:
  python 02_prepare.py
  python 02_prepare.py --split date --test-date 250612
  python 02_prepare.py --fruit lychee --fruit mangosteen
"""
import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from common import (class_names, crop_box, find_samples, label_map, load_fruits,
                    models_of, read_labels, scene_date, select_fruits, split_of)


def keep_splits(samples):
    """Use the dataset's own train/valid/test folders as they are."""
    picks = {"train": [], "val": [], "test": []}
    stray = 0
    for s in samples:
        split = split_of(s[1])
        if split is None:
            stray += 1
            continue
        picks[split].append(s)
    if stray:
        raise SystemExit(f"{stray} images are not inside a train/valid/test folder - "
                         f"set 'split: auto' for this dataset.")
    return picks


def split_samples(samples, mode, test_date, seed, test_frac=0.1, val_frac=0.1):
    """Split by scene so copies of one photo cannot straddle two splits."""
    rng = random.Random(seed)
    if mode == "date":
        test = [s for s in samples if test_date in scene_date(s[1])]
        if not test:
            raise SystemExit(f"No image lives under a folder containing '{test_date}'.")
        rest = [s for s in samples if test_date not in scene_date(s[1])]
    else:
        test, rest = [], list(samples)

    scenes = defaultdict(list)
    for s in rest:
        scenes[s[0]].append(s)
    keys = list(scenes)
    rng.shuffle(keys)
    n_test = 0 if mode == "date" else max(1, int(test_frac * len(keys)))
    n_val = max(1, int(val_frac * len(keys)))
    if mode != "date":
        test = [s for k in keys[:n_test] for s in scenes[k]]
    val = [s for k in keys[n_test:n_test + n_val] for s in scenes[k]]
    train = [s for k in keys[n_test + n_val:] for s in scenes[k]]
    return {"train": train, "val": val, "test": test}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="datasets.yaml")
    ap.add_argument("--fruit", action="append",
                    help="only this fruit (repeatable); default is every fruit in the model")
    ap.add_argument("--model", default=None,
                    help="only the fruits assigned to this model in datasets.yaml")
    ap.add_argument("--no-crops", action="store_true",
                    help="skip the classification crops (detection-only dataset)")
    ap.add_argument("--data-root", default=None, help="override the lychee folder")
    ap.add_argument("--out", default="prepared", help="output dir (default: prepared)")
    ap.add_argument("--split", choices=["random", "date"], default="random",
                    help="'date' holds out one whole day as the test set (harder, more honest)")
    ap.add_argument("--test-date", default="250612", help="folder name to hold out with --split date")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-crop", type=int, default=24, help="skip crops smaller than this (px)")
    args = ap.parse_args()

    fruits = select_fruits(load_fruits(args.config), args.model)
    if args.model:
        print(f"model '{args.model}': {list(fruits)}")
    if args.data_root:
        if "lychee" not in fruits:
            raise SystemExit("--data-root only applies to the lychee dataset.")
        fruits["lychee"]["root"] = Path(args.data_root)
    wanted = args.fruit or list(fruits)
    unknown = [f for f in wanted if f not in fruits]
    if unknown:
        raise SystemExit(f"Not in {args.config}: {unknown}. Known: {list(fruits)}")
    # only the classes of the fruits actually being written, so --fruit lychee
    # does not leave empty mangosteen classes in data.yaml
    names = class_names({f: fruits[f] for f in fruits if f in wanted})

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    det, cls = out / "detection", out / "classification"
    summary = {"model": args.model, "split_mode": args.split, "seed": args.seed,
               "test_date": args.test_date if args.split == "date" else None,
               "classes": names, "images": {}, "crops": {}, "skipped_boxes": {}}
    totals = Counter()

    for fruit in wanted:
        fc = fruits[fruit]
        samples = find_samples(fruit, fc)
        print(f"\n{fruit}: {len(samples)} labelled images in {fc['root']}")
        if not samples:
            print("  WARNING: nothing found - check 'root' / 'layout' in datasets.yaml")
            continue
        mapping = label_map(fruit, fruits, names)
        if fc["split"] == "keep":
            splits = keep_splits(samples)
        else:
            splits = split_samples(samples, args.split, args.test_date, args.seed)

        for split, items in splits.items():
            img_out, lab_out = det / "images" / split, det / "labels" / split
            img_out.mkdir(parents=True, exist_ok=True)
            lab_out.mkdir(parents=True, exist_ok=True)
            if not args.no_crops:
                for name in names:
                    (cls / split / name).mkdir(parents=True, exist_ok=True)

            crop_count, skipped = Counter(), 0
            for _, img_p, lab_p in items:
                # datasets often already name files after the fruit
                # (rambutan_00001_01.jpg), so only prefix when it is missing
                stem = (img_p.stem if img_p.stem.startswith(f"{fruit}_")
                        else f"{fruit}_{img_p.stem}")
                kept = [(mapping[b[0]], *b[1:]) for b in read_labels(lab_p)
                        if b[0] in mapping]
                skipped += len(read_labels(lab_p)) - len(kept)

                shutil.copy2(img_p, img_out / (stem + img_p.suffix))
                (lab_out / (stem + ".txt")).write_text("".join(
                    f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in kept))

                if args.no_crops:
                    continue
                img = Image.open(img_p).convert("RGB")
                for k, box in enumerate(kept):
                    crop, (cw, ch) = crop_box(img, box)
                    if cw < args.min_crop or ch < args.min_crop:
                        continue
                    name = names[box[0]]
                    crop.save(cls / split / name / f"{stem}_{k}.jpg", quality=95)
                    crop_count[name] += 1

            key = f"{fruit}/{split}"
            summary["images"][key] = len(items)
            summary["crops"][key] = dict(crop_count)
            if skipped:
                summary["skipped_boxes"][key] = skipped
            totals.update(crop_count)
            print(f"  {split:>5}: {len(items):>5} images | {sum(crop_count.values()):>5} crops "
                  f"{dict(crop_count)}" + (f" | {skipped} boxes skipped" if skipped else ""))

    for split in ("train", "val", "test"):
        split_dir = det / "images" / split
        if not split_dir.exists() or not any(split_dir.iterdir()):
            print(f"WARNING: the {split} split is empty - YOLO training will fail.")

    yaml = [f"path: {det.resolve()}", "train: images/train", "val: images/val",
            "test: images/test", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
    (det / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")

    summary["total_crops"] = sum(totals.values())
    summary["class_totals"] = dict(totals)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nClasses ({len(names)}): {names}")
    print(f"Total cropped fruit: {summary['total_crops']}  {dict(totals)}")
    print(f"Detection config: {det / 'data.yaml'}")


if __name__ == "__main__":
    main()
