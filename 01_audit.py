"""Step 1 - Look at the datasets: images/boxes per folder and per class id, plus
preview grids so you can confirm each dataset's label -> ripeness mapping.

Usage:
  python 01_audit.py --preview
  python 01_audit.py --fruit mangosteen --preview
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from common import (class_names, crop_box, find_samples, label_map, load_fruits,
                    models_of, read_labels, select_fruits)


def display_key(img):
    """Group the report by date folder when there is one, else by folder."""
    for part in reversed(img.parts):
        if len(part) >= 6 and part[:6].isdigit():
            return part
    holder = img.parent.parent if img.parent.name.lower() == "images" else img.parent
    return holder.name


def preview_grid(samples, cid, tile=128, cols=6, rows=2, min_px=24):
    """Build a one-crop-per-image grid for class id `cid` (None if no boxes)."""
    sheet = Image.new("RGB", (tile * cols, tile * rows), "white")
    n = 0
    for _, img_p, lab in samples:
        hit = next((b for b in read_labels(lab) if b[0] == cid), None)
        if hit is None:
            continue
        img = Image.open(img_p).convert("RGB")
        crop, (cw, ch) = crop_box(img, hit)
        if cw < min_px or ch < min_px:
            continue
        sheet.paste(crop.resize((tile, tile)), ((n % cols) * tile, (n // cols) * tile))
        n += 1
        if n >= cols * rows:
            break
    return sheet if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="datasets.yaml")
    ap.add_argument("--fruit", action="append",
                    help="only this fruit (repeatable); default is every fruit")
    ap.add_argument("--model", default=None, help="only the fruits of one model")
    ap.add_argument("--out", default="results")
    ap.add_argument("--preview", action="store_true",
                    help="save preview_<fruit>_id<id>.jpg grids to check the mapping")
    args = ap.parse_args()

    fruits = select_fruits(load_fruits(args.config), args.model)
    names = class_names(fruits)
    wanted = args.fruit or list(fruits)
    unknown = [f for f in wanted if f not in fruits]
    if unknown:
        raise SystemExit(f"Not in {args.config}: {unknown}. Known: {list(fruits)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []          # (fruit, scene, image_count, {class_id: boxes})
    seen_ids = set()

    for fruit in wanted:
        fc = fruits[fruit]
        samples = find_samples(fruit, fc)
        print(f"\n=== {fruit}  ({fc['layout']}, root: {fc['root']}) ===")
        if not samples:
            print("  no labelled images found - check 'root' in datasets.yaml")
            continue

        per_scene = defaultdict(Counter)
        total_cls = Counter()
        for _, img_p, lab in samples:
            scene = display_key(img_p)
            per_scene[scene]["images"] += 1
            for b in read_labels(lab):
                per_scene[scene][b[0]] += 1
                total_cls[b[0]] += 1

        ids = sorted(total_cls)
        seen_ids |= set(ids)
        mapping = label_map(fruit, fruits, names)
        print(f"  images: {len(samples)}   boxes: {sum(total_cls.values())}   "
              f"scenes: {len(per_scene)}")
        print("  mapping: " + "  ".join(f"id{i}->{fc['labels'].get(i, 'UNMAPPED')}" for i in ids))
        missing = [i for i in ids if i not in mapping]
        if missing:
            print(f"  WARNING: class ids {missing} are not in datasets.yaml, those boxes "
                  f"would be skipped. Add them under '{fruit}: labels:'.")
        print("  {:<26}{:>8}".format("scene", "images") + "".join(f"{'id'+str(i):>9}" for i in ids))
        for scene in sorted(per_scene):
            print("  {:<26}{:>8}".format(scene, per_scene[scene]["images"])
                  + "".join(f"{per_scene[scene][i]:>9}" for i in ids))
            rows.append((fruit, scene, per_scene[scene]["images"],
                         {i: per_scene[scene][i] for i in ids}))
        rows.append((fruit, "TOTAL", len(samples), dict(total_cls)))
        print("  {:<26}{:>8}".format("TOTAL", len(samples))
              + "".join(f"{total_cls[i]:>9}" for i in ids))
        per_class = Counter()
        for raw_id, n_boxes in total_cls.items():
            if raw_id in mapping:
                per_class[names[mapping[raw_id]]] += n_boxes
        print("  -> classes: " + ", ".join(
            f"{n}={per_class[n]}" for n in names if n.startswith(fruit + "_")))

        if not args.preview:
            continue
        for cid in sorted(set(ids) | set(fc["labels"])):
            sheet = preview_grid(samples, cid)
            if sheet is None:
                print(f"  id{cid}: no usable crops, skipped")
                continue
            p = out / f"preview_{fruit}_id{cid}.jpg"
            sheet.save(p)
            print(f"  saved {p}  (configured as '{fc['labels'].get(cid, 'UNMAPPED')}')")

    header = ["fruit", "scene", "images"] + [f"class_{i}" for i in sorted(seen_ids)]
    with open(out / "audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for fruit, scene, nimg, counts in rows:
            w.writerow([fruit, scene, nimg] + [counts.get(i, "") for i in sorted(seen_ids)])

    all_fruits = load_fruits(args.config)
    print(f"\nCanonical model classes ({len(names)}): {names}")
    print(f"Models: " + "; ".join(f"{m}={fs}" for m, fs in models_of(all_fruits).items()))
    print(f"Saved {out / 'audit.csv'}")


if __name__ == "__main__":
    main()
