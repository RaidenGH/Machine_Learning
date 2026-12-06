"""Turn your existing crop folders into a FRUIT-IDENTITY dataset
(photo of a fruit -> 'lychee' / 'mangosteen' / 'rambutan').

It reads class folders such as lychee_ripe, lychee_semi-ripe, mangosteen_unripe,
rambutan_anthracnose ... and merges them by the part BEFORE the first underscore,
so every ripeness / disease level becomes ONE fruit class. Your existing
train/val/test splits are kept, so nothing leaks between splits.

Usage (Windows, one line):
  python merge_to_fruit_id.py --src prepared/classification prepared_rambutan/classification --out prepared_fruit_id --max-per-class 1500

Optional: --own-photos my_photos   (my_photos/lychee, my_photos/mangosteen, my_photos/rambutan)
  -> copied to prepared_fruit_id/test_own, never used for training.
Then train:
  python 04_train_classify.py --data prepared_fruit_id --epochs 10 --out results/fruit_id
"""
import argparse
import json
import random
import shutil
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True,
                    help="one or more folders that contain train/ val/ test/")
    ap.add_argument("--out", default="prepared_fruit_id")
    ap.add_argument("--max-per-class", type=int, default=1500,
                    help="cap TRAIN images per fruit (balances classes, trains faster)")
    ap.add_argument("--cap-eval", type=int, default=400,
                    help="cap VAL/TEST images per fruit so one fruit cannot dominate the scores")
    ap.add_argument("--own-photos", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alias", action="append", default=[],
                    help="map a source fruit prefix to another name, e.g. rambutan_detect=rambutan (repeatable)")
    args = ap.parse_args()

    aliases = {}
    for a in args.alias:
        if "=" not in a:
            raise SystemExit(f"bad --alias (expected old=new): {a}")
        old, new = a.split("=", 1)
        aliases[old.strip().lower()] = new.strip().lower()
    # rambutan_detect is the project's rambutan-identity dataset: treat it as 'rambutan'
    aliases.setdefault("rambutan_detect", "rambutan")

    rng = random.Random(args.seed)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)

    # gather: split -> fruit -> [files]
    pool = {"train": {}, "val": {}, "test": {}}
    for src in map(Path, args.src):
        for sp in pool:
            sp_dir = src / sp
            if not sp_dir.exists():
                print(f"  (skip: {sp_dir} not found)")
                continue
            for cls_dir in sorted(p for p in sp_dir.iterdir() if p.is_dir()):
                fruit = cls_dir.name.split("_")[0].lower()
                fruit = aliases.get(fruit, fruit)
                files = [f for f in cls_dir.iterdir() if f.suffix.lower() in EXTS]
                pool[sp].setdefault(fruit, []).extend(files)

    fruits = sorted(set().union(*[set(d) for d in pool.values()]))
    if len(fruits) < 2:
        raise SystemExit(f"Found only these fruits: {fruits}. Check --src paths.")
    print("Fruits found:", fruits)

    stats = {}
    for sp, per in pool.items():
        cap = args.max_per_class if sp == "train" else args.cap_eval
        for fruit in fruits:
            files = per.get(fruit, [])
            rng.shuffle(files)
            files = files[:cap]
            d = out / sp / fruit
            d.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(files):
                shutil.copy2(f, d / f"{f.parent.name}__{i}_{f.name}")
            stats.setdefault(sp, {})[fruit] = len(files)

    if args.own_photos:
        for fruit in fruits:
            src = Path(args.own_photos) / fruit
            if not src.exists():
                print(f"  (no own photos for {fruit})")
                continue
            d = out / "test_own" / fruit
            d.mkdir(parents=True, exist_ok=True)
            n = 0
            for f in sorted(src.iterdir()):
                if f.suffix.lower() in EXTS:
                    shutil.copy2(f, d / f.name)
                    n += 1
            stats.setdefault("test_own", {})[fruit] = n

    print()
    for sp, d in stats.items():
        print(f"{sp:>9}: {d}  total {sum(d.values())}")
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    low = [f for f, n in stats["train"].items() if n < 1000]
    if low:
        print(f"\nNOTE: fewer than 1000 training crops for {low}. Add more sources if "
              "your professor needs 1000+ per fruit.")


if __name__ == "__main__":
    main()
