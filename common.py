"""Shared helpers for the multi-fruit project (mangosteen / rambutan / avocado).

Every dataset is described in datasets.yaml. Each dataset's own class ids are
mapped to canonical classes of the form "<fruit>_<ripeness>" - e.g.
"mangosteen_ripe" - so a single model can serve several fruits at once.
"""
from pathlib import Path

import yaml

RIPENESS = ["unripe", "semi-ripe", "ripe"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CONFIG_PATH = Path(__file__).with_name("datasets.yaml")


def load_fruits(path=CONFIG_PATH):
    """Read datasets.yaml -> {fruit: {root, layout, labels, group}}."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    fruits = cfg.get("fruits") or {}
    if not fruits:
        raise SystemExit(f"No fruits defined in {path}.")
    for name, fc in fruits.items():
        if not fc.get("labels"):
            raise SystemExit(f"Fruit '{name}' has no 'labels' mapping in {path}.")
        fc["labels"] = {int(k): str(v) for k, v in fc["labels"].items()}
        fc["root"] = Path(fc.get("root", ".")).expanduser()
        fc.setdefault("layout", "yolo")
        fc.setdefault("group", "none")
        fc.setdefault("model", "default")
        fc.setdefault("split", "auto")
        if fc["layout"] not in ("lychee_raw", "yolo"):
            raise SystemExit(f"Fruit '{name}': unknown layout '{fc['layout']}'.")
        if fc["group"] not in ("none", "folder", "date"):
            raise SystemExit(f"Fruit '{name}': unknown group mode '{fc['group']}'.")
        if fc["split"] not in ("auto", "keep"):
            raise SystemExit(f"Fruit '{name}': unknown split mode '{fc['split']}'.")
    return fruits


def models_of(fruits):
    """{model name: [fruit, ...]} in config order."""
    out = {}
    for fruit, fc in fruits.items():
        out.setdefault(fc.get("model", "default"), []).append(fruit)
    return out


def select_fruits(fruits, model=None):
    """The fruits that belong to one model (every fruit when model is None)."""
    if model is None:
        return dict(fruits)
    picked = {f: fc for f, fc in fruits.items() if fc.get("model", "default") == model}
    if not picked:
        raise SystemExit(f"No fruit is assigned to model '{model}'. "
                         f"Known models: {sorted(models_of(fruits))}")
    return picked


def split_of(img):
    """'train' / 'val' / 'test' taken from the folder layout (None if absent)."""
    for part in reversed(img.parts):
        low = part.lower()
        if low in ("train", "valid", "val", "test"):
            return "val" if low in ("valid", "val") else low
    return None


def class_names(fruits):
    """Canonical detection classes, in a stable order."""
    names = []
    for fruit, fc in fruits.items():
        rips = set(fc["labels"].values())
        names += [f"{fruit}_{r}" for r in RIPENESS if r in rips]
        names += [f"{fruit}_{r}" for r in sorted(rips - set(RIPENESS))]
    return names


def label_map(fruit, fruits, names):
    """Dataset class id -> canonical class id, for one fruit."""
    return {raw_id: names.index(f"{fruit}_{rip}")
            for raw_id, rip in fruits[fruit]["labels"].items()
            if f"{fruit}_{rip}" in names}


def _scene(img, mode):
    """What counts as one photo/scene when splitting, so copies stay together."""
    if mode == "none":
        return img.stem
    holder = img.parent.parent if img.parent.name.lower() == "images" else img.parent
    if mode == "folder":
        return holder.name
    for part in reversed(img.parts):  # mode == "date": nearest <date> folder
        if len(part) >= 6 and part[:6].isdigit():
            return part
    return img.stem


def scene_date(img):
    """Nearest <date> folder above the image (falls back to the file stem)."""
    return _scene(img, "date")


def find_samples(fruit, cfg):
    """Return [(scene, image_path, label_path)] for one dataset.

    layout 'lychee_raw': <date>/detection/raw/full/{images,labels}
    layout 'yolo':       every folder named 'images' with a sibling 'labels'
    """
    root = cfg["root"]
    if not root.exists():
        raise SystemExit(f"Dataset root for '{fruit}' not found: {root}")
    if cfg["layout"] == "lychee_raw":
        img_dirs = sorted(root.rglob("raw/full/images"))
    else:
        img_dirs = sorted(p for p in root.rglob("images") if p.is_dir())

    samples = []
    for img_dir in img_dirs:
        label_dir = img_dir.parent / "labels"
        if not label_dir.is_dir():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            lab = label_dir / (img.stem + ".txt")
            if lab.exists():
                samples.append((_scene(img, cfg["group"]), img, lab))
    return samples


def read_labels(label_path):
    """Read a YOLO txt file -> list of (cls, xc, yc, w, h), all normalised.

    Detection labels hold 5 numbers (class + box).  Segmentation labels hold a
    polygon (class + 2*N points); its bounding box is used instead, so crops,
    detection training and previews work for both label styles.
    """
    boxes = []
    for line in Path(label_path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]
        if len(vals) == 4:
            xc, yc, w, h = vals
        elif len(vals) >= 6:
            xs, ys = vals[0::2], vals[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            xc, yc, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        else:
            continue
        if w > 0 and h > 0:
            boxes.append((cls, xc, yc, w, h))
    return boxes


def crop_box(img, box, pad=0.10):
    """Crop a normalised YOLO box from a PIL image with a little padding."""
    _, xc, yc, w, h = box
    W, H = img.size
    bw, bh = w * W, h * H
    x1 = max(0, int(xc * W - bw / 2 - pad * bw))
    y1 = max(0, int(yc * H - bh / 2 - pad * bh))
    x2 = min(W, int(xc * W + bw / 2 + pad * bw))
    y2 = min(H, int(yc * H + bh / 2 + pad * bh))
    return img.crop((x1, y1, x2, y2)), (x2 - x1, y2 - y1)
