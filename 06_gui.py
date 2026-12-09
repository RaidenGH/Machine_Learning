"""Step 5 - Desktop demo: open a window, load a photo, find out what is in it.

    python 06_gui.py

Click "Open image...", pick a photo, press "Analyze".  The window draws a box
around every fruit it finds and names it and its state (ripeness grade, peel,
or avocado disease) together with the confidence.

Two models work together: the identity classifier (results/fruit_id) decides
which fruit is in the photo, and the matching detector draws the boxes.  That
is why one fruit model never labels another fruit.

Models load on first use (a few seconds), so the window opens instantly.
Everything runs locally with the weights already trained in results/.
"""
from __future__ import annotations

import threading
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, ttk

import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont, ImageTk
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent

MULTI = "results/fruits_ripeness2/weights/best.pt"      # mangosteen ripeness
RAMBUTAN = "results/rambutan_detect/weights/best.pt"    # rambutan / rambutan-peel
MANGOSTEEN = "results/mangosteen_yolov8n/weights/best.pt"
AVOCADO = "results/avocado_detect/weights/best.pt"      # appears once trained
IDENTITY = "results/fruit_id/best.pt"

# The older checkpoints on disk were trained before the project moved to
# avocado, so they still contain a lychee class.  Its predictions are dropped
# silently: it is never drawn, named or counted anywhere in the window.
HIDDEN = {"lychee"}

CHOICES = {
    "Auto (recognise the fruit, then run the matching detector)": None,
    "Mangosteen ripeness": MANGOSTEEN,
    "Rambutan only": RAMBUTAN,
}
if (ROOT / AVOCADO).exists():
    CHOICES["Avocado (disease)"] = AVOCADO

IMGSZ = 640        # inference size
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
COLORS = {
    "mangosteen": (124, 76, 196),
    "rambutan": (34, 148, 92),
    "avocado": (86, 128, 40),
}
FALLBACK_COLOR = (90, 90, 96)

_detectors: dict[str, object] = {}
_identity = None


def get_detector(weight: str):
    """Load (and cache) one YOLO detector."""
    if weight not in _detectors:
        from ultralytics import YOLO

        path = ROOT / weight
        if not path.exists():
            raise FileNotFoundError(f"Missing weights: {weight}")
        _detectors[weight] = YOLO(str(path))
    return _detectors[weight]


def get_identity():
    """Load (and cache) the MobileNetV2 fruit-identity classifier."""
    global _identity
    if _identity is None:
        path = ROOT / IDENTITY
        if not path.exists():
            raise FileNotFoundError(f"Missing weights: {IDENTITY}")
        ckpt = torch.load(path, map_location="cpu")
        model = models.mobilenet_v2()
        model.classifier[1] = nn.Linear(model.last_channel, len(ckpt["classes"]))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        _identity = (model, list(ckpt["classes"]))
    return _identity


def identify(img: Image.Image):
    """Which fruit is in this photo? -> (fruit or None, probability, {fruit: probability})."""
    model, classes = get_identity()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    with torch.no_grad():
        probs = torch.softmax(model(tf(img.convert("RGB")).unsqueeze(0)), 1)[0].tolist()

    shown = {c: p for c, p in zip(classes, probs) if c.lower() not in HIDDEN}
    if not shown:                                   # nothing left to name
        return None, 0.0, {}
    fruit = max(shown, key=shown.get)
    return fruit, shown[fruit], shown


def describe(class_name: str) -> tuple[str, str]:
    """'mangosteen_ripe' -> ('Mangosteen', 'ripe'); 'rambutan_detect_rambutan-peel' -> ('Rambutan', 'peel')."""
    parts = class_name.split("_")
    fruit = parts[0]
    rest = [p for p in parts[1:] if p != "detect"]
    state = ""
    if rest:
        first = rest[0]
        if first.split("-")[0] == fruit:          # "rambutan-peel" -> "peel"
            first = first[len(fruit):].lstrip("-")
        rest = [p for p in [first, *rest[1:]] if p]
        state = " ".join(p.replace("-", " ") for p in rest)
    return fruit.capitalize(), state


def run_detector(image_path: Path, weight: str, conf: float):
    """-> [(x1, y1, x2, y2, confidence, fruit, state)] for one detector."""
    model = get_detector(weight)
    res = model.predict(source=str(image_path), conf=conf, imgsz=IMGSZ, verbose=False)[0]
    found = []
    for box in res.boxes:
        class_name = model.names[int(box.cls[0])]
        if class_name.split("_")[0].lower() in HIDDEN:
            continue                              # retired class: drop it silently
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        fruit, state = describe(class_name)
        found.append((x1, y1, x2, y2, float(box.conf[0]), fruit, state))
    found.sort(key=lambda f: -f[4])
    return found


def analyze_photo(image_path: Path, img: Image.Image, choice: str | None, conf: float):
    """Run the right models for the selected mode.

    Returns (detections, fruit_guess, guess_confidence, guess_probs).
    choice is None for "Auto", else the weight file the user picked.
    """
    if choice is not None:
        return run_detector(image_path, choice, conf), None, 0.0, {}

    fruit, prob, probs = identify(img)
    if fruit is None:
        return [], None, 0.0, {}
    # Each fruit has its own detector; rambutan and avocado also decide their own
    # boxes, while mangosteen ripeness lives in the multi-fruit model.
    weight = {"rambutan": RAMBUTAN, "avocado": AVOCADO}.get(fruit, MULTI)
    if not (ROOT / weight).exists():
        # Fruit was recognised but its detector has not been trained yet.
        return [], fruit, prob, probs
    return run_detector(image_path, weight, conf), fruit, prob, probs


def load_font(size: int):
    for name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render(img: Image.Image, found, max_w: int, max_h: int) -> Image.Image:
    """Draw the boxes on a copy of the photo, scaled to fit the canvas."""
    max_w, max_h = max(200, max_w), max(200, max_h)
    scale = min(max_w / img.width, max_h / img.height, 2.0)
    out = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    draw = ImageDraw.Draw(out)
    font = load_font(max(13, int(16 * min(1.0, scale + 0.35))))

    for x1, y1, x2, y2, conf, fruit, state in found:
        color = COLORS.get(fruit.lower(), FALLBACK_COLOR)
        box = [x1 * scale, y1 * scale, x2 * scale, y2 * scale]
        width = max(2, int(min(out.size) / 220))
        draw.rectangle(box, outline=color, width=width)

        label = " ".join(p for p in [state.title() if state else "", fruit, f"{conf * 100:.0f}%"] if p)
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        tw, th = right - left, bottom - top
        pad = 4
        ty = max(0, box[1] - th - 2 * pad)
        draw.rectangle([box[0], ty, box[0] + tw + 2 * pad, ty + th + 2 * pad], fill=color)
        draw.text((box[0] + pad, ty + pad - top), label, font=font, fill=(255, 255, 255))
    return out


class FruitInspector:
    def __init__(self, root: tk.Tk):
        self.root = root
        # Avocado only counts once its detector has been trained.
        self.fruits = ["Mangosteen", "Rambutan"]
        if (ROOT / AVOCADO).exists():
            self.fruits.append("Avocado")
        root.title("Fruit Inspector - " + " / ".join(f.lower() for f in self.fruits))
        root.geometry("1200x780")
        root.minsize(940, 600)
        root.configure(bg="#f4f4f6")

        self.image: Image.Image | None = None
        self.image_path: Path | None = None
        self.found: list = []
        self.is_running = False

        self._build_ui()

    # ---------------------------------------------------------------- layout
    def _build_ui(self):
        bar = ttk.Frame(self.root, padding=(12, 10))
        bar.pack(side="top", fill="x")

        ttk.Button(bar, text="Open image...", command=self.open_image).pack(side="left")
        self.analyze_btn = ttk.Button(bar, text="Analyze", command=self.analyze, state="disabled")
        self.analyze_btn.pack(side="left", padx=(8, 16))

        ttk.Label(bar, text="Mode:").pack(side="left")
        self.mode = tk.StringVar(value=next(iter(CHOICES)))
        ttk.Combobox(bar, textvariable=self.mode, values=list(CHOICES),
                     state="readonly", width=40).pack(side="left", padx=(6, 16))

        ttk.Label(bar, text="Confidence:").pack(side="left")
        self.conf = tk.DoubleVar(value=0.25)
        ttk.Scale(bar, from_=0.05, to=0.9, variable=self.conf, length=130).pack(side="left", padx=6)
        self.conf_label = ttk.Label(bar, text="0.25", width=5)
        self.conf_label.pack(side="left")
        self.conf.trace_add("write", lambda *_: self.conf_label.configure(text=f"{self.conf.get():.2f}"))

        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        left = ttk.Frame(body)
        self.canvas = tk.Canvas(left, bg="#e9e9ee", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        body.add(left, weight=4)

        right = ttk.Frame(body, padding=(12, 4))
        ttk.Label(right, text="What the model sees", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.text = tk.Text(right, width=38, wrap="word", relief="flat", bg="#ffffff",
                            font=("Segoe UI", 10), padx=10, pady=8, state="disabled")
        self.text.pack(fill="both", expand=True, pady=(6, 0))
        self.text.tag_configure("headline", font=("Segoe UI", 12, "bold"), spacing3=6,
                                spacing1=6)
        self.text.tag_configure("muted", foreground="#6b6b74")
        self.text.tag_configure("warn", foreground="#a8500a")
        for fruit, color in COLORS.items():
            self.text.tag_configure(fruit.title(), foreground="#%02x%02x%02x" % color,
                                    font=("Segoe UI", 10, "bold"))
        body.add(right, weight=1)

        self.status = tk.StringVar(value="Open an image to begin.")
        ttk.Label(self.root, textvariable=self.status, padding=(14, 0, 14, 10),
                  foreground="#4a4a52").pack(side="bottom", fill="x")

        self._write(["Open a photo, then press Analyze.\n\n",
                     ("The model says which fruit it is (" + ", ".join(f.lower() for f in self.fruits)
                      + ") and what state it is in - ripeness grade, peel, or disease.", "muted")])

    # ------------------------------------------------------------- helpers
    def _write(self, chunks):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        for chunk in chunks:
            if isinstance(chunk, tuple):
                self.text.insert("end", chunk[0], chunk[1])
            else:
                self.text.insert("end", chunk)
        self.text.configure(state="disabled")

    def _show_image(self, pil: Image.Image):
        self.canvas.update_idletasks()
        shown = render(pil, self.found, self.canvas.winfo_width() - 4, self.canvas.winfo_height() - 4)
        self.photo = ImageTk.PhotoImage(shown)
        self.canvas.delete("all")
        self.canvas.create_image(self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2,
                                 image=self.photo)

    # -------------------------------------------------------------- actions
    def open_image(self):
        path = filedialog.askopenfilename(
            title="Choose a photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.image = Image.open(path).convert("RGB")
        except Exception as exc:                              # noqa: BLE001
            self.status.set(f"Could not open that file: {exc}")
            return
        self.image_path = Path(path)
        self.found = []
        self._show_image(self.image)
        self.analyze_btn.configure(state="normal")
        self.status.set(f"{self.image_path.name} - {self.image.width}x{self.image.height} px. "
                        f"Press Analyze.")
        self._write(["Ready to analyze this photo.\n\n", "Press Analyze to run the model.", "muted"])

    def analyze(self):
        if self.image is None or self.image_path is None or self.is_running:
            return
        choice = CHOICES[self.mode.get()]
        conf = round(self.conf.get(), 2)
        self._busy(True)
        self.status.set("Analyzing... (first run also loads the models, this can take a few seconds)")

        def work():
            try:
                result = analyze_photo(self.image_path, self.image, choice, conf)
                err = None
            except Exception as exc:                          # noqa: BLE001
                result, err = None, exc
            self.root.after(0, lambda: self._done(result, err))

        threading.Thread(target=work, daemon=True).start()

    def _busy(self, busy: bool):
        self.is_running = busy
        self.analyze_btn.configure(state="disabled" if busy else "normal")

    def _done(self, result, err):
        self._busy(False)
        if err is not None:
            self.status.set("Analysis failed.")
            self._write(["Could not run the model.\n\n", f"{type(err).__name__}: {err}\n", "warn",
                         "\nIf the weights in results/ are being re-trained right now, switch to "
                         "another mode or try again when training finishes.", "muted"])
            return

        found, guess, guess_p, probs = result
        self.found = found
        self._show_image(self.image)

        chunks: list = []
        if guess is not None:
            chunks += [("Fruit recognised\n", "headline"),
                       ("• ", "muted"), (guess.capitalize(), guess.title()),
                       (f"   {guess_p * 100:.1f}% sure\n", "muted")]
            others = sorted(probs.items(), key=lambda kv: -kv[1])[1:]
            if others and others[0][1] > 0.05:
                chunks.append(("   (also considered: "
                               + ", ".join(f"{f} {p * 100:.0f}%" for f, p in others if p > 0.05)
                               + ")\n", "muted"))

        if not found:
            self.status.set("No fruit located in this photo.")
            chunks += [("No individual fruit located\n", "headline"),
                       ("The photo is recognised, but no single fruit could be outlined. Try a "
                        "closer photo where the fruit fills more of the frame, a sharper picture, "
                        "or lower the confidence slider.", "muted")]
            self._write(chunks)
            return

        # Group identical labels so the summary reads like a sentence.
        counts: dict[tuple[str, str], int] = {}
        for *_, fruit, state in found:
            counts[(fruit, state)] = counts.get((fruit, state), 0) + 1

        if len(found) == 1:
            fruit, state = found[0][5], found[0][6]
            headline = fruit if not state else f"{fruit} - {state}"
            self.status.set(f"{headline} ({found[0][4] * 100:.0f}% confidence)")
        else:
            parts = [f"{n} {state + ' ' if state else ''}{fruit.lower()}"
                     for (fruit, state), n in sorted(counts.items(), key=lambda kv: -kv[1])]
            self.status.set(f"{len(found)} fruits found: " + ", ".join(parts))

        chunks.append(("What is in the photo\n", "headline"))
        for (fruit, state), n in sorted(counts.items(), key=lambda kv: -kv[1]):
            label = fruit if not state else f"{state} {fruit.lower()}"
            chunks += ["• ", (label.capitalize(), fruit.title()), f" x{n}\n" if n > 1 else "\n"]

        chunks.append(("Detections (most confident first)\n", "headline"))
        for x1, y1, x2, y2, score, fruit, state in found:
            label = fruit if not state else f"{state} {fruit.lower()}"
            chunks += ["• ", (label.capitalize(), fruit.title()),
                       f"  {score * 100:.1f}%  ({int(x2 - x1)}x{int(y2 - y1)} px)\n"]

        used = CHOICES[self.mode.get()]
        chunks += [("Model\n", "headline"),
                   ("Auto: fruit identity + matching detector\n" if used is None
                    else f"{self.mode.get()}\n", "muted"),
                   (f"Confidence threshold: {self.conf.get():.2f}", "muted")]
        self._write(chunks)


def main():
    try:                                   # crisp text on high-DPI Windows screens
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:                      # noqa: BLE001
        pass

    root = tk.Tk()
    try:
        ttk.Style(root).theme_use("vista")
    except tk.TclError:
        pass
    FruitInspector(root)
    root.mainloop()


if __name__ == "__main__":
    main()
