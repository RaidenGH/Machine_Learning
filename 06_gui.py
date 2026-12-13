"""Step 5 - Desktop demo: open a window, load a photo, find out what is in it.

    python 06_gui.py

Click "Open photo...", pick a photo, press "Analyze".  A photo can also be
dragged onto the window or pasted from the clipboard (Ctrl+V).  The window draws
a box around every fruit it finds and names it and its state (ripeness grade,
peel, or avocado disease) together with the confidence.

Two models work together: the identity classifier (results/fruit_id) decides
which fruit is in the photo, and the matching detector draws the boxes.  That
is why one fruit model never labels another fruit.

Models load on first use (a few seconds), so the window opens instantly.
Everything runs locally with the weights already trained in results/.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, ttk

import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont, ImageGrab, ImageTk
from torchvision import models, transforms

try:                                       # native drag-and-drop (TkDND plugin)
    from tkinterdnd2 import DND_FILES, TkinterDnD

    HAVE_DND = True
except Exception:                          # noqa: BLE001 - stay usable without it
    DND_FILES = TkinterDnD = None
    HAVE_DND = False

# A PyInstaller build runs from a one-folder bundle: the weights sit in
# results/ next to the .exe, so the folder can be copied and run as it is.
ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent

MULTI = "results/fruits_ripeness2/weights/best.pt"      # legacy 5-class fallback only
RAMBUTAN = "results/rambutan_detect/weights/best.pt"    # rambutan / rambutan-peel
MANGOSTEEN = "results/mangosteen_yolov8n/weights/best.pt"
MANGOSTEEN_GRADE = "results/mangosteen_grade_only/weights/best.pt"  # export/develop/steam
AVOCADO = "results/avocado_detect/weights/best.pt"      # appears once trained
OTHER = "results/other_detect/weights/best.pt"          # stone / hand (not fruit)
IDENTITY = "results/fruit_id/best.pt"

# The older checkpoints on disk were trained before the project moved to
# avocado, so they still contain a lychee class.  Its predictions are dropped
# silently: it is never drawn, named or counted anywhere in the window.
HIDDEN = {"lychee"}

CHOICES = {
    "Auto (fruit + state)": None,
    "Mangosteen ripeness": MANGOSTEEN,
    "Rambutan only": RAMBUTAN,
}
if (ROOT / AVOCADO).exists():
    CHOICES["Avocado disease"] = AVOCADO

IMGSZ = 640        # inference size
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---- palette ------------------------------------------------------------
BG = "#0d0f14"
HEADER = "#111420"
PANEL = "#151924"
PANEL_2 = "#1d2230"
BORDER = "#242a38"
CANVAS_BG = "#080a0e"
TEXT = "#eceaf3"
MUTED = "#9096a5"
ACCENT = "#8b5cf6"
ACCENT_HOVER = "#9c74ff"
OK = "#4ade9f"
WARN = "#ffb86b"
ERROR = "#ff6b6b"

COLORS = {
    "mangosteen": (186, 148, 255),
    "rambutan": (74, 222, 163),
    "avocado": (165, 214, 106),
    "stone": (170, 175, 190),
    "hand": (255, 176, 120),
}
FALLBACK_COLOR = (150, 155, 170)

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


def _softmax(img: Image.Image, model) -> list:
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    with torch.no_grad():
        return torch.softmax(model(tf(img.convert("RGB")).unsqueeze(0)), 1)[0].tolist()


def _windows(img: Image.Image, n: int = 3, frac: float = 0.5):
    """The whole photo plus n x n overlapping windows."""
    yield img
    w, h = img.size
    tw, th = max(1, int(w * frac)), max(1, int(h * frac))
    xs = [int(i * (w - tw) / (n - 1)) for i in range(n)]
    ys = [int(i * (h - th) / (n - 1)) for i in range(n)]
    for y in ys:
        for x in xs:
            yield img.crop((x, y, x + tw, y + th))


def identify(img: Image.Image):
    """Which fruit is in this photo? -> (fruit or None, probability, {fruit: probability}).

    The classifier was trained on tight single-fruit crops, so a whole photo of
    a pile scores badly.  Read the photo and its windows, and keep the best
    score per fruit: one window that holds a fruit gives a clean answer.
    """
    model, classes = get_identity()
    probs = [0.0] * len(classes)
    for window in _windows(img.convert("RGB")):
        for i, p in enumerate(_softmax(window, model)):
            probs[i] = max(probs[i], p)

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


def run_detector(source, weight: str, conf: float):
    """-> [(x1, y1, x2, y2, confidence, fruit, state)] for one detector.

    source is a file path or a PIL image (clipboard paste has no file), which
    Ultralytics accepts directly.
    """
    model = get_detector(weight)
    src = str(source) if isinstance(source, (str, Path)) else source
    res = model.predict(source=src, conf=conf, imgsz=IMGSZ, verbose=False)[0]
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


def _iou(a, b) -> float:
    """Overlap of two boxes, 0..1."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def merge_detections(base, extra):
    """One label per fruit: boxes on the same fruit share it."""
    out = list(base)
    for det in extra:
        hit = next((i for i, cur in enumerate(out) if _iou(cur[:4], det[:4]) >= 0.5), None)
        if hit is None:
            out.append(det)
            continue
        cur = out[hit]
        states = [s for s in (cur[6], det[6]) if s]
        out[hit] = (cur[0], cur[1], cur[2], cur[3], max(cur[4], det[4]), cur[5],
                    ", ".join(dict.fromkeys(states)))
    out.sort(key=lambda f: -f[4])
    return out


def analyze_photo(image_path: Path, img: Image.Image, choice: str | None, conf: float):
    """Run the right models for the selected mode.

    Returns (detections, fruit_guess, guess_confidence, guess_probs).
    choice is None for "Auto", else the weight file the user picked.
    """
    if choice is not None:
        return run_detector(image_path or img, choice, conf), None, 0.0, {}

    fruit, prob, probs = identify(img)
    if fruit is None:
        return [], None, 0.0, {}
    # Each fruit has its own detector, including mangosteen. MULTI is kept only as
    # a fallback for a fruit the identity model names without dedicated weights.
    weight = {"mangosteen": MANGOSTEEN, "rambutan": RAMBUTAN,
              "avocado": AVOCADO, "stone": OTHER, "hand": OTHER}.get(fruit, MULTI)
    if not (ROOT / weight).exists():
        # Fruit was recognised but its detector has not been trained yet.
        return [], fruit, prob, probs
    found = run_detector(image_path or img, weight, conf)
    if fruit == "mangosteen" and (ROOT / MANGOSTEEN_GRADE).exists():
        # Two mangosteen models: the old one names ripe/unripe, the new one
        # names the grade. Both boxes go on the same fruit.
        found = merge_detections(found, run_detector(image_path or img, MANGOSTEEN_GRADE, conf))
    return found, fruit, prob, probs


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
        draw.text((box[0] + pad, ty + pad - top), label, font=font, fill=(16, 14, 22))
    return out


def _hex(color) -> str:
    return "#%02x%02x%02x" % color


def apply_theme(root: tk.Tk) -> None:
    """One dark, flat theme for every ttk widget in the window."""
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    root.configure(bg=BG)
    style.configure(".", background=BG, foreground=TEXT, font=("Segoe UI", 10),
                    bordercolor=BORDER, focuscolor=BG)

    style.configure("TFrame", background=BG)
    style.configure("Header.TFrame", background=HEADER)
    style.configure("Panel.TFrame", background=PANEL)

    style.configure("Brand.TLabel", background=HEADER, foreground=TEXT,
                    font=("Segoe UI Semibold", 16))
    style.configure("Tagline.TLabel", background=HEADER, foreground=MUTED,
                    font=("Segoe UI", 9))
    style.configure("Chip.TLabel", background=HEADER, foreground=MUTED,
                    font=("Segoe UI", 9))
    style.configure("Status.TLabel", background=HEADER, foreground=MUTED,
                    font=("Segoe UI", 9))

    style.configure("Section.TLabel", background=PANEL, foreground="#7d8393",
                    font=("Segoe UI", 8, "bold"))
    style.configure("Field.TLabel", background=PANEL, foreground=TEXT,
                    font=("Segoe UI", 9))
    style.configure("Hint.TLabel", background=PANEL, foreground=MUTED,
                    font=("Segoe UI", 9))
    style.configure("Value.TLabel", background=PANEL, foreground="#c9b6ff",
                    font=("Segoe UI", 10, "bold"))
    style.configure("Count.TLabel", background=PANEL, foreground=MUTED,
                    font=("Segoe UI", 9))

    # flat buttons: filled accent for the primary action, quiet fill elsewhere
    style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff",
                    font=("Segoe UI", 10, "bold"), padding=(14, 12),
                    borderwidth=0, focuscolor=ACCENT)
    style.map("Accent.TButton",
              background=[("disabled", "#2a2537"), ("pressed", "#7a4de0"),
                          ("active", ACCENT_HOVER)],
              foreground=[("disabled", "#726d80")])

    style.configure("Ghost.TButton", background=PANEL_2, foreground=TEXT,
                    font=("Segoe UI", 10), padding=(14, 10),
                    borderwidth=0, focuscolor=PANEL_2)
    style.map("Ghost.TButton",
              background=[("disabled", "#181b23"), ("pressed", "#262c3b"),
                          ("active", "#262c3b")],
              foreground=[("disabled", "#5c6070")])

    style.configure("TCombobox", fieldbackground=PANEL_2, background=PANEL_2,
                    foreground=TEXT, arrowcolor=MUTED, bordercolor=BORDER,
                    lightcolor=PANEL_2, darkcolor=PANEL_2, padding=(10, 7),
                    selectbackground=PANEL_2, selectforeground=TEXT)
    style.map("TCombobox",
              fieldbackground=[("readonly", PANEL_2), ("focus", PANEL_2)],
              foreground=[("readonly", TEXT)],
              bordercolor=[("focus", ACCENT), ("hover", "#333a4b")])

    style.configure("Accent.Horizontal.TScale", background=ACCENT,
                    troughcolor="#232836", bordercolor="#232836",
                    lightcolor="#232836", darkcolor="#232836",
                    sliderlength=22, gripcount=0)

    style.configure("Line.TSeparator", background=BORDER)
    style.configure("Vertical.TScrollbar", background="#2b3140", troughcolor="#121620",
                    bordercolor="#121620", lightcolor="#2b3140", darkcolor="#2b3140",
                    arrowcolor=MUTED, arrowsize=12, gripcount=0, width=10)
    style.map("Vertical.TScrollbar", background=[("active", "#394154")])

    # combobox drop-down is a plain Tk list, styled through the option db
    root.option_add("*TCombobox*Listbox.background", PANEL_2)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    root.option_add("*TCombobox*Listbox.borderWidth", 0)
    root.option_add("*TCombobox*Listbox.font", "{Segoe UI} 9")


class FruitInspector:
    def __init__(self, root: tk.Tk):
        self.root = root
        # Stone and hand are training ground truth only, not fruit choices.
        self.fruits = ["Mangosteen", "Rambutan"]
        if (ROOT / AVOCADO).exists():
            self.fruits.insert(2, "Avocado")
        root.title("Fruit Inspector — " + " / ".join(f.lower() for f in self.fruits))
        root.geometry("1280x820")
        root.minsize(1080, 680)

        self.image: Image.Image | None = None
        self.image_path: Path | None = None
        self.found: list = []
        self.is_running = False
        self._resize_job = None

        apply_theme(root)
        self._build_ui()

    # ---------------------------------------------------------------- layout
    def _build_ui(self):
        self._build_header()
        self._build_statusbar()

        body = ttk.Frame(self.root, padding=(16, 14, 16, 12))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self._build_rail(body)
        self._build_stage(body)
        self._build_results(body)

        self._enable_dnd()
        self.root.bind("<Control-o>", lambda _e: self.open_image())
        self.root.bind("<Control-O>", lambda _e: self.open_image())
        self.root.bind("<Control-v>", lambda _e: self.paste_image())
        self.root.bind("<Control-V>", lambda _e: self.paste_image())

        self._write([("Open a photo, then press Analyze.\n\n", "headline"),
                     ("The model says which fruit it is (" + ", ".join(f.lower() for f in self.fruits)
                      + ") and what state it is in - ripeness grade, peel, or disease.\n\n", "muted"),
                     ("Auto mode reads the fruit first, then runs only that fruit's detector.", "muted")])

    def _build_header(self):
        header = ttk.Frame(self.root, style="Header.TFrame", padding=(20, 14))
        header.pack(fill="x")

        brand = ttk.Frame(header, style="Header.TFrame")
        brand.pack(side="left")
        ttk.Label(brand, text="Fruit Inspector", style="Brand.TLabel").pack(anchor="w")
        ttk.Label(brand, text="YOLOv8 detectors + MobileNetV2 identity · runs locally",
                  style="Tagline.TLabel").pack(anchor="w", pady=(2, 0))

        chips = ttk.Frame(header, style="Header.TFrame")
        chips.pack(side="right")
        for fruit in self.fruits:
            cell = ttk.Frame(chips, style="Header.TFrame")
            cell.pack(side="left", padx=(18, 0))
            tk.Label(cell, text="●", bg=HEADER, fg=_hex(COLORS[fruit.lower()]),
                     font=("Segoe UI", 11)).pack(side="left")
            ttk.Label(cell, text=fruit, style="Chip.TLabel").pack(side="left", padx=(5, 0))

        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x")

    def _build_rail(self, body):
        rail = ttk.Frame(body, style="Panel.TFrame", padding=(16, 16), width=282)
        rail.grid(row=0, column=0, sticky="nsw", padx=(0, 14))
        rail.grid_propagate(False)

        ttk.Label(rail, text="PHOTO", style="Section.TLabel").pack(anchor="w")
        source_row = ttk.Frame(rail, style="Panel.TFrame")
        source_row.pack(fill="x", pady=(8, 8))
        source_row.columnconfigure(0, weight=1)
        source_row.columnconfigure(1, weight=1)
        ttk.Button(source_row, text="Open photo", style="Ghost.TButton",
                   command=self.open_image).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(source_row, text="Paste", style="Ghost.TButton",
                   command=self.paste_image).grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.file_label = ttk.Label(rail, text="No photo selected\nor drag one / Ctrl+V",
                                    style="Hint.TLabel", wraplength=240, justify="left")
        self.file_label.pack(anchor="w")

        ttk.Separator(rail, orient="horizontal", style="Line.TSeparator").pack(fill="x", pady=10)

        ttk.Label(rail, text="ACTION", style="Section.TLabel").pack(anchor="w")
        self.analyze_btn = ttk.Button(rail, text="Analyze photo", style="Accent.TButton",
                                      command=self.analyze, state="disabled")
        self.analyze_btn.pack(fill="x", pady=(8, 0))

        ttk.Separator(rail, orient="horizontal", style="Line.TSeparator").pack(fill="x", pady=10)

        ttk.Label(rail, text="SETTINGS", style="Section.TLabel").pack(anchor="w")
        ttk.Label(rail, text="Mode", style="Field.TLabel").pack(anchor="w", pady=(10, 4))
        self.mode = tk.StringVar(value=next(iter(CHOICES)))
        ttk.Combobox(rail, textvariable=self.mode, values=list(CHOICES),
                     state="readonly").pack(fill="x")

        row = ttk.Frame(rail, style="Panel.TFrame")
        row.pack(fill="x", pady=(14, 4))
        ttk.Label(row, text="Confidence", style="Field.TLabel").pack(side="left")
        self.conf_label = ttk.Label(row, text="0.25", style="Value.TLabel")
        self.conf_label.pack(side="right")

        self.conf = tk.DoubleVar(value=0.25)
        ttk.Scale(rail, from_=0.05, to=0.9, variable=self.conf,
                  style="Accent.Horizontal.TScale").pack(fill="x")
        self.conf.trace_add("write", lambda *_: self.conf_label.configure(text=f"{self.conf.get():.2f}"))

        ttk.Separator(rail, orient="horizontal", style="Line.TSeparator").pack(fill="x", pady=10)
        ttk.Label(rail, text="MODELS", style="Section.TLabel").pack(anchor="w")
        for name, weight in (("Mangosteen ripeness", MANGOSTEEN),
                             ("Mangosteen grade", MANGOSTEEN_GRADE), ("Rambutan", RAMBUTAN),
                             ("Avocado disease", AVOCADO),
                             ("Fruit identity", IDENTITY)):
            ready = (ROOT / weight).exists()
            row = ttk.Frame(rail, style="Panel.TFrame")
            row.pack(fill="x", pady=(6, 0))
            tk.Label(row, text="●", bg=PANEL, fg=OK if ready else "#5d6270",
                     font=("Segoe UI", 8)).pack(side="left")
            ttk.Label(row, text=name, style="Hint.TLabel").pack(side="left", padx=(7, 0))
            ttk.Label(row, text="ready" if ready else "missing", style="Hint.TLabel",
                      foreground=OK if ready else WARN).pack(side="right")

    def _build_stage(self, body):
        stage = tk.Frame(body, bg=BORDER, bd=0, highlightthickness=0)
        stage.grid(row=0, column=1, sticky="nsew")
        self.stage = stage
        self.canvas = tk.Canvas(stage, bg=CANVAS_BG, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True, padx=1, pady=1)
        self.canvas.bind("<Configure>", self._on_resize)

    def _build_results(self, body):
        panel = ttk.Frame(body, style="Panel.TFrame", padding=(16, 14), width=392)
        panel.grid(row=0, column=2, sticky="nse", padx=(14, 0))
        panel.grid_propagate(False)

        head = ttk.Frame(panel, style="Panel.TFrame")
        head.pack(fill="x")
        ttk.Label(head, text="RESULTS", style="Section.TLabel").pack(side="left")
        self.count = tk.StringVar(value="idle")
        ttk.Label(head, textvariable=self.count, style="Count.TLabel").pack(side="right")

        self.text = tk.Text(panel, width=36, wrap="word", relief="flat", bd=0,
                            highlightthickness=0, bg="#10141c", fg="#dcdae4",
                            insertbackground=TEXT, selectbackground=ACCENT,
                            font=("Segoe UI", 10), padx=14, pady=12, state="disabled")
        scroll = ttk.Scrollbar(panel, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y", pady=(12, 0))
        self.text.pack(side="left", fill="both", expand=True, pady=(12, 0))

        self.text.tag_configure("headline", font=("Segoe UI Semibold", 12),
                                foreground="#ffffff", spacing1=10, spacing3=6)
        self.text.tag_configure("muted", foreground=MUTED)
        self.text.tag_configure("warn", foreground=WARN)
        for fruit, color in COLORS.items():
            self.text.tag_configure(fruit.title(), foreground=_hex(color),
                                    font=("Segoe UI", 10, "bold"))

    def _build_statusbar(self):
        bar = ttk.Frame(self.root, style="Header.TFrame", padding=(20, 9))
        bar.pack(side="bottom", fill="x")
        self.dot = tk.Label(bar, text="●", bg=HEADER, fg="#5d6270", font=("Segoe UI", 10))
        self.dot.pack(side="left")
        self.status = tk.StringVar(value="Open an image to begin.")
        ttk.Label(bar, textvariable=self.status, style="Status.TLabel").pack(side="left", padx=(8, 0))
        ttk.Label(bar, text="No uploads · weights load from results/",
                  style="Status.TLabel").pack(side="right")

    # ------------------------------------------------------------- helpers
    def _state(self, kind: str):
        self.dot.configure(fg={"idle": "#5d6270", "run": WARN,
                               "ok": OK, "error": ERROR}.get(kind, MUTED))

    def _write(self, chunks):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        for chunk in chunks:
            if isinstance(chunk, tuple):
                self.text.insert("end", chunk[0], chunk[1])
            else:
                self.text.insert("end", chunk)
        self.text.configure(state="disabled")

    def _show_empty(self):
        self.canvas.delete("all")
        w = max(self.canvas.winfo_width(), 320)
        h = max(self.canvas.winfo_height(), 240)
        self.canvas.create_text(w / 2, h / 2 - 14, text="No photo loaded",
                                fill="#4a4f5c", font=("Segoe UI Semibold", 15))
        self.canvas.create_text(w / 2, h / 2 + 16, text="Open a photo, then press Analyze",
                                fill="#3a3e49", font=("Segoe UI", 10))

    def _show_image(self, pil: Image.Image):
        self.canvas.update_idletasks()
        shown = render(pil, self.found, self.canvas.winfo_width() - 24,
                       self.canvas.winfo_height() - 24)
        self.photo = ImageTk.PhotoImage(shown)
        self.canvas.delete("all")
        self.canvas.create_image(self.canvas.winfo_width() // 2,
                                 self.canvas.winfo_height() // 2, image=self.photo)

    def _on_resize(self, _event=None):
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(140, self._redraw)

    def _redraw(self):
        self._resize_job = None
        if self.image is None:
            self._show_empty()
        else:
            self._show_image(self.image)

    # -------------------------------------------------------------- actions
    def open_image(self):
        path = filedialog.askopenfilename(
            title="Choose a photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")])
        if path:
            self.load_image(path)

    def load_image(self, path):
        """Load a photo from disk (dialog, drop or clipboard file list)."""
        try:
            self._adopt(Image.open(path), Path(path))
        except Exception as exc:                              # noqa: BLE001
            self.status.set(f"Could not open that file: {exc}")
            self._state("error")

    def paste_image(self):
        """Adopt an image (or image file) from the Windows clipboard."""
        try:
            clip = ImageGrab.grabclipboard()
        except Exception as exc:                              # noqa: BLE001
            self.status.set(f"Could not read the clipboard: {exc}")
            self._state("error")
            return

        if clip is None:
            self.status.set("The clipboard has no image. Copy a photo or screenshot first.")
            self._state("error")
            return
        if isinstance(clip, list):
            for name in clip:
                p = Path(name)
                if p.suffix.lower() in IMAGE_EXTS and p.is_file():
                    self.load_image(str(p))
                    return
            self.status.set("The clipboard holds files, but none of them is an image.")
            self._state("error")
            return
        self._adopt(clip, None)

    def _adopt(self, img: Image.Image, path: Path | None):
        """Show img and make it the current photo (path is None for pastes)."""
        self.image = img.convert("RGB")
        self.image_path = path
        self.found = []
        self._show_image(self.image)
        self.analyze_btn.configure(state="normal", text="Analyze photo")
        self.count.set("ready")
        if path is None:
            self.file_label.configure(text=f"From clipboard\n{self.image.width} x {self.image.height} px")
            self.status.set("Pasted image. Press Analyze.")
        else:
            self.file_label.configure(text=f"{path.name}\n{self.image.width} x {self.image.height} px")
            self.status.set(f"Loaded {path.name}. Press Analyze.")
        self._state("idle")
        self._write([("Ready to analyze this photo.\n\n", "headline"),
                     ("Pick a mode on the left, then press Analyze.", "muted")])

    def _enable_dnd(self):
        """Accept files dragged from Explorer, when TkDND is available."""
        if not HAVE_DND or not hasattr(self.root, "drop_target_register"):
            return
        try:
            self.root.drop_target_register(DND_FILES)
            self.root.dnd_bind("<<Drop>>", self._on_drop)
            self.root.dnd_bind("<<DropEnter>>", lambda _e: self.stage.configure(bg=ACCENT))
            self.root.dnd_bind("<<DropLeave>>", lambda _e: self.stage.configure(bg=BORDER))
        except Exception:                                     # noqa: BLE001
            pass

    def _on_drop(self, event):
        self.stage.configure(bg=BORDER)
        try:
            items = self.root.tk.splitlist(event.data)       # handles quoted paths
        except Exception:                                     # noqa: BLE001
            items = [event.data]
        for item in items:
            p = Path(str(item))
            if p.suffix.lower() in IMAGE_EXTS:
                self.load_image(str(p))
                return
        self.status.set("Drop an image file (jpg, png, bmp, webp).")
        self._state("error")

    def analyze(self):
        if self.image is None or self.image_path is None or self.is_running:
            return
        choice = CHOICES[self.mode.get()]
        conf = round(self.conf.get(), 2)
        self._run_image = self.image                 # ignore results if the photo is replaced
        image_path = self.image_path
        self._busy(True)
        self.count.set("running")
        self.status.set("Analyzing... (first run also loads the models, this can take a few seconds)")
        self._state("run")

        def work():
            try:
                result = analyze_photo(image_path, self.image, choice, conf)
                err = None
            except Exception as exc:                          # noqa: BLE001
                result, err = None, exc
            self.root.after(0, lambda: self._done(result, err))

        threading.Thread(target=work, daemon=True).start()

    def _busy(self, busy: bool):
        self.is_running = busy
        self.analyze_btn.configure(state="disabled" if busy else "normal",
                                   text="Analyzing..." if busy else "Analyze photo")

    def _done(self, result, err):
        self._busy(False)
        if getattr(self, "_run_image", self.image) is not self.image:
            return                                   # a different photo was loaded meanwhile
        if err is not None:
            self.count.set("error")
            self.status.set("Analysis failed.")
            self._state("error")
            self._write([("Could not run the model.\n\n", "headline"),
                         (f"{type(err).__name__}: {err}\n", "warn"),
                         ("\nIf the weights in results/ are being re-trained right now, switch to "
                          "another mode or try again when training finishes.", "muted")])
            return

        found, guess, guess_p, probs = result
        self.found = found
        self._show_image(self.image)

        chunks: list = []
        if guess is not None:
            chunks += [("System recognised\n", "headline"),
                       ("• ", "muted"), (guess.capitalize(), guess.title()),
                       (f"   {guess_p * 100:.1f}% sure\n", "muted")]
            others = sorted(probs.items(), key=lambda kv: -kv[1])[1:]
            if others and others[0][1] > 0.05:
                chunks.append(("   (also considered: "
                               + ", ".join(f"{f} {p * 100:.0f}%" for f, p in others if p > 0.05)
                               + ")\n", "muted"))

        if not found:
            self.count.set("none")
            self.status.set("No fruit located in this photo.")
            self._state("ok")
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

        self.count.set(f"{len(found)} found")
        self._state("ok")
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


def self_check() -> int:
    """`--check`: load every model and write check.txt next to the app.

    The build script runs this on the packaged .exe, so a broken bundle shows
    up as a file instead of a window that never opens.
    """
    lines, ok = [], True
    for name, weight in (("mangosteen ripeness", MANGOSTEEN),
                         ("mangosteen grade", MANGOSTEEN_GRADE),
                         ("rambutan", RAMBUTAN), ("avocado", AVOCADO),
                         ("stone / hand", OTHER)):
        try:
            model = get_detector(weight)
            lines.append(f"ok    {name:<20} {len(model.names)} classes  {weight}")
        except Exception as exc:                   # noqa: BLE001 - report, do not crash
            ok = False
            lines.append(f"FAIL  {name:<20} {exc!r}")
    try:
        _, classes = get_identity()
        lines.append(f"ok    {'identity':<20} {len(classes)} classes  {IDENTITY}")
    except Exception as exc:                       # noqa: BLE001
        ok = False
        lines.append(f"FAIL  {'identity':<20} {exc!r}")
    try:
        model = get_detector(MANGOSTEEN_GRADE)
        blank = Image.new("RGB", (320, 320), "white")
        model.predict(source=blank, conf=0.25, imgsz=320, verbose=False)
        lines.append("ok    inference           one blank image through the grade detector")
    except Exception as exc:                       # noqa: BLE001
        ok = False
        lines.append(f"FAIL  inference           {exc!r}")
    lines.append(f"root {ROOT}")
    lines.append(f"python {sys.version.split()[0]}  frozen={getattr(sys, 'frozen', False)}")
    (ROOT / "check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if ok else 1


def main():
    try:                                   # crisp text on high-DPI Windows screens
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:                      # noqa: BLE001
        pass

    root = TkinterDnD.Tk() if HAVE_DND else tk.Tk()
    FruitInspector(root)
    root.mainloop()


if __name__ == "__main__":
    if "--check" in sys.argv:
        raise SystemExit(self_check())
    main()
