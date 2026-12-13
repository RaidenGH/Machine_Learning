"""Build the GUI into a portable Windows folder: `dist/MangosteenInspector/`.

    python build_app.py

The result is a folder, not a single file.  Copy the whole folder to another
PC and run `MangosteenInspector.exe`.  The weights stay in `results/` inside
that folder, so you can swap a model without rebuilding.

Why a folder and not one .exe: torch, CUDA and the YOLO/OpenCV libraries are
about 5 GB, and a single-file build unpacks all of it into a temp folder on
every start (about 30 s each time).  The folder starts at once.  The build
needs the same Python that trained the models, because it copies that torch.
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "MangosteenInspector"
APP = ROOT / "dist" / NAME

# Every weight the GUI can use; missing ones are skipped with a warning.
WEIGHTS = [
    "results/mangosteen_yolov8n/weights/best.pt",
    "results/mangosteen_grade_only/weights/best.pt",
    "results/rambutan_detect/weights/best.pt",
    "results/avocado_detect/weights/best.pt",
    "results/other_detect/weights/best.pt",
    "results/fruit_id/best.pt",
]


def build() -> None:
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        "--onedir", "--windowed",
        "--name", NAME,
        "--collect-data", "ultralytics",     # ship its cfg/*.yaml defaults
        "--collect-data", "tkinterdnd2",     # ship the TkDND DLL (drag and drop)
        "--hidden-import", "torchvision.ops",
        "--hidden-import", "PIL.ImageTk",
        str(ROOT / "06_gui.py"),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def copy_weights() -> None:
    for rel in WEIGHTS:
        src = ROOT / rel
        if not src.exists():
            print(f"  skip (not trained): {rel}")
            continue
        dst = APP / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"  copied {rel}  ({src.stat().st_size / 1e6:.1f} MB)")


def check() -> None:
    """Run the packaged app with --check: it loads every model and writes check.txt."""
    exe = APP / f"{NAME}.exe"
    report = APP / "check.txt"
    print(f"running {exe.name} --check ...", flush=True)
    subprocess.run([str(exe), "--check"], cwd=APP, timeout=600)
    if not report.exists():
        raise SystemExit("check.txt was not written - the bundle cannot load its models")
    text = report.read_text(encoding="utf-8")
    print(text)
    if "FAIL" in text:
        raise SystemExit("self check failed, see dist/" + NAME + "/check.txt")


if __name__ == "__main__":
    build()
    print("copying weights ...")
    copy_weights()
    check()
    size = sum(f.stat().st_size for f in APP.rglob("*") if f.is_file()) / 1e9
    print(f"done: {APP}  ({size:.2f} GB)")
