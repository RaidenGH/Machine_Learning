"""Step 3 (detection) - Train YOLOv8n to find lychees AND grade their ripeness.

Usage:
  python 03_train_detect.py --data prepared/detection/data.yaml --epochs 80
"""
import argparse
import json
import os
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="prepared/detection/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    # Windows spawns workers slowly and this machine has ~6 GB RAM free, so keep
    # the default low; raise it if you have memory to spare.
    ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 8)
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="train on this fraction of the images (quick experiments)")
    ap.add_argument("--name", default="lychee_yolov8n")
    ap.add_argument("--resume", action="store_true",
                    help="resume training from results/<name>/weights/last.pt")
    args = ap.parse_args()

    # Ultralytics nests `project` under its own runs_dir, so pass an absolute
    # path to keep every output inside ./results as the README promises.
    project = Path("results").resolve()

    if args.resume:
        last_weights = Path("results").resolve() / args.name / "weights" / "last.pt"
        model = YOLO(str(last_weights))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        # Ultralytics already applies flips, HSV colour shifts, scaling and mosaic
        # augmentation while training, so no pre-augmented images are needed.
        model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz,
                    batch=args.batch, workers=args.workers, fraction=args.fraction,
                    patience=30, project=str(project), name=args.name,
                    exist_ok=True, seed=42, plots=True)

    best_weights = Path(model.trainer.save_dir) / "weights" / "best.pt"
    best = YOLO(str(best_weights))
    metrics = best.val(data=args.data, split="test", project=str(project),
                       name=args.name + "_test", exist_ok=True, plots=True)
    print(f"\nBest weights: {best_weights}")
    print("\nTEST SET RESULTS")
    run_dir = Path(model.trainer.save_dir)
    (run_dir / "test_metrics.json").write_text(json.dumps({
        "data": args.data,
        "weights": str(best_weights),
        "classes": best.names,
        "precision": round(metrics.box.mp, 4),
        "recall": round(metrics.box.mr, 4),
        "mAP50": round(metrics.box.map50, 4),
        "mAP50-95": round(metrics.box.map, 4),
    }, indent=2), encoding="utf-8")
    print(f"  precision : {metrics.box.mp:.3f}")
    print(f"  recall    : {metrics.box.mr:.3f}")
    print(f"  mAP50     : {metrics.box.map50:.3f}")
    print(f"  mAP50-95  : {metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
