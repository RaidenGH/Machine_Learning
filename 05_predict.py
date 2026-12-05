"""Step 4 - Demo: run the trained model on your own photo.

  python 05_predict.py --mode classify --image crop.jpg
  python 05_predict.py --mode detect --image tree.jpg --weights results/lychee_yolov8n/weights/best.pt
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


def classify(image_path, weights):
    ckpt = torch.load(weights, map_location="cpu")
    classes = ckpt["classes"]
    model = models.mobilenet_v2()
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    x = tf(Image.open(image_path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[0]
    for c, p in sorted(zip(classes, probs.tolist()), key=lambda t: -t[1]):
        print(f"{c:>10}: {p*100:5.1f}%")


def detect(image_path, weights):
    from ultralytics import YOLO
    res = YOLO(weights).predict(image_path, conf=0.25, save=True,
                                project=str(Path("results").resolve()),
                                name="predict", exist_ok=True)
    print(f"Saved annotated image in {res[0].save_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["classify", "detect"], required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", default=None)
    a = ap.parse_args()
    if a.mode == "classify":
        classify(a.image, a.weights or "results/classifier/best.pt")
    else:
        detect(a.image, a.weights or "results/lychee_yolov8n/weights/best.pt")
