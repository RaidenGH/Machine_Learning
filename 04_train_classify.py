"""Step 3 (classification) - MobileNetV2 transfer learning on cropped lychees.

Classes: unripe / semi-ripe / ripe (see common.py).

Usage:
  python 04_train_classify.py --data prepared/classification --epochs 20
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="prepared/classification")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--warmup-epochs", type=int, default=3,
                    help="epochs with the backbone frozen (head only)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2,
                    help="DataLoader workers (0 is safest on Windows)")
    ap.add_argument("--out", default="results/classifier")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),  # keep hue: colour = ripeness
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    root = Path(args.data)
    train_ds = datasets.ImageFolder(root / "train", train_tf)
    val_ds = datasets.ImageFolder(root / "val", eval_tf)
    test_ds = datasets.ImageFolder(root / "test", eval_tf)
    classes = train_ds.classes
    print(f"classes: {classes} | train {len(train_ds)} val {len(val_ds)} test {len(test_ds)}")

    train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(val_ds, args.batch, num_workers=args.workers)
    test_dl = DataLoader(test_ds, args.batch, num_workers=args.workers)

    # class weights so a rare class is not ignored
    counts = np.bincount(train_ds.targets, minlength=len(classes)).astype(float)
    weights = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)),
                           dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.to(device)

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc, best_path = 0.0, out / "best.pt"
    for ep in range(1, args.epochs + 1):
        freeze = ep <= args.warmup_epochs
        for p in model.features.parameters():
            p.requires_grad = not freeze
        lr = 1e-3 if freeze else 1e-4
        params = model.classifier.parameters() if freeze else model.parameters()
        opt = torch.optim.Adam(params, lr=lr)
        tl, ta = run_epoch(model, train_dl, loss_fn, device, opt)
        vl, va = run_epoch(model, val_dl, loss_fn, device)
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(v)
        print(f"epoch {ep:>2}/{args.epochs} | train loss {tl:.3f} acc {ta:.3f} "
              f"| val loss {vl:.3f} acc {va:.3f}{'  <-- freeze' if freeze else ''}")
        if va > best_acc:
            best_acc = va
            torch.save({"state_dict": model.state_dict(), "classes": classes}, best_path)

    # ---- final evaluation on the untouched test set ----
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in test_dl:
            preds += model(x.to(device)).argmax(1).cpu().tolist()
            labels += y.tolist()
    report = classification_report(labels, preds, target_names=classes, digits=3)
    print("\nTEST SET RESULTS\n" + report)
    (out / "test_report.txt").write_text(report)
    json.dump(hist, open(out / "history.json", "w"))

    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(hist["train_loss"], label="train")
    axs[0].plot(hist["val_loss"], label="val")
    axs[0].set_title("Loss")
    axs[0].legend()
    axs[1].plot(hist["train_acc"], label="train")
    axs[1].plot(hist["val_acc"], label="val")
    axs[1].set_title("Accuracy")
    axs[1].legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    print(f"Saved model, report and plots in {out}/")


if __name__ == "__main__":
    main()
