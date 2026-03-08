"""
Waste Classification — Training Pipeline
=========================================
Fine-tunes EfficientNet-B3 on 15-class waste dataset.

Usage:
    python train.py
    python train.py --epochs 50 --batch_size 32 --use_weighted_sampler
"""

import os
import json
import time
import argparse
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


# ─── CONFIG ───────────────────────────────────────────────────────────────────
DATA_DIR   = "./process_data"
OUTPUT_DIR = "./outputs"

DEFAULT_CONFIG = {
    "model":                    "efficientnet_b3",
    "img_size":                 224,
    "batch_size":               32,
    "epochs":                   40,
    "lr":                       1e-3,
    "weight_decay":             1e-4,
    "dropout":                  0.4,
    "label_smoothing":          0.1,
    "unfreeze_epoch":           10,
    "use_weighted_sampler":     False,
    "num_workers":              4,
    "early_stopping_patience":  8,
}

# ── 15 Waste Classes ──────────────────────────────────────────────────────────
WASTE_CLASSES = [
    "plastic",
    "glass",
    "metal",
    "card board",
    "food wastage",
    "battery",
    "biological",
    "cloths",
    "egg waste",
    "paper",
    "office waste",
    "shoe",
    "styrofoam",
    "paper cups",
    "tea bags",
    "steel cans",
]
# ──────────────────────────────────────────────────────────────────────────────


# ─── DATA AUGMENTATION ────────────────────────────────────────────────────────
def get_transforms(img_size: int, split: str):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomRotation(degrees=30),
            transforms.RandomGrayscale(p=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),               # ✅ ToTensor before RandomErasing
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),  # ✅ after ToTensor
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ─── MODEL ────────────────────────────────────────────────────────────────────
class WasteClassifier(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.backbone = models.efficientnet_b3(
            weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1
        )
        for param in self.backbone.parameters():
            param.requires_grad = False

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 512),
            nn.SiLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
        )

    def unfreeze_backbone(self, layers: int = 30):
        params = list(self.backbone.features.parameters())
        for param in params[-layers:]:
            param.requires_grad = True
        print(f"  🔓 Unfroze last {layers} backbone layers for fine-tuning.")

    def forward(self, x):
        return self.backbone(x)


# ─── WEIGHTED SAMPLER ─────────────────────────────────────────────────────────
def make_weighted_sampler(dataset):
    class_counts   = np.bincount(dataset.targets)
    weights        = 1.0 / class_counts
    sample_weights = [weights[t] for t in dataset.targets]
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


# ─── TRAINING & VALIDATION ────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in tqdm(loader, desc="  Train", leave=False, ncols=80):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            outputs = model(imgs)
            loss    = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * imgs.size(0)
        _, predicted = outputs.max(1)
        correct      += predicted.eq(labels).sum().item()
        total        += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="  Val  ", leave=False, ncols=80):
        imgs, labels = imgs.to(device), labels.to(device)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            outputs = model(imgs)
            loss    = criterion(outputs, labels)

        total_loss += loss.item() * imgs.size(0)
        _, predicted = outputs.max(1)
        correct      += predicted.eq(labels).sum().item()
        total        += imgs.size(0)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


# ─── PLOTTING ─────────────────────────────────────────────────────────────────
def plot_training_curves(history: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#e74c3c", lw=2)
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss",   color="#3498db", lw=2)
    axes[0].set_title("Loss", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [a*100 for a in history["train_acc"]], label="Train Acc", color="#e74c3c", lw=2)
    axes[1].plot(epochs, [a*100 for a in history["val_acc"]],   label="Val Acc",   color="#3498db", lw=2)
    axes[1].set_title("Accuracy (%)", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📈 Training curves → {out_dir / 'training_curves.png'}")


def plot_confusion_matrix(y_true, y_pred, class_names, out_dir: Path):
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, ax=ax
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title("Normalized Confusion Matrix — 15 Classes", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Confusion matrix → {out_dir / 'confusion_matrix.png'}")


# ─── EARLY STOPPING ───────────────────────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience: int = 8, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = float("inf")

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


# ─── MAIN TRAINING LOOP ───────────────────────────────────────────────────────
def train(config: dict):
    run_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(OUTPUT_DIR) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"\n🖥️  Device: {device}")

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = datasets.ImageFolder(
        Path(DATA_DIR) / "train",
        transform=get_transforms(config["img_size"], "train")
    )
    val_ds = datasets.ImageFolder(
        Path(DATA_DIR) / "val",
        transform=get_transforms(config["img_size"], "val")
    )
    test_ds = datasets.ImageFolder(
        Path(DATA_DIR) / "test",
        transform=get_transforms(config["img_size"], "test")
    )

    sampler = make_weighted_sampler(train_ds) if config["use_weighted_sampler"] else None
    shuffle = not config["use_weighted_sampler"]

    train_loader = DataLoader(
        train_ds, batch_size=config["batch_size"],
        shuffle=shuffle, sampler=sampler,
        num_workers=config["num_workers"], pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["batch_size"],
        shuffle=False, num_workers=config["num_workers"], pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=config["batch_size"],
        shuffle=False, num_workers=config["num_workers"], pin_memory=True
    )

    class_names = train_ds.classes
    num_classes = len(class_names)
    print(f"📦 Classes ({num_classes}): {class_names}")
    print(f"   Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model     = WasteClassifier(num_classes=num_classes, dropout=config["dropout"]).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=1e-6)
    scaler    = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    stopper   = EarlyStopping(patience=config["early_stopping_patience"])

    # ── Training loop ─────────────────────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc    = 0.0
    best_model_path = out_dir / "best_model.pth"

    print(f"\n🚀 Starting training for {config['epochs']} epochs...\n")

    for epoch in range(1, config["epochs"] + 1):
        t0 = time.time()

        if epoch == config["unfreeze_epoch"]:
            model.unfreeze_backbone(layers=30)
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=config["lr"] * 0.1, weight_decay=config["weight_decay"]
            )
            scheduler = CosineAnnealingLR(
                optimizer, T_max=config["epochs"] - epoch, eta_min=1e-7
            )

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        val_loss, val_acc, val_preds, val_labels = evaluate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0
        marker  = " ⭐" if val_acc > best_val_acc else ""

        print(
            f"Epoch [{epoch:02d}/{config['epochs']}]  "
            f"Loss: {train_loss:.4f}/{val_loss:.4f}  "
            f"Acc: {train_acc*100:.2f}%/{val_acc*100:.2f}%  "
            f"({elapsed:.1f}s){marker}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_acc":     best_val_acc,
                "class_names": class_names,
                "config":      config,
            }, best_model_path)

        if stopper(val_loss):
            print(f"\n🛑 Early stopping triggered at epoch {epoch}")
            break

    # ── Final Evaluation ──────────────────────────────────────────────────────
    print(f"\n📋 Loading best model (val_acc={best_val_acc*100:.2f}%)...")
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    _, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
    print(f"\n🏁 Test Accuracy: {test_acc*100:.2f}%")
    print("\n" + classification_report(test_labels, test_preds, target_names=class_names))

    plot_training_curves(history, out_dir)
    plot_confusion_matrix(test_labels, test_preds, class_names, out_dir)
    export_onnx(model, config["img_size"], out_dir, device)

    print(f"\n✅ Training complete! All outputs saved to: {out_dir}/")
    return best_model_path


# ─── ONNX EXPORT ─────────────────────────────────────────────────────────────
def export_onnx(model, img_size, out_dir, device):
    try:
        model.eval()
        dummy     = torch.randn(1, 3, img_size, img_size).to(device)
        onnx_path = out_dir / "waste_classifier.onnx"
        torch.onnx.export(
            model, dummy, onnx_path,
            export_params=True, opset_version=13,
            input_names=["image"], output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}
        )
        print(f"  📦 ONNX model exported → {onnx_path}")
    except Exception as e:
        print(f"  ⚠️  ONNX export skipped: {e}")


# ─── CLI ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Waste Classifier Training — 15 Classes")
    p.add_argument("--epochs",               type=int,   default=DEFAULT_CONFIG["epochs"])
    p.add_argument("--batch_size",           type=int,   default=DEFAULT_CONFIG["batch_size"])
    p.add_argument("--lr",                   type=float, default=DEFAULT_CONFIG["lr"])
    p.add_argument("--dropout",              type=float, default=DEFAULT_CONFIG["dropout"])
    p.add_argument("--unfreeze_epoch",       type=int,   default=DEFAULT_CONFIG["unfreeze_epoch"])
    p.add_argument("--use_weighted_sampler", action="store_true")
    p.add_argument("--num_workers",          type=int,   default=DEFAULT_CONFIG["num_workers"])
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    config = {**DEFAULT_CONFIG, **vars(args)}

    print("=" * 55)
    print("  🗑️  Waste Classification — Training (15 Classes)")
    print("=" * 55)
    print(json.dumps(config, indent=2))

    train(config)
