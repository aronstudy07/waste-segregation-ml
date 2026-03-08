"""
Waste Classification — Model Evaluation
========================================
Runs full evaluation on the held-out test set and generates
a detailed performance report with per-class metrics.

Usage:
    python evaluate.py --model outputs/<run_id>/best_model.pth
"""

import json
import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, accuracy_score,
)
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ✅ Fixed: points to process_data not data
DATA_DIR = "./process_data"
IMG_SIZE = 224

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


class WasteClassifier(nn.Module):
    def __init__(self, num_classes, dropout=0.4):
        super().__init__()
        self.backbone = models.efficientnet_b3(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 512),
            nn.SiLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def load_model(model_path):
    ckpt        = torch.load(model_path, map_location="cpu")
    class_names = ckpt["class_names"]
    config      = ckpt.get("config", {})
    model       = WasteClassifier(len(class_names), config.get("dropout", 0.4))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device), class_names, device


def get_test_loader(batch_size=32):
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(Path(DATA_DIR) / "test", transform=tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4), ds.classes


@torch.no_grad()
def run_inference(model, loader, device):
    all_probs, all_preds, all_labels = [], [], []
    for imgs, labels in tqdm(loader, desc="Evaluating", ncols=80):
        imgs   = imgs.to(device)
        logits = model(imgs)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()
        preds  = np.argmax(probs, axis=1)
        all_probs.append(probs)
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())
    return np.concatenate(all_probs), np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(y_true, y_pred, class_names, out_dir):
    cm = confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(22, 9))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title("Confusion Matrix (Counts)", fontweight="bold")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")
    plt.setp(axes[0].get_xticklabels(), rotation=45, ha="right")

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title("Confusion Matrix (Normalized)", fontweight="bold")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")
    plt.setp(axes[1].get_xticklabels(), rotation=45, ha="right")

    plt.tight_layout()
    path = out_dir / "eval_confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Confusion matrix → {path}")


def plot_roc_curves(y_true, all_probs, class_names, out_dir):
    from sklearn.preprocessing import label_binarize
    n     = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n)))

    # Split into 2 rows for 15 classes
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    mid   = n // 2
    halves = [class_names[:mid], class_names[mid:]]
    idxs   = [list(range(mid)), list(range(mid, n))]

    colors = plt.cm.tab20.colors

    for ax_i, (ax, names, idx_list) in enumerate(zip(axes, halves, idxs)):
        for i, cls in zip(idx_list, names):
            fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
            auc = roc_auc_score(y_bin[:, i], all_probs[:, i])
            ax.plot(fpr, tpr, lw=2, color=colors[i % len(colors)],
                    label=f"{cls} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curves (classes {idx_list[0]+1}–{idx_list[-1]+1})",
                     fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path = out_dir / "eval_roc_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📈 ROC curves → {path}")


def plot_confidence_distribution(all_probs, all_preds, all_labels, class_names, out_dir):
    correct_confs   = [all_probs[i, all_preds[i]] for i in range(len(all_preds))
                       if all_preds[i] == all_labels[i]]
    incorrect_confs = [all_probs[i, all_preds[i]] for i in range(len(all_preds))
                       if all_preds[i] != all_labels[i]]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(correct_confs,   bins=30, alpha=0.7, color="#2ecc71",
            label=f"Correct ({len(correct_confs)})",   density=True)
    ax.hist(incorrect_confs, bins=30, alpha=0.7, color="#e74c3c",
            label=f"Incorrect ({len(incorrect_confs)})", density=True)
    ax.set_xlabel("Confidence Score", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Prediction Confidence Distribution", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    path = out_dir / "eval_confidence_dist.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📉 Confidence distribution → {path}")


def save_report(y_true, y_pred, all_probs, class_names, out_dir):
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    report["overall_accuracy"] = accuracy_score(y_true, y_pred)

    path = out_dir / "eval_report.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n📋 Classification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))
    print(f"💾 Report JSON → {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",      type=str, required=True)
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    model_path = Path(args.model)
    out_dir    = model_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("  🗑️  Waste Classifier — Evaluation (15 Classes)")
    print("=" * 55)

    model, class_names, device = load_model(model_path)
    loader, ds_classes         = get_test_loader(args.batch_size)

    print(f"🖥️  Device   : {device}")
    print(f"📦 Classes  : {class_names}\n")

    all_probs, all_preds, all_labels = run_inference(model, loader, device)

    save_report(all_labels, all_preds, all_probs, class_names, out_dir)
    plot_confusion_matrix(all_labels, all_preds, class_names, out_dir)
    plot_roc_curves(all_labels, all_probs, class_names, out_dir)
    plot_confidence_distribution(all_probs, all_preds, all_labels, class_names, out_dir)

    print(f"\n✅ Evaluation complete! All plots saved to: {out_dir}/")


if __name__ == "__main__":
    main()
