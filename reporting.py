# =========================================================
# reporting.py
#
# Chạy sau khi đã train xong:
# python reporting.py
#
# Yêu cầu:
# - best_attr_model.pt
# - cropped/val.csv
# - cropped/test.csv
#
# OUTPUT:
# ├── report_output/
# │   ├── val_summary.csv
# │   ├── test_summary.csv
# │   ├── val_per_attribute_metrics.csv
# │   ├── test_per_attribute_metrics.csv
# │   ├── val_classification_report.txt
# │   ├── test_classification_report.txt
# │   ├── loss_curve.png (nếu có metrics.csv)
# │   ├── f1_curve.png (nếu có metrics.csv)
# │   ├── confusion_matrix_*.png
# │   └── roc_curve_*.png
#
# pip install torch torchvision pandas scikit-learn matplotlib pillow
# =========================================================

import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    classification_report
)

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models


# =========================================================
# CONFIG
# =========================================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

CROP_DIR = os.path.join(ROOT_DIR, "cropped")
MODEL_PATH = os.path.join(ROOT_DIR, "best_attr_model.pt")

OUTPUT_DIR = os.path.join(ROOT_DIR, "report_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_W = 128
IMG_H = 256
BATCH_SIZE = 32

ATTR_COLUMNS = [
    "is_male",
    "has_bag",
    "has_backpack",
    "has_hat",
    "has_longsleeves",
    "has_longpants",
    "has_coat_jacket"
]

THRESHOLD = 0.5


# =========================================================
# DATASET
# =========================================================
class MultiLabelDataset(Dataset):
    def __init__(self, csv_path, image_dir, transform=None):
        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.image_dir, row["Image"])

        image = Image.open(img_path).convert("RGB")

        labels = torch.tensor(
            row[ATTR_COLUMNS].values.astype(np.float32)
        )

        if self.transform:
            image = self.transform(image)

        return image, labels


# =========================================================
# MODEL
# =========================================================
class AttributeModel(nn.Module):
    def __init__(self, num_attrs):
        super().__init__()

        self.backbone = models.resnet50(weights=None)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_attrs)

    def forward(self, x):
        return self.backbone(x)


# =========================================================
# LOAD MODEL
# =========================================================
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")

    model = AttributeModel(len(ATTR_COLUMNS)).to(DEVICE)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE)
    )

    model.eval()

    return model


# =========================================================
# PLOT CONFUSION MATRIX
# =========================================================
def save_confusion_matrix(cm, attr, split):

    plt.figure()
    plt.imshow(cm)
    plt.title(f"{split.upper()} Confusion Matrix - {attr}")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"{split}_confusion_matrix_{attr}.png"
        )
    )

    plt.close()


# =========================================================
# PLOT ROC
# =========================================================
def save_roc_curve(y_true, y_prob, attr, split):

    try:
        fpr, tpr, _ = roc_curve(y_true, y_prob)

        plt.figure()
        plt.plot(fpr, tpr)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{split.upper()} ROC Curve - {attr}")

        plt.savefig(
            os.path.join(
                OUTPUT_DIR,
                f"{split}_roc_curve_{attr}.png"
            )
        )

        plt.close()

    except:
        pass


# =========================================================
# EVALUATE
# =========================================================
def evaluate(split="test"):

    print(f"\n===== Evaluating {split.upper()} =====")

    transform = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ToTensor(),
    ])

    csv_path = os.path.join(CROP_DIR, f"{split}.csv")
    image_dir = os.path.join(CROP_DIR, split)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing CSV: {csv_path}")

    dataset = MultiLabelDataset(
        csv_path=csv_path,
        image_dir=image_dir,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = load_model()

    criterion = nn.BCEWithLogitsLoss()

    all_labels = []
    all_probs = []

    total_loss = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            probs = torch.sigmoid(outputs)

            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_labels = np.concatenate(all_labels, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)

    all_preds = (all_probs >= THRESHOLD).astype(int)

    avg_loss = total_loss / len(loader)

    # =====================================================
    # METRICS
    # =====================================================
    rows = []

    mean_acc = []
    mean_f1 = []

    report_lines = []

    for i, attr in enumerate(ATTR_COLUMNS):

        y_true = all_labels[:, i]
        y_pred = all_preds[:, i]
        y_prob = all_probs[:, i]

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        try:
            auc = roc_auc_score(y_true, y_prob)
        except:
            auc = np.nan

        mean_acc.append(acc)
        mean_f1.append(f1)

        rows.append({
            "attribute": attr,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": auc
        })

        # Report text
        report_lines.append(f"\n===== {attr} =====\n")
        report_lines.append(
            classification_report(
                y_true,
                y_pred,
                zero_division=0
            )
        )

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        save_confusion_matrix(cm, attr, split)

        # ROC
        save_roc_curve(y_true, y_prob, attr, split)

    # =====================================================
    # SAVE PER ATTRIBUTE CSV
    # =====================================================
    metrics_df = pd.DataFrame(rows)

    metrics_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{split}_per_attribute_metrics.csv"
        ),
        index=False
    )

    # =====================================================
    # SUMMARY CSV
    # =====================================================
    summary = pd.DataFrame([{
        "split": split,
        "loss": avg_loss,
        "mean_accuracy_mA": np.mean(mean_acc),
        "mean_f1": np.mean(mean_f1)
    }])

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{split}_summary.csv"
        ),
        index=False
    )

    # =====================================================
    # TXT REPORT
    # =====================================================
    with open(
        os.path.join(
            OUTPUT_DIR,
            f"{split}_classification_report.txt"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        f.write(f"{split.upper()} LOSS: {avg_loss:.4f}\n")
        f.write(f"Mean Accuracy (mA): {np.mean(mean_acc):.4f}\n")
        f.write(f"Mean F1: {np.mean(mean_f1):.4f}\n")

        for line in report_lines:
            f.write(line)

    # Console summary
    print(f"{split.upper()} LOSS: {avg_loss:.4f}")
    print(f"{split.upper()} Mean Accuracy (mA): {np.mean(mean_acc):.4f}")
    print(f"{split.upper()} Mean F1: {np.mean(mean_f1):.4f}")


# =========================================================
# OPTIONAL TRAIN CURVE
# =========================================================
def plot_training_curves():

    metrics_path = os.path.join(ROOT_DIR, "metrics.csv")

    if not os.path.exists(metrics_path):
        print("metrics.csv not found -> skip loss/f1 curves.")
        return

    df = pd.read_csv(metrics_path)

    if "epoch" not in df.columns:
        return

    # LOSS
    if "train_loss" in df.columns and "val_loss" in df.columns:

        plt.figure()
        plt.plot(df["epoch"], df["train_loss"], label="Train Loss")
        plt.plot(df["epoch"], df["val_loss"], label="Val Loss")

        plt.legend()
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Loss Curve")

        plt.savefig(
            os.path.join(OUTPUT_DIR, "loss_curve.png")
        )

        plt.close()

    # F1
    if "mean_f1" in df.columns:

        plt.figure()
        plt.plot(df["epoch"], df["mean_f1"])

        plt.xlabel("Epoch")
        plt.ylabel("Mean F1")
        plt.title("F1 Curve")

        plt.savefig(
            os.path.join(OUTPUT_DIR, "f1_curve.png")
        )

        plt.close()


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":

    print("Generating reporting files...")

    evaluate("val")
    evaluate("test")

    plot_training_curves()

    print("\nDONE!")
    print("Check folder: report_output/")