# =========================================================
# train_yolo_attributes_multilabel.py
#
# Dùng:
# - best.pt (YOLO detect person)
# - train.csv / val.csv / test.csv
#
# CSV columns:
# Image,gender,is_male,has_bag,has_backpack,
# has_hat,has_longsleeves,has_longpants,has_coat_jacket
#
# Mục tiêu:
# 1. Detect person
# 2. Crop person
# 3. Train multi-label attribute model
#
# NOTE:
# YOLO classification gốc không hỗ trợ multi-label tốt như PAR,
# nên ở đây:
# → Dùng YOLO detect
# → Dùng backbone YOLO-cls + custom head multi-label
#
# pip install ultralytics torch torchvision pandas opencv-python tqdm pillow
# =========================================================

import os
import cv2
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# =========================================================
# CONFIG
# =========================================================
ROOT_DIR = "."
DATA_DIR = os.path.join(ROOT_DIR, "data")

TRAIN_CSV = os.path.join(ROOT_DIR, "train.csv")
VAL_CSV = os.path.join(ROOT_DIR, "val.csv")
TEST_CSV = os.path.join(ROOT_DIR, "test.csv")

DETECT_MODEL_PATH = os.path.join(ROOT_DIR, "best.pt")

CROP_DIR = os.path.join(ROOT_DIR, "cropped")

BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_W = 128
IMG_H = 256

ATTR_COLUMNS = [
    "is_male",
    "has_bag",
    "has_backpack",
    "has_hat",
    "has_longsleeves",
    "has_longpants",
    "has_coat_jacket"
]

# =========================================================
# DETECTOR
# =========================================================
detector = YOLO(DETECT_MODEL_PATH)


# =========================================================
# HELPERS
# =========================================================
def ensure_dirs():
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(CROP_DIR, split), exist_ok=True)


def detect_main_person(image_path):
    """
    Detect person và lấy bbox lớn nhất
    """
    image = cv2.imread(image_path)

    if image is None:
        return None

    results = detector(image, verbose=False)

    best_crop = None
    best_area = 0

    for box in results[0].boxes:
        cls = int(box.cls[0])

        # person
        if cls != 0:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        pad = 10
        h, w = image.shape[:2]

        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)

        area = (x2 - x1) * (y2 - y1)

        if area > best_area:
            best_area = area
            best_crop = image[y1:y2, x1:x2]

    if best_crop is None:
        return None

    best_crop = cv2.resize(best_crop, (IMG_W, IMG_H))
    return best_crop


# =========================================================
# BUILD CROPPED DATASET
# =========================================================
def process_csv(csv_path, split):
    df = pd.read_csv(csv_path)

    output_rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Cropping {split}"):

        image_name = row["Image"]
        image_path = os.path.join(DATA_DIR, image_name)

        crop = detect_main_person(image_path)

        if crop is None:
            continue

        save_name = os.path.splitext(image_name)[0] + ".jpg"
        save_path = os.path.join(CROP_DIR, split, save_name)

        cv2.imwrite(save_path, crop)

        new_row = {
            "Image": save_name
        }

        for attr in ATTR_COLUMNS:
            new_row[attr] = int(row[attr])

        output_rows.append(new_row)

    out_csv = os.path.join(CROP_DIR, f"{split}.csv")
    pd.DataFrame(output_rows).to_csv(out_csv, index=False)


def build_crops():
    ensure_dirs()

    process_csv(TRAIN_CSV, "train")
    process_csv(VAL_CSV, "val")
    process_csv(TEST_CSV, "test")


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

        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        in_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Linear(in_features, num_attrs)

    def forward(self, x):
        return self.backbone(x)


# =========================================================
# TRAIN
# =========================================================
def train_model():

    transform_train = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    transform_val = transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.ToTensor(),
    ])

    train_dataset = MultiLabelDataset(
        csv_path=os.path.join(CROP_DIR, "train.csv"),
        image_dir=os.path.join(CROP_DIR, "train"),
        transform=transform_train
    )

    val_dataset = MultiLabelDataset(
        csv_path=os.path.join(CROP_DIR, "val.csv"),
        image_dir=os.path.join(CROP_DIR, "val"),
        transform=transform_val
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4
    )

    model = AttributeModel(len(ATTR_COLUMNS)).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR
    )

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):

        # ======================
        # TRAIN
        # ======================
        model.train()
        train_loss = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # ======================
        # VAL
        # ======================
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_loss += loss.item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Loss: {avg_train:.4f} | "
            f"Val Loss: {avg_val:.4f}"
        )

        if avg_val < best_val_loss:
            best_val_loss = avg_val

            torch.save(
                model.state_dict(),
                os.path.join(ROOT_DIR, "best_attr_model.pt")
            )

            print("Saved best_attr_model.pt")


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":

    print("STEP 1: Build cropped dataset...")
    build_crops()

    print("STEP 2: Train multi-label attribute model...")
    train_model()

    print("DONE!")