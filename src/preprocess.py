"""
preprocess.py
-------------
Load plant images from data/dataset/, preprocess and save as numpy arrays.
Expected folder structure:
  data/dataset/Tulsi/img1.jpg
  data/dataset/Neem/img1.jpg
  ...
"""

import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

# ── Config ───────────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'dataset')
OUT_DIR     = os.path.join(os.path.dirname(__file__), '..', 'data')
IMG_SIZE    = 128   # larger than sign language — plants need more detail
TEST_SIZE   = 0.2
RANDOM_SEED = 42
# ─────────────────────────────────────────────────────────────────────────────


def load_dataset():
    class_names = sorted([
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ])
    X, y = [], []

    for label, class_name in enumerate(class_names):
        folder = os.path.join(DATASET_DIR, class_name)
        count  = 0
        for img_file in os.listdir(folder):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img = cv2.imread(os.path.join(folder, img_file))
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            X.append(img)
            y.append(label)
            count += 1
        print(f"  Loaded {count} images for '{class_name}'")

    return np.array(X, dtype='float32'), np.array(y, dtype='int32'), class_names


def preprocess():
    print("Loading dataset...")
    X, y, class_names = load_dataset()

    # Normalize
    X = X / 255.0

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    print(f"\nTotal images : {len(X)}")
    print(f"Classes      : {len(class_names)} → {class_names}")
    print(f"Train        : {len(X_train)}")
    print(f"Test         : {len(X_test)}")

    np.save(os.path.join(OUT_DIR, 'X_train.npy'),     X_train)
    np.save(os.path.join(OUT_DIR, 'X_test.npy'),      X_test)
    np.save(os.path.join(OUT_DIR, 'y_train.npy'),     y_train)
    np.save(os.path.join(OUT_DIR, 'y_test.npy'),      y_test)
    np.save(os.path.join(OUT_DIR, 'class_names.npy'), np.array(class_names))
    print(f"\nSaved preprocessed arrays to {OUT_DIR}/")


if __name__ == '__main__':
    preprocess()
