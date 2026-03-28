"""
SignVision — Real Data Model Training
Uses the Kaggle ASL Alphabet Dataset to train a production-quality KNN model.

Setup:
  1. Download dataset from https://www.kaggle.com/datasets/khansatehreem/asl-alphabet-dataset
  2. Extract to ml/data/asl_alphabet_train/ (folder with A/ B/ C/ ... Z/ subfolders)
  3. Run: python ml/train_model.py

Output: ml/asl_model.pkl
"""

import os
import cv2
import numpy as np
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    print("MediaPipe not found. Install with: pip install mediapipe")
    exit(1)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), "data", "custom_dataset")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "asl_model.pkl")
LABELS     = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
MAX_IMAGES = 200  # Capturing 200 images per class

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands    = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)


def extract_landmarks(img_path):
    """Return normalised 42-element landmark vector or None."""
    img = cv2.imread(img_path)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if not result.multi_hand_landmarks:
        return None
    lm = result.multi_hand_landmarks[0]
    pts = [(l.x, l.y) for l in lm.landmark]
    base_x, base_y = pts[0]
    pts_norm = [(x - base_x, y - base_y) for x, y in pts]
    max_dist = max(abs(x) + abs(y) for x, y in pts_norm) or 1
    flat = [(x / max_dist, y / max_dist) for x, y in pts_norm]
    return [v for pair in flat for v in pair]


def main():
    if not os.path.isdir(DATA_DIR):
        print(f"Data directory not found: {DATA_DIR}")
        print("Please download the Kaggle ASL Alphabet Dataset and extract to ml/data/asl_alphabet_train/")
        return

    X, y = [], []
    print("Extracting landmarks from images...")
    for label in LABELS:
        class_dir = os.path.join(DATA_DIR, label)
        if not os.path.isdir(class_dir):
            print(f"  Skipping {label} — folder not found")
            continue
        imgs = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))][:MAX_IMAGES]
        count = 0
        for fname in imgs:
            feat = extract_landmarks(os.path.join(class_dir, fname))
            if feat:
                X.append(feat)
                y.append(label)
                count += 1
        print(f"  {label}: {count} samples")

    print(f"\nTotal samples: {len(X)}")
    if len(X) < 50:
        print("Too few samples. Check dataset path.")
        return

    X = np.array(X)
    y = np.array(y)

    print(f"\nTraining KNN Model on {len(X)} total samples...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='distance', n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")

    hands.close()


if __name__ == "__main__":
    main()
