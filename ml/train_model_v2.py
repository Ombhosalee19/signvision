"""
SignVision — Enhanced Model Training v2
Produces a higher-accuracy model by:
  1. Richer features: 42 XY coords + 15 inter-finger angles + 10 key distances = 67 features
  2. Multiple classifiers compared via cross-validation (KNN, SVM, Random Forest)
  3. Data augmentation (Gaussian noise + slight scaling jitter)
  4. Hyperparameter tuning for the best model
  5. Confusion matrix and per-class accuracy report

Usage:
  python ml/train_model_v2.py

Output: ml/asl_model.pkl  (overwrites the old model)
"""

import os
import sys
import cv2
import math
import numpy as np
import joblib
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    import mediapipe as mp
except ImportError:
    print("MediaPipe not found. Install with: pip install mediapipe")
    sys.exit(1)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR       = os.path.join(os.path.dirname(__file__), "data", "custom_dataset")
MODEL_PATH     = os.path.join(os.path.dirname(__file__), "asl_model.pkl")
SCALER_PATH    = os.path.join(os.path.dirname(__file__), "scaler.pkl")
LABELS         = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
MAX_IMAGES     = 200   # per class
AUGMENT_COPIES = 3     # augmented copies per real sample
TEST_SIZE      = 0.2
RANDOM_STATE   = 42

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

# ── Finger landmark indices ───────────────────────────────────────────────────
# Thumb: 1-4, Index: 5-8, Middle: 9-12, Ring: 13-16, Pinky: 17-20
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_MIDS = [3, 7, 11, 15, 19]
FINGER_BASES = [2, 6, 10, 14, 18]

# Key landmark pairs for distance features
DISTANCE_PAIRS = [
    (4, 8),   # thumb tip to index tip
    (4, 12),  # thumb tip to middle tip
    (4, 16),  # thumb tip to ring tip
    (4, 20),  # thumb tip to pinky tip
    (8, 12),  # index tip to middle tip
    (12, 16), # middle tip to ring tip
    (16, 20), # ring tip to pinky tip
    (0, 4),   # wrist to thumb tip
    (0, 8),   # wrist to index tip
    (0, 12),  # wrist to middle tip
]

# Triplets for angle features (vertex is middle point)
ANGLE_TRIPLETS = [
    (0, 2, 4),   # thumb angle at base
    (0, 5, 8),   # index angle at base
    (0, 9, 12),  # middle angle at base
    (0, 13, 16), # ring angle at base
    (0, 17, 20), # pinky angle at base
    (2, 3, 4),   # thumb curl
    (5, 6, 8),   # index curl (skip pip for speed)
    (9, 10, 12), # middle curl
    (13, 14, 16),# ring curl
    (17, 18, 20),# pinky curl
    (4, 0, 8),   # thumb-wrist-index spread
    (8, 0, 12),  # index-wrist-middle spread
    (12, 0, 16), # middle-wrist-ring spread
    (16, 0, 20), # ring-wrist-pinky spread
    (4, 0, 20),  # thumb-wrist-pinky total spread
]


def compute_angle(p1, p2, p3):
    """Angle at p2 formed by p1-p2-p3 in radians."""
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])
    dot = v1[0]*v2[0] + v1[1]*v2[1]
    mag1 = math.sqrt(v1[0]**2 + v1[1]**2) or 1e-8
    mag2 = math.sqrt(v2[0]**2 + v2[1]**2) or 1e-8
    cos_angle = max(-1, min(1, dot / (mag1 * mag2)))
    return math.acos(cos_angle)


def compute_distance(p1, p2):
    """Euclidean distance between two 2D points."""
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)


def extract_features(hand_landmarks_or_img_path, is_path=False):
    """
    Extract rich 67-element feature vector:
      - 42: normalised XY coordinates of 21 landmarks
      - 15: inter-finger/curl angles
      - 10: key pairwise distances
    Returns None if no hand detected (image path mode).
    """
    if is_path:
        img = cv2.imread(hand_landmarks_or_img_path)
        if img is None:
            return None
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        if not result.multi_hand_landmarks:
            return None
        landmarks = result.multi_hand_landmarks[0]
        pts = [(l.x, l.y) for l in landmarks.landmark]
    else:
        # Direct landmark object
        pts = [(lm.x, lm.y) for lm in hand_landmarks_or_img_path.landmark]

    # ── Part 1: Normalised XY coordinates (42 features) ──────────────────
    base_x, base_y = pts[0]
    pts_norm = [(x - base_x, y - base_y) for x, y in pts]
    max_dist = max(abs(x) + abs(y) for x, y in pts_norm) or 1
    xy_flat = []
    for x, y in pts_norm:
        xy_flat.extend([x / max_dist, y / max_dist])

    # ── Part 2: Angles (15 features) ─────────────────────────────────────
    angles = []
    for i, j, k in ANGLE_TRIPLETS:
        angle = compute_angle(pts[i], pts[j], pts[k])
        angles.append(angle / math.pi)  # normalise to [0, 1]

    # ── Part 3: Distances (10 features) ──────────────────────────────────
    distances = []
    for i, j in DISTANCE_PAIRS:
        d = compute_distance(pts[i], pts[j])
        distances.append(d)
    # normalise distances by max
    max_d = max(distances) or 1
    distances = [d / max_d for d in distances]

    return xy_flat + angles + distances


def augment_features(features, n_copies=3, noise_std=0.015, scale_range=(0.95, 1.05)):
    """Generate augmented copies with Gaussian noise and scale jitter."""
    rng = np.random.default_rng()
    augmented = []
    feat = np.array(features)
    for _ in range(n_copies):
        noise = rng.normal(0, noise_std, len(feat))
        scale = rng.uniform(*scale_range)
        aug = feat * scale + noise
        augmented.append(aug.tolist())
    return augmented


def main():
    if not os.path.isdir(DATA_DIR):
        print(f"[ERROR] Data directory not found: {DATA_DIR}")
        print("Run capture_data.py first, or download the Kaggle ASL dataset.")
        return

    print("=" * 60)
    print("  SignVision - Enhanced Model Training v2")
    print("=" * 60)

    # ── Step 1: Extract features from all images ──────────────────────────
    X_raw, y_raw = [], []
    skipped_total = 0
    print("\n[1/5] Extracting rich features from images...")

    for label in LABELS:
        class_dir = os.path.join(DATA_DIR, label)
        if not os.path.isdir(class_dir):
            print(f"  [!] Skipping {label} - folder not found")
            continue
        imgs = sorted([f for f in os.listdir(class_dir)
                       if f.lower().endswith(('.jpg', '.png', '.jpeg'))])[:MAX_IMAGES]
        count = 0
        skipped = 0
        for fname in imgs:
            feat = extract_features(os.path.join(class_dir, fname), is_path=True)
            if feat:
                X_raw.append(feat)
                y_raw.append(label)
                count += 1
            else:
                skipped += 1
        skipped_total += skipped
        print(f"  {label}: {count} extracted, {skipped} skipped (no hand detected)")

    print(f"\n  Total raw samples: {len(X_raw)} | Skipped: {skipped_total}")
    if len(X_raw) < 100:
        print("[ERROR] Too few valid samples. Check your dataset.")
        return

    # ── Step 2: Data augmentation ─────────────────────────────────────────
    print(f"\n[2/5] Augmenting data ({AUGMENT_COPIES}x copies per sample)...")
    X_aug, y_aug = list(X_raw), list(y_raw)
    for feat, label in zip(X_raw, y_raw):
        copies = augment_features(feat, n_copies=AUGMENT_COPIES)
        for c in copies:
            X_aug.append(c)
            y_aug.append(label)
    print(f"  Total samples after augmentation: {len(X_aug)}")

    X = np.array(X_aug)
    y = np.array(y_aug)

    # ── Step 3: Train/test split ──────────────────────────────────────────
    print(f"\n[3/5] Splitting data (test={TEST_SIZE*100:.0f}%)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # ── Step 4: Compare multiple classifiers ──────────────────────────────
    print("\n[4/5] Comparing classifiers with 5-fold cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    classifiers = {
        "KNN (K=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1))
        ]),
        "KNN (K=7)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1))
        ]),
        "KNN (K=3)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=3, weights="distance", n_jobs=-1))
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=True))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1
            ))
        ]),
    }

    best_name, best_score, best_model = "", 0, None
    for name, model in classifiers.items():
        t0 = time.time()
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        elapsed = time.time() - t0
        mean_acc = scores.mean() * 100
        std_acc = scores.std() * 100
        print(f"  {name:20s} -> {mean_acc:.2f}% +/- {std_acc:.2f}%  ({elapsed:.1f}s)")
        if mean_acc > best_score:
            best_score = mean_acc
            best_name = name
            best_model = model

    print(f"\n  [BEST] {best_name} ({best_score:.2f}%)")

    # ── Step 5: Train best model on full train set & evaluate on test ─────
    print(f"\n[5/5] Training final model ({best_name}) on full training set...")
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    test_acc = accuracy_score(y_test, y_pred) * 100
    print(f"\n{'='*60}")
    print(f"  FINAL TEST ACCURACY: {test_acc:.2f}%")
    print(f"{'='*60}")
    print(f"\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    # Per-class accuracy
    print("Per-class accuracy:")
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    for i, label in enumerate(LABELS):
        total = cm[i].sum()
        correct = cm[i][i]
        if total > 0:
            pct = correct / total * 100
            bar = "#" * int(pct / 5) + "." * (20 - int(pct / 5))
            print(f"  {label}: [{bar}] {pct:.1f}% ({correct}/{total})")

    # Save model
    joblib.dump(best_model, MODEL_PATH)
    print(f"\n[OK] Model saved -> {MODEL_PATH}")

    # Save feature info so app.py knows what feature version to use
    info = {
        "version": 2,
        "n_features": 67,
        "model_name": best_name,
        "test_accuracy": test_acc,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "augmentation": AUGMENT_COPIES,
    }
    info_path = os.path.join(os.path.dirname(__file__), "model_info.json")
    import json
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"[OK] Model info saved -> {info_path}")

    hands.close()
    print("\nDone! Restart app.py to use the new model.")


if __name__ == "__main__":
    main()
