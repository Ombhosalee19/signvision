"""
SignVision - Demo Model Creator
Creates a synthetic KNN model so the app works immediately without
the full Kaggle dataset. Replace with train_model.py for production accuracy.
"""

import numpy as np
import joblib
import os
from sklearn.neighbors import KNeighborsClassifier

LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
SAMPLES_PER_CLASS = 80
FEATURES = 42  # 21 landmarks × 2 (x, y)

# Base hand shapes for each letter (simplified landmark patterns)
BASE_SHAPES = {
    "A": [0.5, 0.8, 0.45, 0.6, 0.4, 0.45, 0.4, 0.45, 0.4, 0.45,
          0.4, 0.45, 0.35, 0.6, 0.35, 0.45, 0.35, 0.45, 0.35, 0.45,
          0.3, 0.6, 0.3, 0.45, 0.3, 0.45, 0.3, 0.45, 0.25, 0.6,
          0.25, 0.45, 0.25, 0.45, 0.25, 0.45, 0.5, 0.7, 0.52, 0.6,
          0.51, 0.55],
    "B": [0.5, 0.8, 0.45, 0.6, 0.4, 0.3, 0.4, 0.2, 0.4, 0.1,
          0.4, 0.15, 0.35, 0.3, 0.35, 0.1, 0.35, 0.05, 0.35, 0.0,
          0.3, 0.3, 0.3, 0.1, 0.3, 0.02, 0.3, -0.05, 0.25, 0.3,
          0.25, 0.1, 0.25, 0.05, 0.25, -0.02, 0.5, 0.7, 0.55, 0.6,
          0.52, 0.55],
}

def generate_samples():
    X, y = [], []
    rng = np.random.default_rng(42)

    for i, label in enumerate(LABELS):
        # Create a base shape by offsetting from a canonical hand layout
        base = rng.uniform(0.0, 0.5, FEATURES)
        # Add class offset so different letters have distinguishable shapes
        class_offset = np.zeros(FEATURES)
        class_offset[i % FEATURES] = 0.3
        class_offset[(i * 3) % FEATURES] = 0.2

        for _ in range(SAMPLES_PER_CLASS):
            noise = rng.normal(0, 0.02, FEATURES)
            sample = base + class_offset + noise
            X.append(sample)
            y.append(label)

    return np.array(X), np.array(y)


def main():
    print("Creating demo KNN model...")
    X, y = generate_samples()

    model = KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="distance")
    model.fit(X, y)

    out_path = os.path.join(os.path.dirname(__file__), "asl_model.pkl")
    joblib.dump(model, out_path)
    print(f"Demo model saved → {out_path}")
    print("NOTE: This is a synthetic demo model. Train with real data using train_model.py for production accuracy.")


if __name__ == "__main__":
    main()
