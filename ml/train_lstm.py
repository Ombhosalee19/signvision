import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR = "dynamic_data"
SEQUENCE_LENGTH = 30
FEATURES_COUNT = 67
MODEL_SAVE_PATH = "dynamic_asl_model.h5"

def augment_data_for_class(X, y, num_copies):
    """
    Multiply the dataset for a single class by adding random Gaussian noise, 
    scaling features, and applying temporal shifts (rolls). Zero-padded frames are preserved.
    """
    X_aug = [X]
    y_aug = [y]
    
    for _ in range(num_copies - 1):
        # 1. Add slight Gaussian noise to simulate hand landmark jitter
        noise = np.random.normal(0, 0.01, X.shape)
        X_noisy = X + noise
        
        # 2. Scale features slightly to simulate varying distances/hand sizes
        scale = np.random.uniform(0.95, 1.05, (X.shape[0], 1, 1))
        X_scaled = X_noisy * scale
        
        # Preserve clean zero-padded frames where no hand was detected
        mask = (X == 0.0).all(axis=2, keepdims=True)
        X_final_sample = np.where(mask, 0.0, X_scaled)
        
        # 3. Apply temporal shift (roll sequence along the time axis by -3 to +3 frames)
        shift = np.random.randint(-3, 4)
        if shift != 0:
            X_final_sample = np.roll(X_final_sample, shift, axis=1)
            # Fill shifted-in boundary frames with zeros to mimic starting later/earlier
            if shift > 0:
                X_final_sample[:, :shift, :] = 0.0
            else:
                X_final_sample[:, shift:, :] = 0.0
                
        X_aug.append(X_final_sample)
        y_aug.append(y)
        
    X_final = np.concatenate(X_aug, axis=0)
    y_final = np.concatenate(y_aug, axis=0)
    return X_final, y_final

def train_model():
    if not os.path.exists(DATA_DIR):
        print(f"Directory {DATA_DIR} not found. Please run collect_dynamic_data.py first.")
        return

    # Load all .npy files in the data directory
    npy_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npy')]
    
    if not npy_files:
        print("No .npy data files found. Please collect data first.")
        return

    print(f"Found {len(npy_files)} data files (actions).")
    
    # Create mapping of actions to integer labels
    actions = sorted([f.replace('.npy', '') for f in npy_files])
    label_map = {label: num for num, label in enumerate(actions)}
    
    print(f"Classes and mappings: {label_map}")

    X_raw, y_raw = [], []

    # Load data and filter out completely zero sequences
    for file in npy_files:
        action_name = file.replace('.npy', '')
        file_path = os.path.join(DATA_DIR, file)
        data = np.load(file_path)
        
        valid_count = 0
        # Append only sequences where the hand was actually detected in at least one frame
        for sequence in data:
            if not np.all(sequence == 0.0):
                X_raw.append(sequence)
                y_raw.append(label_map[action_name])
                valid_count += 1
        print(f"Loaded {valid_count} / {len(data)} valid sequences for '{action_name}'")

    X_raw = np.array(X_raw)
    y_raw = to_categorical(np.array(y_raw), num_classes=len(actions))

    # Apply class balancing via sample-specific augmentation
    X_balanced = []
    y_balanced = []
    
    TARGET_SAMPLES_PER_CLASS = 200
    print(f"\nBalancing dataset to {TARGET_SAMPLES_PER_CLASS} samples per class...")
    
    for label_idx, action_name in enumerate(actions):
        # Extract sequences belonging to this class
        class_indices = np.argmax(y_raw, axis=1) == label_idx
        class_seqs = X_raw[class_indices]
        class_labels = y_raw[class_indices]
        
        n_samples = len(class_seqs)
        if n_samples == 0:
            print(f"WARNING: No valid samples for class '{action_name}'!")
            continue
            
        # Determine how many augmented copies we need per sample
        num_copies_needed = int(np.ceil(TARGET_SAMPLES_PER_CLASS / n_samples))
        
        X_aug_class, y_aug_class = augment_data_for_class(class_seqs, class_labels, num_copies_needed)
        
        # Trim to exactly TARGET_SAMPLES_PER_CLASS
        X_balanced.append(X_aug_class[:TARGET_SAMPLES_PER_CLASS])
        y_balanced.append(y_aug_class[:TARGET_SAMPLES_PER_CLASS])
        
    X = np.concatenate(X_balanced, axis=0)
    y = np.concatenate(y_balanced, axis=0)
    
    print(f"Final shape of X: {X.shape} (balanced)")
    print(f"Final shape of y: {y.shape} (balanced)")

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

    # ── Build Stable LSTM Model ───────────────────────────────────────────────
    model = Sequential()
    
    # LSTM Layers with stable 'tanh' activation
    model.add(LSTM(64, return_sequences=True, activation='tanh', input_shape=(SEQUENCE_LENGTH, FEATURES_COUNT)))
    model.add(Dropout(0.2))
    model.add(LSTM(64, return_sequences=False, activation='tanh'))
    model.add(Dropout(0.2))
    
    # Dense Layers
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(len(actions), activation='softmax'))

    # Compile the model with stable optimizer & learning rate
    optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['categorical_accuracy'])

    print("\n--- Training Model ---")
    model.fit(
        X_train, y_train, 
        epochs=80, 
        batch_size=16, 
        validation_data=(X_test, y_test), 
        verbose=2
    )

    print("\n--- Evaluating Model ---")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Validation Accuracy: {accuracy * 100:.2f}%")

    # Save model
    model.save(MODEL_SAVE_PATH)
    print(f"\nModel saved to {MODEL_SAVE_PATH}")
    
    # Save the label map
    import json
    with open("dynamic_labels.json", "w") as f:
        json.dump(actions, f)
    print("Labels saved to dynamic_labels.json")

if __name__ == "__main__":
    train_model()
