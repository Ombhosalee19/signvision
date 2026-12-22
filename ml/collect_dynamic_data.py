import os
import cv2
import time
import math
import numpy as np
import mediapipe as mp

# ── Configuration ─────────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 30    # Number of frames per action
SAVE_DIR = "dynamic_data"
MODEL_VERSION = 2       # Ensure we use 67 features (XY + Angles + Distances)

# Ensure data directory exists
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# ── Finger landmark indices for enhanced features ─────────────────────────────
DISTANCE_PAIRS = [
    (4, 8), (4, 12), (4, 16), (4, 20), (8, 12),
    (12, 16), (16, 20), (0, 4), (0, 8), (0, 12),
]
ANGLE_TRIPLETS = [
    (0, 2, 4), (0, 5, 8), (0, 9, 12), (0, 13, 16), (0, 17, 20),
    (2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20),
    (4, 0, 8), (8, 0, 12), (12, 0, 16), (16, 0, 20), (4, 0, 20),
]

def _compute_angle(p1, p2, p3):
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])
    dot = v1[0]*v2[0] + v1[1]*v2[1]
    mag1 = math.sqrt(v1[0]**2 + v1[1]**2) or 1e-8
    mag2 = math.sqrt(v2[0]**2 + v2[1]**2) or 1e-8
    cos_angle = max(-1, min(1, dot / (mag1 * mag2)))
    return math.acos(cos_angle)

def _compute_distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def extract_landmarks(hand_landmarks, flip_x=False):
    """Extract feature vector from hand landmarks (67 features)."""
    pts = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
    
    if flip_x:
        wrist_x = pts[0][0]
        pts = [(wrist_x - (x - wrist_x), y) for x, y in pts]

    base_x, base_y = pts[0]
    pts_norm = [(x - base_x, y - base_y) for x, y in pts]
    max_dist = max(abs(x) + abs(y) for x, y in pts_norm) or 1

    xy_flat = []
    for x, y in pts_norm:
        xy_flat.extend([x / max_dist, y / max_dist])

    angles = []
    for i, j, k in ANGLE_TRIPLETS:
        angle = _compute_angle(pts[i], pts[j], pts[k])
        angles.append(angle / math.pi)

    distances = []
    for i, j in DISTANCE_PAIRS:
        d = _compute_distance(pts[i], pts[j])
        distances.append(d)
    max_d = max(distances) or 1
    distances = [d / max_d for d in distances]

    return xy_flat + angles + distances

# ── MediaPipe Setup ───────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# ── Main Collection Loop ──────────────────────────────────────────────────────
def collect_data():
    import sys
    if len(sys.argv) > 1:
        action_name = sys.argv[1].upper().strip()
        try:
            num_sequences = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        except ValueError:
            num_sequences = 10
    else:
        action_name = input("Enter the word you want to record (e.g., WAIT, HELP, HELLO): ").upper().strip()
        if not action_name:
            print("Invalid word. Exiting.")
            return

        try:
            num_sequences = int(input(f"How many times will you perform '{action_name}'? (Recommended: 10): "))
        except ValueError:
            num_sequences = 10

    print("[SignVision] Initializing webcam...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[SignVision] DirectShow failed to open, trying fallback...")
        cap = cv2.VideoCapture(0)
        
    if not cap.isOpened():
        print("❌ Error: Could not open webcam. Make sure no other program is using it.")
        return
    
    # Try loading existing data to append
    save_path = os.path.join(SAVE_DIR, f"{action_name}.npy")
    existing_data = []
    if os.path.exists(save_path):
        existing_data = list(np.load(save_path))
        print(f"Found existing data with {len(existing_data)} sequences. Appending to it.")

    print(f"\n--- Get Ready! We will record {num_sequences} sequences of 30 frames each. ---")
    time.sleep(2)

    sequences = []
    
    for sequence_num in range(num_sequences):
        frame_window = []
        print(f"\n[Recording {sequence_num + 1}/{num_sequences}] - Get ready...")
        
        # Give a short break between recordings to reset your hands
        i = 0
        fail_count = 0
        while i < 10:
            ret, frame = cap.read()
            if not ret or frame is None:
                fail_count += 1
                if fail_count > 100:
                    print("❌ Error: Failed to retrieve frames from webcam. Exiting.")
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                time.sleep(0.05)
                continue
            fail_count = 0
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Get Ready for '{action_name}'...", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow("Data Collection", frame)
            cv2.waitKey(10)
            i += 1
            
        print("RECORDING NOW! Do the sign!")
        
        frame_count = 0
        fail_count = 0
        while frame_count < SEQUENCE_LENGTH:
            ret, frame = cap.read()
            if not ret or frame is None:
                fail_count += 1
                if fail_count > 100:
                    print("❌ Error: Failed to retrieve frames from webcam during recording. Exiting.")
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                time.sleep(0.05)
                continue
            fail_count = 0
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands_detector.process(rgb)
            
            # Draw and collect
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Extract features (67 elements)
                features = extract_landmarks(hand_landmarks)
                frame_window.append(features)
                frame_count += 1
                
                # Visual feedback
                cv2.putText(frame, f"Recording: {frame_count}/{SEQUENCE_LENGTH}", (20, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                # If no hands, pad with zeros so the model knows hands disappeared
                frame_window.append([0.0] * 67)
                frame_count += 1
                cv2.putText(frame, f"No Hands! {frame_count}/{SEQUENCE_LENGTH}", (20, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
            cv2.imshow("Data Collection", frame)
            if cv2.waitKey(10) & 0xFF == ord('q'):
                print("Exited manually.")
                cap.release()
                cv2.destroyAllWindows()
                return

        # Add this 30-frame sequence to our total collection
        sequences.append(frame_window)
        print(f"-> Saved sequence {sequence_num + 1}!")

    cap.release()
    cv2.destroyAllWindows()

    # Save to disk
    all_data = existing_data + sequences
    np_data = np.array(all_data)
    np.save(save_path, np_data)
    print(f"\n[SUCCESS] Successfully saved! Total sequences for '{action_name}': {len(all_data)}")
    print(f"Data saved to {save_path} with shape: {np_data.shape}")

if __name__ == "__main__":
    collect_data()
