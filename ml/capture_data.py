import cv2
import os
import mediapipe as mp

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "custom_dataset")
LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
SAMPLES_PER_CLASS = 200

# ── MediaPipe Setup ───────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, 
    min_detection_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils


def capture_dataset():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open the webcam. Please ensure it is connected.")
        return

    os.makedirs(DATA_DIR, exist_ok=True)
    
    print("=" * 60)
    print("  SignVision Custom Dataset Creator")
    print("=" * 60)
    print("Instructions:")
    print(" 1. The window will display a letter (e.g., 'A').")
    print(" 2. Sign that letter in front of the camera.")
    print(" 3. Press SPACE to start capturing 50 frames.")
    print(" 4. Slightly move or rotate your hand during the capture.")
    print(" 5. Press 'Q' or ESC to skip a letter.")
    print("=" * 60)

    for label in LABELS:
        class_dir = os.path.join(DATA_DIR, label)
        os.makedirs(class_dir, exist_ok=True)
        
        # Check if we already have enough images
        existing = len([f for f in os.listdir(class_dir) if f.endswith('.jpg')])
        if existing >= SAMPLES_PER_CLASS:
            print(f"Skipping {label} (Already captured {existing} images)")
            continue
        
        capturing = False
        count = 0
        quit_all = False
        
        print(f"\n-> Ready for letter: {label}")
        
        while count < SAMPLES_PER_CLASS:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break
            
            frame = cv2.flip(frame, 1) # Mirror image
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            
            display_frame = frame.copy()
            
            # Draw hand landmarks if detected
            hand_detected = False
            if result.multi_hand_landmarks:
                hand_detected = True
                for hand_lm in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(display_frame, hand_lm, mp_hands.HAND_CONNECTIONS)
            
            # Draw UI
            cv2.putText(display_frame, f"Letter: {label}", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 0), 2)
            
            if not capturing:
                cv2.putText(display_frame, "Press SPACE to start capturing...", (20, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(display_frame, f"Capturing: {count}/{SAMPLES_PER_CLASS}", (20, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                if hand_detected:
                    # Save the clean frame (without drawings)
                    output_path = os.path.join(class_dir, f"{count}.jpg")
                    cv2.imwrite(output_path, frame)
                    count += 1
                else:
                    cv2.putText(display_frame, "No hand detected!", (20, 130), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow("SignVision Capture", display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                capturing = True
            elif key == ord('q') or key == 27: # Q or ESC
                print(f"Skipped {label}")
                quit_all = True
                break
                
        if quit_all:
            break
            
        if count == SAMPLES_PER_CLASS:
            print(f"[OK] Capture complete for {label}!")
            # Brief pause before switching letters
            cv2.putText(display_frame, "Done!", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("SignVision Capture", display_frame)
            cv2.waitKey(1000)
            
    cap.release()
    cv2.destroyAllWindows()
    print("\nCapture session finished.")
    
    print("\nStarting automatic training process now...")
    import subprocess
    subprocess.run(["python", "ml/train_model_v2.py"])

if __name__ == "__main__":
    capture_dataset()
