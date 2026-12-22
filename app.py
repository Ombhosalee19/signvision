"""
SignVision — AI-Powered ASL Sign Language Translator
Flask Backend — app.py

Full-stack server providing:
  • Live MJPEG webcam feed with MediaPipe hand landmark overlay
  • Real-time KNN gesture classification with confidence scoring
  • Rolling frame buffer + hold-to-confirm logic (anti-jitter)
  • Sentence builder with Space / Backspace / Clear / Autocorrect
  • Word autocomplete suggestions
  • DeepSeek via OpenRouter AI response endpoint
  • Health check endpoint
"""

import os
import cv2
import time
import math
import json
import threading
import numpy as np
import joblib
import requests
from collections import deque
from flask import Flask, Response, jsonify, request, render_template
from flask_cors import CORS
from dotenv import load_dotenv

try:
    try:
        from tensorflow.keras.models import load_model
    except ImportError:
        from keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# ── Optional imports (graceful degradation) ──────────────────────────────────
try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()
app = Flask(__name__)
CORS(app)

# ── Configuration ─────────────────────────────────────────────────────────────
app.config['TEMPLATES_AUTO_RELOAD'] = True
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "ml", "asl_model.pkl")
MODEL_INFO_PATH = os.path.join(os.path.dirname(__file__), "ml", "model_info.json")
CONFIDENCE_THRESHOLD = 0.70   # Min confidence to register a gesture (high = fewer false positives)
HOLD_FRAMES = 20              # Consecutive frames needed to confirm a letter
BUFFER_SIZE = 12              # Rolling buffer size for majority-vote smoothing
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CONFIRM_COOLDOWN = 1.5        # Seconds between confirmed letters (prevents rapid-fire)

# ── Detect model version ──────────────────────────────────────────────────────
MODEL_VERSION = 1
if os.path.exists(MODEL_INFO_PATH):
    try:
        with open(MODEL_INFO_PATH) as f:
            _info = json.load(f)
        MODEL_VERSION = _info.get("version", 1)
        print(f"[SignVision] Model v{MODEL_VERSION} detected — {_info.get('model_name', 'KNN')} @ {_info.get('test_accuracy', '?'):.1f}% accuracy")
    except Exception:
        pass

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

# ── Shared state ──────────────────────────────────────────────────────────────
state = {
    "current_letter": "",
    "confidence": 0.0,
    "hold_count": 0,
    "hold_candidate": "",
    "sentence": [],       # list of words
    "current_word": [],   # list of letters
    "frame_buffer": deque(maxlen=BUFFER_SIZE),  # stores (letter, confidence) tuples for majority voting
    "sequence_buffer": deque(maxlen=30),        # stores 30 frames for LSTM dynamic prediction
    "camera_active": False,
    "last_confirmed_time": 0,
    "ai_history": [],     # [{role, content}]
    "confirmed_letter": "",  # last letter that passed hold-to-confirm
    "confirmed_confidence": 0.0,
}
state_lock = threading.Lock()

# ── Load Models ────────────────────────────────────────────────────────────
knn_model = None
lstm_model = None
dynamic_labels = []

# Try loading dynamic LSTM model first
DYNAMIC_MODEL_PATH = os.path.join(os.path.dirname(__file__), "dynamic_asl_model.h5")
DYNAMIC_LABELS_PATH = os.path.join(os.path.dirname(__file__), "dynamic_labels.json")

if TF_AVAILABLE and os.path.exists(DYNAMIC_MODEL_PATH) and os.path.exists(DYNAMIC_LABELS_PATH):
    try:
        lstm_model = load_model(DYNAMIC_MODEL_PATH)
        with open(DYNAMIC_LABELS_PATH, "r") as f:
            dynamic_labels = json.load(f)
        print(f"[SignVision] Dynamic LSTM model loaded! Classes: {dynamic_labels}")
    except Exception as e:
        print(f"[SignVision] LSTM load error: {e}")

# Fallback to static KNN model
if os.path.exists(MODEL_PATH):
    try:
        knn_model = joblib.load(MODEL_PATH)
        print(f"[SignVision] Static KNN model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"[SignVision] KNN load error: {e}")
else:
    print("[SignVision] WARNING: No static KNN model found. Run ml/create_demo_model.py if needed.")

# ── MediaPipe setup ───────────────────────────────────────────────────────────
if MP_AVAILABLE:
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    hands_detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )
else:
    print("[SignVision] MediaPipe not available. Install it for gesture detection.")

# ── Camera capture thread ─────────────────────────────────────────────────────
camera = None
camera_lock = threading.Lock()
output_frame = None
output_lock = threading.Lock()


def _compute_angle(p1, p2, p3):
    """Angle at p2 formed by p1-p2-p3 in radians."""
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])
    dot = v1[0]*v2[0] + v1[1]*v2[1]
    mag1 = math.sqrt(v1[0]**2 + v1[1]**2) or 1e-8
    mag2 = math.sqrt(v2[0]**2 + v2[1]**2) or 1e-8
    cos_angle = max(-1, min(1, dot / (mag1 * mag2)))
    return math.acos(cos_angle)


def _compute_distance(p1, p2):
    """Euclidean distance between two 2D points."""
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)


def extract_landmarks(hand_landmarks, flip_x=False):
    """Extract feature vector from hand landmarks.
    v1: 42-element XY coordinates
    v2: 67-element XY + angles + distances (matches train_model_v2)
    """
    pts = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
    
    if flip_x:
        # Mirror X around the wrist (pts[0])
        wrist_x = pts[0][0]
        pts = [(wrist_x - (x - wrist_x), y) for x, y in pts]

    base_x, base_y = pts[0]
    pts_norm = [(x - base_x, y - base_y) for x, y in pts]
    max_dist = max(abs(x) + abs(y) for x, y in pts_norm) or 1

    # Part 1: Normalised XY coordinates (42 features)
    xy_flat = []
    for x, y in pts_norm:
        xy_flat.extend([x / max_dist, y / max_dist])

    if MODEL_VERSION < 2:
        return xy_flat

    # Part 2: Angles (15 features)
    angles = []
    for i, j, k in ANGLE_TRIPLETS:
        angle = _compute_angle(pts[i], pts[j], pts[k])
        angles.append(angle / math.pi)

    # Part 3: Distances (10 features)
    distances = []
    for i, j in DISTANCE_PAIRS:
        d = _compute_distance(pts[i], pts[j])
        distances.append(d)
    max_d = max(distances) or 1
    distances = [d / max_d for d in distances]

    return xy_flat + angles + distances


def predict_letter(features):
    """Run model prediction and return (label, confidence).
    Uses raw probability without artificial boosting for honest accuracy."""
    if knn_model is None:
        return "", 0.0
    try:
        feat = np.array(features).reshape(1, -1)
        proba = knn_model.predict_proba(feat)[0]
        sorted_idx = np.argsort(proba)[::-1]
        top1_conf = float(proba[sorted_idx[0]])
        top2_conf = float(proba[sorted_idx[1]]) if len(sorted_idx) > 1 else 0.0
        label = knn_model.classes_[sorted_idx[0]]

        # Penalise ambiguous predictions where top-2 are close
        gap = top1_conf - top2_conf
        if gap < 0.15:
            # Too close — reduce confidence to reflect ambiguity
            top1_conf *= 0.85

        return label, top1_conf
    except Exception:
        return "", 0.0


def majority_vote(buffer):
    """Majority voting over recent (letter, confidence) predictions.
    Returns the most frequent letter and its average confidence."""
    if not buffer:
        return "", 0.0
    from collections import Counter
    letters = [item[0] for item in buffer if item[0]]
    if not letters:
        return "", 0.0
    counter = Counter(letters)
    best_letter, count = counter.most_common(1)[0]
    # Only accept if the letter appears in at least 60% of recent frames
    vote_ratio = count / len(buffer)
    if vote_ratio < 0.6:
        return "", 0.0
    # Average confidence for that letter
    confs = [item[1] for item in buffer if item[0] == best_letter]
    avg_conf = sum(confs) / len(confs)
    return best_letter, avg_conf


def draw_overlay(frame, hand_landmarks_list, letter, confidence, hold_pct):
    """Draw landmarks, bounding box, letter label and confidence on frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    for hand_lm in hand_landmarks_list:
        # Draw connections
        mp_draw.draw_landmarks(
            frame,
            hand_lm,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style(),
        )
        # Bounding box
        xs = [lm.x * w for lm in hand_lm.landmark]
        ys = [lm.y * h for lm in hand_lm.landmark]
        x1, y1 = int(min(xs)) - 12, int(min(ys)) - 12
        x2, y2 = int(max(xs)) + 12, int(max(ys)) + 12
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (139, 92, 246), 2)

    if letter:
        # Background pill for letter
        cv2.rectangle(overlay, (10, 10), (220, 80), (17, 17, 30), -1)
        cv2.rectangle(overlay, (10, 10), (220, 80), (139, 92, 246), 2)
        cv2.putText(overlay, letter, (24, 68), cv2.FONT_HERSHEY_DUPLEX, 2.2, (200, 150, 255), 3)
        # Confidence bar
        bar_w = int(200 * confidence)
        cv2.rectangle(overlay, (10, 86), (210, 100), (30, 30, 50), -1)
        bar_col = (34, 197, 94) if confidence > 0.75 else (234, 179, 8) if confidence > 0.55 else (239, 68, 68)
        cv2.rectangle(overlay, (10, 86), (10 + bar_w, 100), bar_col, -1)
        cv2.putText(overlay, f"{int(confidence*100)}%", (216, 98),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 200), 1)
        # Hold progress arc (simple progress bar)
        if hold_pct > 0:
            arc_w = int(200 * hold_pct)
            cv2.rectangle(overlay, (10, 104), (10 + arc_w, 114), (99, 202, 255), -1)

    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    return frame


def camera_loop(ready_event=None):
    """Background thread: capture frames, run gesture detection, update state."""
    global output_frame, camera
    # Try DirectShow first on Windows as it's often more reliable
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0) # Fallback
        
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        with state_lock:
            state["camera_active"] = False
        if ready_event:
            ready_event.set()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    with state_lock:
        state["camera_active"] = True
    
    if ready_event:
        ready_event.set()

    try:
        while True:
            with state_lock:
                if not state["camera_active"]:
                    break

            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)

            letter, confidence = "", 0.0
            hold_pct = 0.0
            detected_hands = []

            if MP_AVAILABLE:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands_detector.process(rgb)

                if results.multi_hand_landmarks and results.multi_handedness:
                    detected_hands = results.multi_hand_landmarks
                    # Get handedness of the first hand
                    hand_label = results.multi_handedness[0].classification[0].label
                    hand_score = results.multi_handedness[0].classification[0].score

                    # After cv2.flip(frame, 1), MediaPipe labels are mirrored:
                    #   Real right hand → reported as "Left"
                    #   Real left hand  → reported as "Right"
                    is_real_left_hand = (hand_label == "Right")

                    # Flip if it's the physical left hand, so it looks like a right hand to the models
                    should_flip = is_real_left_hand
                    features = extract_landmarks(results.multi_hand_landmarks[0], flip_x=should_flip)

                    # Update sequence buffer for dynamic gestures
                    with state_lock:
                        state["sequence_buffer"].append(features)
                        if len(state["sequence_buffer"]) > 30:
                            state["sequence_buffer"].pop(0)
                        seq_len = len(state["sequence_buffer"])

                    hold_pct = min(seq_len / 30, 1.0)
                    letter, confidence = "", 0.0
                    is_dynamic_detected = False

                    # 1. Left Hand (Physical) -> ONLY Static Letters (KNN)
                    if is_real_left_hand:
                        if knn_model is not None:
                            # Reset dynamic state if we are typing letters
                            with state_lock:
                                state["frame_buffer"].clear() if not state["frame_buffer"] else None

                            raw_letter, raw_confidence = predict_letter(features)
                            
                            # Print static prediction for debugging
                            if raw_letter:
                                print(f"[DEBUG KNN] Left Hand (Physical) | Predicted: {raw_letter} | Conf: {raw_confidence:.3f}")

                            if raw_confidence < CONFIDENCE_THRESHOLD:
                                raw_letter = ""
                                raw_confidence = 0.0

                            with state_lock:
                                state["frame_buffer"].append((raw_letter, raw_confidence))
                                buf = list(state["frame_buffer"])

                            letter, confidence = majority_vote(buf)

                            with state_lock:
                                if letter and letter == state["hold_candidate"]:
                                    state["hold_count"] += 1
                                else:
                                    state["hold_candidate"] = letter
                                    state["hold_count"] = 1 if letter else 0

                                hold_pct = min(state["hold_count"] / HOLD_FRAMES, 1.0)
                                state["current_letter"] = letter
                                state["confidence"] = confidence

                                if state["hold_count"] >= HOLD_FRAMES:
                                    now = time.time()
                                    if now - state["last_confirmed_time"] > CONFIRM_COOLDOWN:
                                        state["confirmed_letter"] = letter
                                        state["confirmed_confidence"] = confidence
                                        state["hold_count"] = 0
                                        state["last_confirmed_time"] = now
                                        state["frame_buffer"].clear()
                        else:
                            with state_lock:
                                state["hold_count"] = 0
                                state["hold_candidate"] = ""
                                state["current_letter"] = ""
                                state["confidence"] = 0.0

                    # 2. Right Hand (Physical) -> ONLY Dynamic Gestures (LSTM)
                    else:
                        if lstm_model is not None and seq_len == 30:
                            # Count non-zero frames to ensure continuous hand presence
                            non_zero_count = sum(1 for f in state["sequence_buffer"] if any(val != 0.0 for val in f))
                            
                            if non_zero_count >= 18:
                                with state_lock:
                                    sequence_data = np.array(state["sequence_buffer"]).reshape(1, 30, len(features))
                                
                                predictions = lstm_model.predict(sequence_data, verbose=0)[0]
                                word_index = np.argmax(predictions)
                                lstm_conf = float(predictions[word_index])
                                pred_label = dynamic_labels[word_index]
                                
                                # Print prediction for console debugging
                                print(f"[DEBUG LSTM] Right Hand (Physical) | Predicted: {pred_label} | Conf: {lstm_conf:.3f} | Non-zero: {non_zero_count}/30")
                                print(f"[DEBUG LSTM] Probas: {dict(zip(dynamic_labels, np.round(predictions, 3)))}")
                                
                                # Use threshold of 0.50 for dynamic signs to filter false positives
                                if lstm_conf > 0.50:
                                    is_dynamic_detected = True
                                    letter = pred_label
                                    
                                    # Intercept and map dynamic signs
                                    if letter in ["NWAIT", "WAIT"]:
                                        letter = "WAIT"
                                    elif letter in ["HELP", "OK"]:
                                        letter = "OK"
                                    elif letter in ["WALK", "NO"]:
                                        letter = "NO"
                                    
                                    confidence = lstm_conf
                                    with state_lock:
                                        state["current_letter"] = letter
                                        state["confidence"] = confidence
                                        state["hold_count"] = 0
                                        state["hold_candidate"] = ""
                                        state["frame_buffer"].clear()
                                        
                                        now = time.time()
                                        if now - state["last_confirmed_time"] > CONFIRM_COOLDOWN:
                                            # Treat full word detection as an instant confirmation
                                            state["confirmed_letter"] = letter
                                            state["confirmed_confidence"] = confidence
                                            state["last_confirmed_time"] = now
                                            state["sequence_buffer"].clear() # clear to avoid rapid firing
                                
                                if not is_dynamic_detected:
                                    with state_lock:
                                        state["hold_count"] = 0
                                        state["hold_candidate"] = ""
                                        state["current_letter"] = ""
                                        state["confidence"] = 0.0
                            else:
                                with state_lock:
                                    state["hold_count"] = 0
                                    state["hold_candidate"] = ""
                                    state["current_letter"] = ""
                                    state["confidence"] = 0.0
                        else:
                            with state_lock:
                                state["hold_count"] = 0
                                state["hold_candidate"] = ""
                                state["current_letter"] = ""
                                state["confidence"] = 0.0
                else:
                    with state_lock:
                        state["hold_count"] = 0
                        state["hold_candidate"] = ""
                        state["current_letter"] = ""
                        state["confidence"] = 0.0
                        # We don't clear sequence_buffer here so users can briefly drop their hand during dynamic signs
                        state["current_letter"] = ""
                        state["confidence"] = 0.0
                        if lstm_model is not None:
                            state["sequence_buffer"].append([0.0] * 67)
                            if len(state["sequence_buffer"]) > 30:
                                state["sequence_buffer"].pop(0)

            # Draw overlay on frame
            if MP_AVAILABLE:
                frame = draw_overlay(frame, detected_hands, letter, confidence, hold_pct)

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with output_lock:
                output_frame = buf.tobytes()

    finally:
        cap.release()
        with state_lock:
            state["camera_active"] = False


camera_thread = None


# ─────────────────────────────────────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    with state_lock:
        active = state["camera_active"]
    return jsonify({
        "status": "ok",
        "model_loaded": knn_model is not None,
        "mediapipe": MP_AVAILABLE,
        "textblob": TEXTBLOB_AVAILABLE,
        "camera_active": active,
    })


def generate_frames():
    """MJPEG generator."""
    while True:
        with output_lock:
            frame = output_frame
        if frame:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.04)


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


camera_ready_event = threading.Event()

@app.route("/start_camera", methods=["POST"])
def start_camera():
    global camera_thread
    with state_lock:
        if state["camera_active"]:
            return jsonify({"status": "already_running"})

    camera_ready_event.clear()
    camera_thread = threading.Thread(target=camera_loop, args=(camera_ready_event,), daemon=True)
    camera_thread.start()
    
    # Wait for the camera loop to signal success or failure
    if camera_ready_event.wait(timeout=5.0):
        with state_lock:
            if state["camera_active"]:
                return jsonify({"status": "started"})
            else:
                return jsonify({"status": "error", "message": "Failed to open camera hardware"})
    else:
        return jsonify({"status": "error", "message": "Camera initialization timed out"})

@app.route("/stop_camera", methods=["POST"])
def stop_camera():
    with state_lock:
        state["camera_active"] = False
    return jsonify({"status": "stopped"})


@app.route("/get_prediction")
def get_prediction():
    with state_lock:
        confirmed = state.get("confirmed_letter", "")
        confirmed_conf = state.get("confirmed_confidence", 0.0)
        # Clear the confirmed letter after frontend reads it (one-shot)
        if confirmed:
            state["confirmed_letter"] = ""
            state["confirmed_confidence"] = 0.0
        return jsonify({
            "letter": state["current_letter"],
            "confidence": round(state["confidence"], 3),
            "hold_count": state["hold_count"],
            "hold_pct": min(state["hold_count"] / HOLD_FRAMES, 1.0),
            "confirmed_letter": confirmed,
            "confirmed_confidence": round(confirmed_conf, 3),
        })


@app.route("/update_sentence", methods=["POST"])
def update_sentence():
    """Add confirmed letter OR perform action (SPACE, BACKSPACE, CLEAR)."""
    data = request.get_json(force=True)
    action = data.get("action", "")     # "add", "space", "backspace", "clear"
    letter = data.get("letter", "").upper()

    with state_lock:
        if action == "add" and letter:
            if len(letter) > 1: # Dynamic gesture word (e.g. OK, NO, WAIT)
                if state["current_word"]:
                    state["sentence"].append("".join(state["current_word"]))
                    state["current_word"] = []
                state["sentence"].append(letter)
            else: # Normal letter
                state["current_word"].append(letter)
        elif action == "space":
            if state["current_word"]:
                state["sentence"].append("".join(state["current_word"]))
                state["current_word"] = []
        elif action == "backspace":
            if state["current_word"]:
                state["current_word"].pop()
            elif state["sentence"]:
                last = list(state["sentence"].pop())
                state["current_word"] = last
        elif action == "clear":
            state["sentence"] = []
            state["current_word"] = []
        elif action == "delete_word":
            if state["sentence"]:
                state["sentence"].pop()

        word = "".join(state["current_word"])
        sentence = " ".join(state["sentence"]) + (" " + word if word else "")
        sentence = sentence.strip()

    return jsonify({"sentence": sentence, "word": word, "words": state["sentence"]})


@app.route("/get_sentence")
def get_sentence():
    with state_lock:
        word = "".join(state["current_word"])
        sentence = " ".join(state["sentence"]) + (" " + word if word else "")
    return jsonify({"sentence": sentence.strip()})


@app.route("/autocorrect", methods=["POST"])
def autocorrect():
    """TextBlob autocorrection on the current sentence."""
    data = request.get_json(force=True)
    text = data.get("text", "")

    if not TEXTBLOB_AVAILABLE or not text.strip():
        return jsonify({"corrected": text})

    try:
        blob = TextBlob(text.lower())
        corrected = str(blob.correct()).upper()
        # Rebuild state from corrected
        words = corrected.split()
        with state_lock:
            state["sentence"] = words[:-1] if words else []
            state["current_word"] = list(words[-1]) if words else []
        return jsonify({"corrected": corrected})
    except Exception as e:
        return jsonify({"corrected": text, "error": str(e)})


@app.route("/suggestions", methods=["POST"])
def suggestions():
    """Word autocomplete suggestions based on partial word."""
    data = request.get_json(force=True)
    partial = data.get("partial", "").upper()

    COMMON_WORDS = [
        "HELLO", "HI", "HOW", "HELP", "THANK", "THANKS", "PLEASE", "SORRY",
        "YES", "NO", "OKAY", "GOOD", "BAD", "WHAT", "WHERE", "WHEN", "WHO",
        "NAME", "LOVE", "NEED", "WANT", "HAVE", "ARE", "YOU", "YOUR",
        "MY", "I", "WE", "THEY", "IS", "CAN", "WILL", "THE", "AND", "FOR",
        "WORK", "SCHOOL", "HOME", "FOOD", "WATER", "HELP", "CALL", "MEET",
        "UNDERSTAND", "WAIT", "TIME", "DAY", "NIGHT", "MORNING", "FRIEND",
        "FAMILY", "DOCTOR", "PAIN", "SICK", "HAPPY", "SAD", "FINE", "GREAT",
    ]

    if not partial:
        return jsonify({"suggestions": []})

    matches = [w for w in COMMON_WORDS if w.startswith(partial)][:5]
    return jsonify({"suggestions": matches})


@app.route("/ai_response", methods=["POST"])
def ai_response():
    """Send sentence to DeepSeek via OpenRouter and return AI reply."""
    data = request.get_json(force=True)
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"error": "No message provided"}), 400

    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == "your_openrouter_api_key_here":
        # Friendly demo response when no key is configured
        demo = (
            f"[Demo Mode] I received your signed message: \"{message}\". "
            "To enable real AI responses, add your OpenRouter API key to the .env file. "
            "Get a free key at openrouter.ai"
        )
        with state_lock:
            state["ai_history"].append({"role": "user", "content": message})
            state["ai_history"].append({"role": "assistant", "content": demo})
        return jsonify({"response": demo})

    with state_lock:
        history = list(state["ai_history"][-8:])  # Last 4 exchanges

    system_prompt = (
        "You are SignVision AI — a friendly, helpful assistant specialising in supporting "
        "Deaf and hard-of-hearing users. The user communicates with you via ASL (American Sign Language) "
        "translated to text. Provide clear, concise, empathetic responses. "
        "Never mention that you are an AI language model; just be helpful and natural."
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": message})

    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:5000",
                "X-Title": "SignVision",
            },
            json={
                "model": "deepseek/deepseek-chat",
                "messages": messages,
                "max_tokens": 300,
                "temperature": 0.7,
            },
            timeout=30,
        )
        resp.raise_for_status()
        result = resp.json()
        reply = result["choices"][0]["message"]["content"].strip()

        with state_lock:
            state["ai_history"].append({"role": "user", "content": message})
            state["ai_history"].append({"role": "assistant", "content": reply})

        return jsonify({"response": reply})
    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"API request failed: {str(e)}"}), 502
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/clear_history", methods=["POST"])
def clear_history():
    with state_lock:
        state["ai_history"] = []
    return jsonify({"status": "cleared"})


import re as _re
import base64 as _base64

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


def _fetch_image_as_data_uri(image_url: str, referer: str = "https://en.wikipedia.org/") -> str:
    """Fetch a remote image and return it as a base64 data URI.
    This bypasses any browser CORS / hotlink restrictions.
    Returns empty string on failure.
    """
    try:
        resp = requests.get(
            image_url,
            timeout=8,
            headers={
                "User-Agent": _BROWSER_UA,
                "Referer": referer,
                "Accept": "image/webp,image/apng,image/*,*/*;q=0.8",
            },
            stream=False,
        )
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "image/jpeg").split(";")[0]
        b64 = _base64.b64encode(resp.content).decode("utf-8")
        return f"data:{content_type};base64,{b64}"
    except Exception as exc:
        print(f"[image_fetch] Failed: {exc}")
        return ""


@app.route("/image_search", methods=["POST"])
def image_search():
    """Search for an image by keyword and return it as a base64 data URI (CORS-safe)."""
    data = request.get_json(force=True)
    keyword = data.get("keyword", "").strip().lower()

    if not keyword:
        return jsonify({"error": "No keyword provided"}), 400

    # Map ASL verbs/abstract concepts to concrete nouns/actions for better image search
    ASL_WIKI_MAP = {
        "run": "Running",
        "sit": "Sitting",
        "seat": "Chair",
        "wait": "Waiting",
        "come": "Walking",
        "walk": "Walking",
        "eat": "Eating",
        "drink": "Drinking",
        "sleep": "Sleep",
        "read": "Reading",
        "write": "Writing",
        "stand": "Standing",
        "hello": "Greeting",
        "goodbye": "Greeting",
        "yes": "Thumbs_up",
        "no": "Thumbs_down",
        "ok": "OK gesture",
        "please": "Pleading",
        "sorry": "Apology",
        "love": "Heart",
        "happy": "Happiness",
        "sad": "Sadness",
        "angry": "Anger",
        "help": "First aid",
        "play": "Playing",
        "work": "Employment",
        "stop": "Stop sign",
        "go": "Traffic light",
    }
    
    search_term = ASL_WIKI_MAP.get(keyword, keyword)

    # ── Strategy 1: Wikipedia Search API (Semantic article match) ───────────
    try:
        wiki_url = (
            f"https://en.wikipedia.org/w/api.php?action=query&generator=search"
            f"&gsrsearch={requests.utils.quote(search_term)}&gsrlimit=1"
            f"&prop=pageimages&pithumbsize=640&format=json"
        )
        wiki_resp = requests.get(wiki_url, timeout=5, headers={"User-Agent": "SignVision-App/1.0"})
        if wiki_resp.status_code == 200:
            pages = wiki_resp.json().get("query", {}).get("pages", {})
            if pages:
                page = list(pages.values())[0]
                thumb_url = page.get("thumbnail", {}).get("source", "")
                page_title = page.get("title", search_term)
                if thumb_url:
                    data_uri = _fetch_image_as_data_uri(thumb_url, "https://en.wikipedia.org/")
                    if data_uri:
                        return jsonify({
                            "keyword": keyword,
                            "image_url": data_uri,
                            "attribution": f"Wikipedia: {page_title}",
                        })
    except Exception as exc:
        print(f"[image_search] Wikipedia search failed: {exc}")

    # ── Strategy 2: Openverse (WordPress open media) ──────────────────────────
    try:
        ov_url = (
            "https://api.openverse.org/v1/images/"
            f"?q={requests.utils.quote(search_term)}&page_size=3"
        )
        ov_resp = requests.get(ov_url, timeout=5, headers={"User-Agent": "SignVision-App/1.0"})
        if ov_resp.status_code == 200:
            results = ov_resp.json().get("results", [])
            for item in results:
                raw_url = item.get("url", "")
                if raw_url:
                    data_uri = _fetch_image_as_data_uri(raw_url)
                    if data_uri:
                        return jsonify({
                            "keyword": keyword,
                            "image_url": data_uri,
                            "attribution": "Openverse (CC Licensed)",
                        })
    except Exception as exc:
        print(f"[image_search] Openverse failed: {exc}")

    # ── Fallback: styled text placeholder ─────────────────────
    placeholder = (
        f"https://placehold.co/400x300/1f1f24/c0c1ff?font=montserrat"
        f"&text={requests.utils.quote(keyword.upper())}"
    )
    data_uri = _fetch_image_as_data_uri(placeholder)
    return jsonify({
        "keyword": keyword,
        "image_url": data_uri or placeholder,
        "attribution": "No photo found",
    })



@app.route("/custom_gesture_image/<letter>")
def custom_gesture_image(letter):
    """Serve a custom captured gesture image for a letter (e.g. T, Y)."""
    letter = letter.upper()
    class_dir = os.path.join(os.path.dirname(__file__), "ml", "data", "custom_dataset", letter)
    if os.path.exists(class_dir):
        files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        if files:
            from flask import send_from_directory
            files.sort()
            return send_from_directory(class_dir, files[0])
    return "Not Found", 404


@app.route("/custom_gestures_list")
def custom_gestures_list():
    """Return a list of letters that have custom gesture data captured."""
    base_dir = os.path.join(os.path.dirname(__file__), "ml", "data", "custom_dataset")
    customs = []
    if os.path.exists(base_dir):
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            class_dir = os.path.join(base_dir, letter)
            if os.path.exists(class_dir):
                files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                if files:
                    customs.append(letter)
    return jsonify({"customs": customs})



# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  SignVision — AI-Powered ASL Sign Language Translator")
    print("=" * 60)
    print(f"  Model loaded  : {knn_model is not None}")
    print(f"  MediaPipe     : {MP_AVAILABLE}")
    print(f"  TextBlob      : {TEXTBLOB_AVAILABLE}")
    print(f"  API key set   : {bool(OPENROUTER_API_KEY and OPENROUTER_API_KEY != 'your_openrouter_api_key_here')}")
    print()
    print("  Open -> http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
