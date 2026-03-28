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
import threading
import numpy as np
import joblib
import requests
from collections import deque
from flask import Flask, Response, jsonify, request, render_template
from flask_cors import CORS
from dotenv import load_dotenv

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
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "ml", "asl_model.pkl")
CONFIDENCE_THRESHOLD = 0.50   # Min confidence to register a gesture
HOLD_FRAMES = 18              # Consecutive frames needed to confirm a letter
BUFFER_SIZE = 12              # Rolling buffer size for smoothing predictions
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ── Shared state ──────────────────────────────────────────────────────────────
state = {
    "current_letter": "",
    "confidence": 0.0,
    "hold_count": 0,
    "hold_candidate": "",
    "sentence": [],       # list of words
    "current_word": [],   # list of letters
    "frame_buffer": deque(maxlen=BUFFER_SIZE),
    "camera_active": False,
    "last_confirmed_time": 0,
    "ai_history": [],     # [{role, content}]
}
state_lock = threading.Lock()

# ── Load KNN model ────────────────────────────────────────────────────────────
knn_model = None
if os.path.exists(MODEL_PATH):
    try:
        knn_model = joblib.load(MODEL_PATH)
        print(f"[SignVision] KNN model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"[SignVision] Model load error: {e}")
else:
    print("[SignVision] WARNING: No model found. Run ml/create_demo_model.py first.")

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


def extract_landmarks(hand_landmarks):
    """Normalise 21 hand landmarks into a 42-element feature vector."""
    pts = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
    base_x, base_y = pts[0]
    pts_norm = [(x - base_x, y - base_y) for x, y in pts]
    max_dist = max(abs(x) + abs(y) for x, y in pts_norm) or 1
    flat = [(x / max_dist, y / max_dist) for x, y in pts_norm]
    return [v for pair in flat for v in pair]


def predict_letter(features):
    """Run KNN prediction and return (label, confidence)."""
    if knn_model is None:
        return "", 0.0
    try:
        feat = np.array(features).reshape(1, -1)
        proba = knn_model.predict_proba(feat)[0]
        idx = np.argmax(proba)
        confidence = float(proba[idx])
        label = knn_model.classes_[idx]
        return label, confidence
    except Exception:
        return "", 0.0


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


def camera_loop():
    """Background thread: capture frames, run gesture detection, update state."""
    global output_frame, camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    with state_lock:
        state["camera_active"] = True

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

            if MP_AVAILABLE and knn_model is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands_detector.process(rgb)

                if results.multi_hand_landmarks:
                    detected_hands = results.multi_hand_landmarks
                    # Use first hand for classification
                    features = extract_landmarks(results.multi_hand_landmarks[0])

                    # Rolling buffer smoothing
                    with state_lock:
                        state["frame_buffer"].append(features)
                        buf = list(state["frame_buffer"])

                    avg_features = np.mean(buf, axis=0)
                    letter, confidence = predict_letter(avg_features)

                    if confidence < CONFIDENCE_THRESHOLD:
                        letter = ""

                    # Hold-to-confirm logic
                    with state_lock:
                        if letter and letter == state["hold_candidate"]:
                            state["hold_count"] += 1
                        else:
                            state["hold_candidate"] = letter
                            state["hold_count"] = 1

                        hold_pct = min(state["hold_count"] / HOLD_FRAMES, 1.0)

                        if state["hold_count"] >= HOLD_FRAMES:
                            now = time.time()
                            # 1 second cooldown between confirmations
                            if now - state["last_confirmed_time"] > 1.0:
                                state["current_letter"] = letter
                                state["confidence"] = confidence
                                state["hold_count"] = 0
                                state["last_confirmed_time"] = now
                        else:
                            state["current_letter"] = letter
                            state["confidence"] = confidence
                else:
                    with state_lock:
                        state["hold_count"] = 0
                        state["hold_candidate"] = ""
                        state["current_letter"] = ""
                        state["confidence"] = 0.0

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


@app.route("/start_camera", methods=["POST"])
def start_camera():
    global camera_thread
    with state_lock:
        if state["camera_active"]:
            return jsonify({"status": "already_running"})

    camera_thread = threading.Thread(target=camera_loop, daemon=True)
    camera_thread.start()
    return jsonify({"status": "started"})


@app.route("/stop_camera", methods=["POST"])
def stop_camera():
    with state_lock:
        state["camera_active"] = False
    return jsonify({"status": "stopped"})


@app.route("/get_prediction")
def get_prediction():
    with state_lock:
        return jsonify({
            "letter": state["current_letter"],
            "confidence": round(state["confidence"], 3),
            "hold_count": state["hold_count"],
            "hold_pct": min(state["hold_count"] / HOLD_FRAMES, 1.0),
        })


@app.route("/update_sentence", methods=["POST"])
def update_sentence():
    """Add confirmed letter OR perform action (SPACE, BACKSPACE, CLEAR)."""
    data = request.get_json(force=True)
    action = data.get("action", "")     # "add", "space", "backspace", "clear"
    letter = data.get("letter", "").upper()

    with state_lock:
        if action == "add" and letter:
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
    print("  Open → http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
