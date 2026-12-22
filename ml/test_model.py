"""Quick test: pick a random image from each class, extract v2 features, predict."""
import os, sys, cv2, numpy as np, joblib, json, math

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# Load model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "asl_model.pkl")
model = joblib.load(MODEL_PATH)

import mediapipe as mp
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

DISTANCE_PAIRS = [
    (4, 8), (4, 12), (4, 16), (4, 20), (8, 12),
    (12, 16), (16, 20), (0, 4), (0, 8), (0, 12),
]
ANGLE_TRIPLETS = [
    (0, 2, 4), (0, 5, 8), (0, 9, 12), (0, 13, 16), (0, 17, 20),
    (2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20),
    (4, 0, 8), (8, 0, 12), (12, 0, 16), (16, 0, 20), (4, 0, 20),
]

def compute_angle(p1, p2, p3):
    v1 = (p1[0]-p2[0], p1[1]-p2[1])
    v2 = (p3[0]-p2[0], p3[1]-p2[1])
    dot = v1[0]*v2[0] + v1[1]*v2[1]
    m1 = math.sqrt(v1[0]**2+v1[1]**2) or 1e-8
    m2 = math.sqrt(v2[0]**2+v2[1]**2) or 1e-8
    return math.acos(max(-1, min(1, dot/(m1*m2))))

def compute_distance(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def extract(img_path):
    img = cv2.imread(img_path)
    if img is None: return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    r = hands.process(rgb)
    if not r.multi_hand_landmarks: return None
    pts = [(l.x, l.y) for l in r.multi_hand_landmarks[0].landmark]
    bx, by = pts[0]
    pn = [(x-bx, y-by) for x, y in pts]
    md = max(abs(x)+abs(y) for x, y in pn) or 1
    xy = []
    for x, y in pn:
        xy.extend([x/md, y/md])
    angles = [compute_angle(pts[i], pts[j], pts[k])/math.pi for i,j,k in ANGLE_TRIPLETS]
    dists = [compute_distance(pts[i], pts[j]) for i,j in DISTANCE_PAIRS]
    mx = max(dists) or 1
    dists = [d/mx for d in dists]
    return xy + angles + dists

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "custom_dataset")
correct, total = 0, 0
errors = []

for label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    cdir = os.path.join(DATA_DIR, label)
    imgs = sorted(os.listdir(cdir))
    # Test with images 150-199 (last 50) to test on less-seen data
    test_imgs = imgs[150:200]
    lc, lt = 0, 0
    for fname in test_imgs:
        feat = extract(os.path.join(cdir, fname))
        if feat is None: continue
        pred = model.predict(np.array(feat).reshape(1,-1))[0]
        prob = model.predict_proba(np.array(feat).reshape(1,-1))[0]
        conf = max(prob)
        lt += 1
        if pred == label:
            lc += 1
        else:
            errors.append(f"  {label}/{fname}: predicted {pred} ({conf:.2f})")
    total += lt
    correct += lc
    status = "PASS" if lc == lt else f"FAIL ({lc}/{lt})"
    print(f"  {label}: {status}")

print(f"\nOverall: {correct}/{total} = {correct/total*100:.2f}%")
if errors:
    print(f"\nErrors ({len(errors)}):")
    for e in errors[:10]:
        print(e)

hands.close()
