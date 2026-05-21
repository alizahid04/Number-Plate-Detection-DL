import streamlit as st
from ultralytics import YOLO
import cv2
import pytesseract
import numpy as np
import re
import tempfile
from collections import Counter, deque
import pandas as pd
from sort.sort import Sort

# ============================================================
# CONFIGURATION
# ============================================================

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
MODEL_PATH = r"C:\Users\az106\Deep Learning\Dl_Project\best.pt"

model = YOLO(MODEL_PATH)
tracker = Sort()

# ============================================================
# UI
# ============================================================

st.set_page_config(page_title="Number Plate Recognition", layout="wide")
st.title("🚗 Number Plate Recognition (Stable Fixed Version)")
st.write("SORT + OCR + Stabilized Tracking (Fixed Flicker)")

st.sidebar.header("Settings")
CONF_MIN = st.sidebar.slider("Detection Confidence", 0.10, 0.95, 0.50, 0.05)
FRAME_SKIP = st.sidebar.slider("Process Every Nth Frame", 1, 5, 3)
MIN_TEXT_LEN = st.sidebar.slider("Minimum Plate Length", 4, 10, 5)
DISPLAY_SCALE = st.sidebar.slider("Display Scale", 0.3, 1.0, 1.0, 0.1)

# ============================================================
# STATE
# ============================================================

TRACK_MEMORY = {}

# ============================================================
# HELPERS
# ============================================================

def clean_text(text):
    text = text.upper()
    return re.sub(r"[^A-Z0-9]", "", text)


def is_valid_plate(text):
    if not text:
        return False
    if len(text) < MIN_TEXT_LEN:
        return False
    if len(text) > 12:
        return False
    if len(set(text)) < 3:
        return False
    return True


def preprocess_plate(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return [thresh, 255 - thresh]


def ocr_plate(crop):
    if crop is None or crop.size == 0:
        return ""

    candidates = []

    for img in preprocess_plate(crop):
        text = pytesseract.image_to_string(
            img,
            config='--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        )

        text = clean_text(text)

        if is_valid_plate(text):
            candidates.append(text)

    if not candidates:
        return ""

    return Counter(candidates).most_common(1)[0][0]


def smooth_bbox(prev, curr):
    if prev is None:
        return curr

    px1, py1, px2, py2 = prev
    x1, y1, x2, y2 = curr

    return (
        int(0.7 * px1 + 0.3 * x1),
        int(0.7 * py1 + 0.3 * y1),
        int(0.7 * px2 + 0.3 * x2),
        int(0.7 * py2 + 0.3 * y2),
    )

# ============================================================
# SAFE CROP
# ============================================================

def safe_crop(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]

    x1 = max(0, min(int(x1), w - 1))
    x2 = max(0, min(int(x2), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    y2 = max(0, min(int(y2), h - 1))

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2]

# ============================================================
# DETECTION
# ============================================================

def detect_and_read(frame):
    results = model(frame, verbose=False)

    detections = []

    for r in results:
        if r.boxes is None:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()

        for i, box in enumerate(boxes):
            conf = float(confs[i])
            if conf < CONF_MIN:
                continue

            x1, y1, x2, y2 = map(float, box)
            detections.append([x1, y1, x2, y2, conf])

    if len(detections) == 0:
        return []

    tracked = tracker.update(np.array(detections, dtype=np.float32))

    output = []

    for t in tracked:
        x1, y1, x2, y2, track_id = t
        track_id = int(track_id)

        crop = safe_crop(frame, x1, y1, x2, y2)
        text = ocr_plate(crop) if crop is not None else ""

        if track_id not in TRACK_MEMORY:
            TRACK_MEMORY[track_id] = {
                "history": deque(maxlen=10),
                "best_text": "",
                "bbox": None
            }

        memory = TRACK_MEMORY[track_id]

        # ========================================================
        # STABLE UPDATE (FIXED LOGIC)
        # ========================================================
        if text:
            memory["history"].append(text)

        if len(memory["history"]) >= 5:
            best = Counter(memory["history"]).most_common(1)[0][0]
            memory["best_text"] = best

        memory["bbox"] = smooth_bbox(memory["bbox"], (x1, y1, x2, y2))

        output.append({
            "track_id": track_id,
            "bbox": memory["bbox"],
            "text": memory["best_text"]
        })

    return output

# ============================================================
# DRAW
# ============================================================

def draw(frame, detections):
    for det in detections:

        bbox = det["bbox"]
        if not bbox:
            continue

        x1, y1, x2, y2 = map(int, bbox)

        if x2 <= x1 or y2 <= y1:
            continue

        text = det["text"] if det["text"] else "Reading..."

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return frame

# ============================================================
# RESET
# ============================================================

def reset():
    global TRACK_MEMORY, tracker
    TRACK_MEMORY = {}
    tracker = Sort()

# ============================================================
# INPUT
# ============================================================

option = st.radio("Input Type", ["Image", "Video"])

# ---------------- IMAGE ----------------
if option == "Image":
    uploaded = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if uploaded:
        reset()

        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        dets = detect_and_read(frame)
        frame = draw(frame, dets)

        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        st.subheader("Final Plates")

        for k, v in TRACK_MEMORY.items():
            if v["best_text"]:
                st.write(f"Track {k}: {v['best_text']}")

# ---------------- VIDEO ----------------
else:
    uploaded = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

    if uploaded:
        reset()

        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded.read())

        cap = cv2.VideoCapture(tfile.name)

        fps = 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter("output.mp4", fourcc, fps, (w, h))

        frame_placeholder = st.empty()
        frame_no = 0
        last_dets = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_no % FRAME_SKIP == 0:
                last_dets = detect_and_read(frame)

            vis = draw(frame.copy(), last_dets)

            out.write(vis)

            if DISPLAY_SCALE != 1.0:
                vis = cv2.resize(vis, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)

            frame_placeholder.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))

            frame_no += 1

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        # ========================================================
        # FINAL OUTPUT
        # ========================================================

        FINAL = []
        for tid, data in TRACK_MEMORY.items():
            if data["best_text"]:
                FINAL.append([tid, data["best_text"]])

        df = pd.DataFrame(FINAL, columns=["track_id", "plate"])
        df.to_csv("detections.csv", index=False)

        st.subheader("🏁 Final Plates")

        for r in FINAL:
            st.write(f"🚗 Track {r[0]}: {r[1]}")

        st.success("Done ✅ Stable output generated")