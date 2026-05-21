import streamlit as st
from ultralytics import YOLO
import cv2
import pytesseract
import pandas as pd
import tempfile
import numpy as np
import re
from datetime import datetime
import glob

# ------------------ CONFIG ------------------

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

weights = glob.glob("runs/detect/**/weights/best.pt", recursive=True)
if len(weights) == 0:
    st.error("No trained model found.")
    st.stop()

model = YOLO(weights[-1])

DIST_THRESHOLD = 50
CONF_LOCK = 0.75
MAX_MISSING_FRAMES = 30

# ------------------ UI ------------------

st.set_page_config(page_title="Number Plate Recognition", layout="wide")
st.title("🚗 Number Plate Recognition Dashboard")

st.sidebar.header("⚙️ Settings")

CONF_MIN = st.sidebar.slider(
    "Detection Confidence Threshold",
    0.10, 0.90, 0.50, 0.05
)

st.write(f"Confidence Threshold: **{CONF_MIN:.2f}**")

# ------------------ INPUT OPTIONS ------------------

option = st.radio("Choose Input Type", ["📹 Video", "🖼️ Image"])

uploaded_video = None
uploaded_image = None

if option == "📹 Video":
    uploaded_video = st.file_uploader("Upload Video", type=["mp4", "avi", "mov", "mkv"])
else:
    uploaded_image = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

# ------------------ HELPERS ------------------

def get_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def clean_plate_text(text):
    text = text.upper()
    return re.sub(r'[^A-Z0-9]', '', text)

def preprocess_for_ocr(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh

# ------------------ DETECTION FUNCTION ------------------

def detect(frame):

    results = model(frame)

    detections = []

    for result in results:

        if len(result.boxes) == 0:
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        for i, box in enumerate(boxes):

            conf = float(confs[i])
            if conf < CONF_MIN:
                continue

            x1, y1, x2, y2 = map(int, box)

            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]

            plate_text = ""

            if crop.size > 0:
                processed = preprocess_for_ocr(crop)

                text = pytesseract.image_to_string(
                    processed,
                    config='--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
                ).strip()

                plate_text = clean_plate_text(text)

            detections.append((x1, y1, x2, y2, conf, plate_text))

    return detections

# ------------------ IMAGE MODE ------------------

if uploaded_image is not None:

    file_bytes = np.asarray(bytearray(uploaded_image.read()), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, 1)

    detections = detect(frame)

    for x1, y1, x2, y2, conf, plate in detections:

        label = plate if plate else "Reading..."

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)

# ------------------ VIDEO MODE ------------------

if uploaded_video is not None:

    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())

    cap = cv2.VideoCapture(tfile.name)

    stframe = st.empty()
    progress_bar = st.progress(0)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 1

    frame_count = 0

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        detections = detect(frame)

        for x1, y1, x2, y2, conf, plate in detections:

            label = plate if plate else "Reading..."

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        stframe.image(frame_rgb, use_column_width=True)

        frame_count += 1
        progress_bar.progress(min(frame_count / total_frames, 1.0))

    cap.release()

    st.success("Processing Complete ✅")