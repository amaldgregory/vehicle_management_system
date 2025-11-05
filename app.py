# app.py
import os
import re
import uuid
import sqlite3
from datetime import datetime
from pathlib import Path
from flask import Flask, request, render_template, redirect, url_for, send_from_directory, flash
import cv2
import numpy as np
from ultralytics import YOLO
import easyocr

# CONFIG
UPLOAD_FOLDER = Path("static/uploads")
OUTPUT_FOLDER = Path("static/outputs")
DB_PATH = "plates.db"
ALLOWED_EXT = {"mp4", "mov", "avi", "mkv", "webm"}
TRAFFIC_SAMPLE_FPS = 1  # sample frames per second to estimate traffic
TRAFFIC_THRESHOLD_LIGHT = 3    # avg vehicles/frame <= => light
TRAFFIC_THRESHOLD_MODERATE = 8 # <= => moderate else heavy
OCR_EVERY_N_FRAMES = 15       # run OCR every N frames to save time

# Prep folders
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# Initialize models (loaded once)
print("Loading YOLO model (this may take a second)...")
yolo_model = YOLO("yolov8n.pt")  # lightweight model; will download on first run if missing
print("Loading EasyOCR reader (this may take a moment)...")
ocr_reader = easyocr.Reader(['en'], gpu=False)  # set gpu=True if torch+cuda available

# License plate regex heuristic (generic): 6-10 alnum groups with possible spaces/hyphens
PLATE_RE = re.compile(r'\b([A-Z0-9][A-Z0-9\-\s]{4,9}[A-Z0-9])\b', re.I)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['OUTPUT_FOLDER'] = str(OUTPUT_FOLDER)
app.secret_key = "dev_secret_key"

# SQLite helper
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS plates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            video_file TEXT
        )
    ''')
    conn.commit()
    conn.close()

def store_plate(plate, video_file):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('INSERT INTO plates (plate, video_file) VALUES (?, ?)', (plate, video_file))
    conn.commit()
    conn.close()

def get_plates_for_video(video_file):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT plate, timestamp FROM plates WHERE video_file = ? ORDER BY timestamp DESC', (video_file,))
    rows = c.fetchall()
    conn.close()
    return rows

init_db()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/outputs/<path:filename>')
def output_file(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

@app.route('/process', methods=['POST'])
def process_video():
    if 'video' not in request.files:
        flash("No file part")
        return redirect(url_for('index'))
    f = request.files['video']
    if f.filename == '':
        flash("No selected file")
        return redirect(url_for('index'))
    if not allowed_file(f.filename):
        flash("Unsupported file type. Allowed: " + ", ".join(ALLOWED_EXT))
        return redirect(url_for('index'))

    # Save upload
    uid = uuid.uuid4().hex[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{uid}_{timestamp}_{secure_filename(f.filename)}"
    in_path = UPLOAD_FOLDER / filename
    f.save(str(in_path))

    # Process video: detect vehicles, annotate, OCR, store plates
    out_filename = f"annotated_{filename}"
    out_path = OUTPUT_FOLDER / out_filename

    cap = cv2.VideoCapture(str(in_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    frame_idx = 0
    sampled_count = 0
    vehicle_counts = []  # vehicle counts per sampled frame
    discovered_plates = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # Run detection on every frame (YOLOv8 is fast for small models)
        # Optionally you could run 1-in-N frames for speed
        results = yolo_model(frame, imgsz=640, conf=0.35)[0]  # first result
        boxes = results.boxes
        count_vehicles = 0

        # Draw boxes for cars/trucks only
        for box in boxes:
            cls_id = int(box.cls.cpu().numpy()) if hasattr(box, "cls") else int(box.cls)
            name = yolo_model.model.names.get(cls_id, str(cls_id))
            if name in ("car", "truck"):
                count_vehicles += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, name, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # Sample frames to estimate traffic (approx. TRAFFIC_SAMPLE_FPS samples per second)
        if frame_idx % max(1, int(fps / TRAFFIC_SAMPLE_FPS)) == 0:
            sampled_count += 1
            vehicle_counts.append(count_vehicles)

        # Run OCR every OCR_EVERY_N_FRAMES and attempt to extract plate-like strings
        if frame_idx % OCR_EVERY_N_FRAMES == 0:
            # Run OCR on grayscale resized image to speed up
            small = cv2.resize(frame, (0,0), fx=0.6, fy=0.6)
            cv2_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            ocr_results = ocr_reader.readtext(cv2_gray)
            # Each result is (bbox, text, prob)
            for _, text, prob in ocr_results:
                text_clean = re.sub(r'[^A-Za-z0-9\- ]', '', text).strip()
                if len(text_clean) >= 5:
                    m = PLATE_RE.search(text_clean)
                    if m:
                        plate_candidate = m.group(1).upper().replace(" ", "").replace("-", "")
                        # Simple dedupe and minimum length filter
                        if 5 <= len(plate_candidate) <= 12 and plate_candidate not in discovered_plates:
                            discovered_plates.add(plate_candidate)
                            store_plate(plate_candidate, filename)

        # Overlay a small status text
        cv2.putText(frame, f"Frame: {frame_idx}", (12,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        cv2.putText(frame, f"Vehicles (sampled avg): {np.mean(vehicle_counts) if vehicle_counts else 0:.1f}", (12,44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        writer.write(frame)

    cap.release()
    writer.release()

    # Compute traffic assessment
    avg_vehicles = float(np.mean(vehicle_counts)) if vehicle_counts else 0.0
    if avg_vehicles <= TRAFFIC_THRESHOLD_LIGHT:
        traffic_level = "Light"
    elif avg_vehicles <= TRAFFIC_THRESHOLD_MODERATE:
        traffic_level = "Moderate"
    else:
        traffic_level = "Heavy"

    # Prepare plates list from DB
    plates_db = get_plates_for_video(filename)
    plates_unique = list(dict.fromkeys([p for p, _ in plates_db]))  # preserve order, unique

    return render_template("results.html",
                           input_video=url_for('uploaded_file', filename=filename),
                           annotated_video=url_for('output_file', filename=out_filename),
                           traffic_level=traffic_level,
                           avg_vehicles=avg_vehicles,
                           plates=plates_unique,
                           all_plate_rows=plates_db)

# small helper to sanitize filenames
def secure_filename(filename):
    keepchars = (" ", ".", "_", "-")
    return "".join(c for c in filename if c.isalnum() or c in keepchars).rstrip()

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
