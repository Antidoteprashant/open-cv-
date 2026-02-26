"""
Project 7: Face Recognition Attendance System
==============================================
Loads known face images from the  known_faces/  sub-folder,
encodes each face, then compares them against live webcam frames.
When a match is found the person's name and timestamp are written
to  attendance.csv  – duplicate entries within the same session are skipped.

Folder layout expected
----------------------
7_attendance_system/
│
├── attendance_system.py   ← this file
├── attendance.csv         ← auto-created
└── known_faces/
    ├── Alice.jpg
    ├── Bob.png
    └── ...                (one clear face photo per person)

Requirements:
    pip install opencv-python face-recognition numpy
    Note: face_recognition requires dlib. On macOS install cmake first:
          brew install cmake
          pip install dlib face_recognition
"""

import cv2
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime


# ── Configuration ─────────────────────────────────────────────────────────────
KNOWN_FACES_DIR = os.path.join(os.path.dirname(__file__), "known_faces")
CSV_FILE        = os.path.join(os.path.dirname(__file__), "attendance.csv")
TOLERANCE       = 0.55      # Lower = stricter matching (0.0–1.0)
SCALE_FACTOR    = 0.5       # Resize frame for faster recognition (0<x≤1)
UNKNOWN_LABEL   = "Unknown"


# ── 1. Load and encode known faces ───────────────────────────────────────────
def load_known_faces(folder: str):
    """
    Iterate through all image files in `folder`.
    Each file name (without extension) is used as the person's name.

    Returns
    -------
    known_encodings : list of numpy arrays  – Face encoding vectors.
    known_names     : list of str           – Corresponding names.
    """
    known_encodings = []
    known_names     = []
    supported_exts  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    if not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
        print(f"[WARNING] known_faces/ folder was missing – created it at:\n  {folder}")
        print("          Add one clear face photo per person and restart.")
        return known_encodings, known_names

    for filename in sorted(os.listdir(folder)):
        name, ext = os.path.splitext(filename)
        if ext.lower() not in supported_exts:
            continue

        img_path = os.path.join(folder, filename)
        image    = face_recognition.load_image_file(img_path)
        encodings = face_recognition.face_encodings(image)

        if not encodings:
            print(f"[WARNING] No face found in {filename} – skipping.")
            continue

        known_encodings.append(encodings[0])   # Use first face in the photo
        known_names.append(name)
        print(f"[INFO] Loaded face: {name}")

    print(f"[INFO] Total known faces: {len(known_names)}")
    return known_encodings, known_names


# ── 2. Initialise CSV file ────────────────────────────────────────────────────
def init_csv(filepath: str):
    """Create the CSV file with headers if it doesn't already exist."""
    if not os.path.isfile(filepath):
        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Date", "Time"])
        print(f"[INFO] Attendance CSV created: {filepath}")


# ── 3. Mark attendance ────────────────────────────────────────────────────────
def mark_attendance(name: str, marked_set: set, filepath: str):
    """
    Append an attendance row to the CSV file.

    Parameters
    ----------
    name       : str  – Recognised person's name.
    marked_set : set  – Names already marked this session (prevents duplicates).
    filepath   : str  – Path to the CSV file.
    """
    if name in marked_set or name == UNKNOWN_LABEL:
        return

    now  = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    with open(filepath, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, date, time])

    marked_set.add(name)
    print(f"[ATTENDANCE] {name} marked present at {time} on {date}.")


# ── 4. Recognise faces in frame ───────────────────────────────────────────────
def recognise_faces(frame, known_encodings, known_names, scale=SCALE_FACTOR):
    """
    Scale frame down, run face detection + recognition, return results
    scaled back to original frame coordinates.

    Returns
    -------
    list of (top, right, bottom, left, name) tuples.
    """
    # Downscale for speed
    small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
    rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    # Detect face locations and compute encodings
    locations = face_recognition.face_locations(rgb, model="hog")
    encodings = face_recognition.face_encodings(rgb, locations)

    results = []
    for enc, loc in zip(encodings, locations):
        top, right, bottom, left = loc

        name = UNKNOWN_LABEL  # Default

        if known_encodings:
            # Compare against all known faces
            distances = face_recognition.face_distance(known_encodings, enc)
            best_idx  = np.argmin(distances)
            if distances[best_idx] < TOLERANCE:
                name = known_names[best_idx]

        # Scale coordinates back to original frame size
        inv = 1.0 / scale
        results.append((
            int(top * inv), int(right * inv),
            int(bottom * inv), int(left * inv),
            name
        ))

    return results


# ── 5. Draw recognition results on frame ─────────────────────────────────────
def draw_results(frame, results):
    """
    Draw bounding boxes and name labels for each detected face.

    Colour scheme
    -------------
    Green  → Known person.
    Red    → Unknown.
    """
    for (top, right, bottom, left, name) in results:
        colour = (0, 200, 0) if name != UNKNOWN_LABEL else (0, 0, 200)
        cv2.rectangle(frame, (left, top), (right, bottom), colour, 2)
        # Name background rectangle for readability
        cv2.rectangle(frame, (left, bottom), (right, bottom + 28),
                       colour, cv2.FILLED)
        cv2.putText(frame, name, (left + 4, bottom + 20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1)


# ── 6. Main loop ──────────────────────────────────────────────────────────────
def main():
    """
    Main entry point.

    - Loads known faces from known_faces/ folder.
    - Opens webcam and matches live faces every frame.
    - Marks attendance in CSV, avoiding duplicates.
    Press 'q' to quit.
    """
    init_csv(CSV_FILE)

    known_encodings, known_names = load_known_faces(KNOWN_FACES_DIR)
    if not known_names:
        print("[WARNING] No known faces loaded. The system will run but can only report 'Unknown'.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    marked_set = set()   # Track who has been marked this session

    print("[INFO] Attendance system running. Press 'q' to quit.")
    print(f"[INFO] CSV file: {CSV_FILE}")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = recognise_faces(frame, known_encodings, known_names)

        for result in results:
            name = result[4]
            mark_attendance(name, marked_set, CSV_FILE)

        draw_results(frame, results)

        # Header
        cv2.putText(frame, "Face Recognition Attendance", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
        cv2.putText(frame, f"Marked today: {len(marked_set)}",
                    (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2)

        cv2.imshow("Attendance System – Q to Quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Session ended. {len(marked_set)} entries recorded.")


if __name__ == "__main__":
    main()
