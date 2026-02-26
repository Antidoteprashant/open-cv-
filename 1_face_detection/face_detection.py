"""
Project 1: Real-Time Face Detection System
=========================================
Uses OpenCV's Haar Cascade classifier to detect faces from a webcam feed.
Green bounding boxes are drawn around every detected face.
A real-time FPS counter is displayed in the top-left corner.

Requirements:
    pip install opencv-python
"""

import cv2
import time


# ── 1. Load the Haar Cascade classifier ──────────────────────────────────────
def load_cascade(path: str = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"):
    """
    Load the Haar Cascade XML file.

    Parameters
    ----------
    path : str
        Full path to the cascade XML file.
        Defaults to the frontal-face cascade bundled with OpenCV.

    Returns
    -------
    cv2.CascadeClassifier
        Loaded classifier ready for detection.
    """
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise IOError(f"Failed to load cascade classifier from: {path}")
    print("[INFO] Cascade classifier loaded successfully.")
    return cascade


# ── 2. Detect faces in a single frame ────────────────────────────────────────
def detect_faces(frame, cascade, scale_factor: float = 1.1,
                 min_neighbors: int = 5, min_size: tuple = (30, 30)):
    """
    Detect faces in a BGR frame.

    Parameters
    ----------
    frame       : numpy.ndarray  – Input BGR frame from the webcam.
    cascade     : CascadeClassifier – Pre-loaded Haar Cascade.
    scale_factor: float  – How much the image size is reduced at each scale.
    min_neighbors: int   – Minimum neighbors each candidate rectangle must have.
    min_size    : tuple  – Minimum face size in pixels (width, height).

    Returns
    -------
    list of (x, y, w, h) tuples for every detected face.
    """
    # Convert to grayscale – Haar Cascades work on single-channel images
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Equalise histogram to improve detection under varying lighting
    gray = cv2.equalizeHist(gray)

    # Run detection
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    return faces if len(faces) else []


# ── 3. Draw bounding boxes around detected faces ──────────────────────────────
def draw_bounding_boxes(frame, faces, color=(0, 255, 0), thickness: int = 2):
    """
    Draw a green rectangle around each detected face and label it.

    Parameters
    ----------
    frame     : numpy.ndarray – Frame to draw on (modified in-place).
    faces     : list          – List of (x, y, w, h) tuples.
    color     : tuple         – BGR colour of the rectangle.
    thickness : int           – Line thickness in pixels.
    """
    for i, (x, y, w, h) in enumerate(faces):
        # Draw the bounding rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

        # Label each face with its index
        label = f"Face {i + 1}"
        cv2.putText(frame, label, (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, thickness)


# ── 4. Overlay FPS counter ────────────────────────────────────────────────────
def draw_fps(frame, fps: float):
    """
    Render the current frames-per-second value in the top-left corner.

    Parameters
    ----------
    frame : numpy.ndarray – Frame to annotate.
    fps   : float         – Current FPS value.
    """
    text = f"FPS: {fps:.1f}"
    cv2.putText(frame, text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)


# ── 5. Overlay face count ─────────────────────────────────────────────────────
def draw_face_count(frame, count: int):
    """Display the number of detected faces at the bottom of the frame."""
    h, w = frame.shape[:2]
    text = f"Faces detected: {count}"
    cv2.putText(frame, text, (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)


# ── 6. Main loop ──────────────────────────────────────────────────────────────
def main():
    """
    Main entry point.

    Opens the default webcam (index 0), processes each frame to detect faces,
    annotates it with bounding boxes and FPS, and displays the live feed.
    Press 'q' to quit.
    """
    cascade = load_cascade()

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check that it is connected and not in use.")

    print("[INFO] Press 'q' to quit.")

    prev_time = time.time()   # Used to compute FPS

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame. Retrying…")
            continue

        # ── Detect faces ──
        faces = detect_faces(frame, cascade)

        # ── Annotate frame ──
        draw_bounding_boxes(frame, faces)

        # Compute FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-9)
        prev_time = curr_time

        draw_fps(frame, fps)
        draw_face_count(frame, len(faces))

        # ── Show the result ──
        cv2.imshow("Face Detection – Press Q to Quit", frame)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Exiting…")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
