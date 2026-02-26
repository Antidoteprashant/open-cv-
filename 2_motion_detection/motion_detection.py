"""
Project 2: Motion Detection Security Camera
============================================
Compares consecutive video frames to detect movement.
Draws a red rectangle around moving objects.
Automatically saves a timestamped image when motion is detected.
Motion captures are stored in the  motion_captures/  sub-folder.

Requirements:
    pip install opencv-python
"""

import cv2
import os
import time
from datetime import datetime


# ── Configuration ─────────────────────────────────────────────────────────────
SAVE_DIR = os.path.join(os.path.dirname(__file__), "motion_captures")
MIN_CONTOUR_AREA = 1500      # Minimum pixel area to treat as real motion
BLUR_KERNEL_SIZE = (21, 21)  # Gaussian blur kernel (must be odd numbers)
THRESHOLD_VALUE = 25         # Pixel-difference threshold for frame comparison
COOLDOWN_SECONDS = 2.0       # Seconds between successive auto-saves


# ── 1. Ensure save directory exists ──────────────────────────────────────────
def ensure_save_dir(path: str):
    """Create the directory for saving motion captures if it doesn't exist."""
    os.makedirs(path, exist_ok=True)
    print(f"[INFO] Motion captures will be saved to: {path}")


# ── 2. Pre-process frame for comparison ──────────────────────────────────────
def preprocess_frame(frame):
    """
    Convert a BGR frame to a blurred grayscale image suitable for
    frame-differencing.

    Steps
    -----
    1. Grayscale – colour information is irrelevant for motion.
    2. Gaussian Blur – reduces noise and small pixel fluctuations.

    Returns
    -------
    Blurred single-channel frame.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL_SIZE, 0)
    return blurred


# ── 3. Compute difference between two frames ─────────────────────────────────
def compute_frame_delta(frame_a, frame_b):
    """
    Return the absolute pixel difference between two preprocessed frames.

    A high value in the delta image indicates that the pixel has changed
    significantly between frames – i.e., something has moved.
    """
    return cv2.absdiff(frame_a, frame_b)


# ── 4. Threshold and find contours ───────────────────────────────────────────
def find_motion_contours(delta):
    """
    Apply binary thresholding to the delta image and find contours,
    which correspond to regions of motion.

    Returns
    -------
    List of contours (each is a numpy array of (x, y) points).
    """
    # Binarise: pixels with difference > THRESHOLD_VALUE become white
    _, thresh = cv2.threshold(delta, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)

    # Dilate to fill small holes in the moving regions
    thresh = cv2.dilate(thresh, None, iterations=2)

    # Find external contours of the white blobs
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return contours


# ── 5. Draw bounding boxes and return motion flag ────────────────────────────
def annotate_motion(frame, contours):
    """
    Draw a red rectangle around every contour that is large enough
    to be considered real motion (above MIN_CONTOUR_AREA).

    Returns
    -------
    bool – True if any significant motion was found.
    """
    motion_found = False

    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue   # Ignore tiny blobs (noise / insects)

        motion_found = True
        x, y, w, h = cv2.boundingRect(contour)

        # Red rectangle ( BGR = (0, 0, 255) )
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(frame, "MOTION", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    return motion_found


# ── 6. Add live timestamp to frame ───────────────────────────────────────────
def draw_timestamp(frame):
    """Overlay the current date and time on the bottom-right of the frame."""
    h, w = frame.shape[:2]
    now = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(frame, now, (w - 280, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)


# ── 7. Save snapshot with timestamp ──────────────────────────────────────────
def save_snapshot(frame):
    """
    Save the current frame as a JPEG to SAVE_DIR.
    The filename includes the date/time so every snapshot is unique.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(SAVE_DIR, f"motion_{timestamp}.jpg")
    cv2.imwrite(filename, frame)
    print(f"[ALERT] Motion detected – snapshot saved: {filename}")


# ── 8. Status overlay ────────────────────────────────────────────────────────
def draw_status(frame, motion: bool):
    """Show MOTION DETECTED / Monitoring on-screen."""
    status = "!! MOTION DETECTED !!" if motion else "Monitoring…"
    colour = (0, 0, 255) if motion else (0, 255, 0)
    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)


# ── 9. Main loop ──────────────────────────────────────────────────────────────
def main():
    """
    Main entry point.

    Opens webcam, grabs the first frame as a static background, then
    compares every subsequent frame to the previous one.
    Press 'q' to quit.
    """
    ensure_save_dir(SAVE_DIR)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    print("[INFO] Warming up camera…")
    time.sleep(1.0)   # Allow camera to adjust exposure

    ret, prev_frame = cap.read()
    if not ret:
        raise RuntimeError("Could not grab initial frame.")

    prev_processed = preprocess_frame(prev_frame)
    last_save_time = 0.0   # Track last auto-save to enforce cooldown

    print("[INFO] Security camera active. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        current_processed = preprocess_frame(frame)

        # Compute frame difference
        delta = compute_frame_delta(prev_processed, current_processed)
        contours = find_motion_contours(delta)

        # Annotate and check for motion
        motion = annotate_motion(frame, contours)
        draw_timestamp(frame)
        draw_status(frame, motion)

        # Auto-save with cooldown
        if motion and (time.time() - last_save_time) >= COOLDOWN_SECONDS:
            save_snapshot(frame)
            last_save_time = time.time()

        # Roll the previous frame forward
        prev_processed = current_processed

        cv2.imshow("Security Camera – Press Q to Quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera stopped.")


if __name__ == "__main__":
    main()
