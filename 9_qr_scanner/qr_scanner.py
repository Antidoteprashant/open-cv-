"""
Project 9: Real-Time QR Code Scanner
======================================
Detects and decodes QR codes from the webcam feed using OpenCV's
built-in QRCodeDetector.
A green bounding polygon is drawn around each detected code.
The decoded text is displayed on-screen and appended to qr_data.txt.
Duplicate entries within the same session are skipped.

Requirements:
    pip install opencv-python numpy
    (OpenCV ≥ 4.0 includes QRCodeDetector – no extra library needed)
"""

import cv2
import numpy as np
import os
from datetime import datetime


# ── Configuration ─────────────────────────────────────────────────────────────
DATA_FILE     = os.path.join(os.path.dirname(__file__), "qr_data.txt")
BOX_COLOUR    = (0, 255, 0)       # Green bounding polygon
TEXT_COLOUR   = (0, 255, 255)     # Cyan decoded text overlay
BEEP_ON_SCAN  = False             # Set True to enable terminal beep (macOS/Linux)


# ── 1. Initialise QR detector ─────────────────────────────────────────────────
def init_detector():
    """Return a configured cv2.QRCodeDetector."""
    return cv2.QRCodeDetector()


# ── 2. Detect and decode QR codes ─────────────────────────────────────────────
def detect_qr(frame, detector):
    """
    Attempt to detect and decode one or more QR codes in the frame.

    Parameters
    ----------
    frame    : np.ndarray        – BGR webcam frame.
    detector : QRCodeDetector   – OpenCV QR detector.

    Returns
    -------
    results : list of (decoded_text, polygon) tuples.
              polygon is an ndarray of shape (N, 2) with corner coordinates.
    """
    results = []

    # detectAndDecodeMulti handles multiple QR codes per frame
    retval, decoded_list, points, _ = detector.detectAndDecodeMulti(frame)

    if retval and decoded_list:
        for text, pts in zip(decoded_list, points):
            if text:   # Non-empty means successful decode
                polygon = pts.astype(int)
                results.append((text, polygon))

    return results


# ── 3. Draw bounding polygon and decoded text ─────────────────────────────────
def draw_qr_detection(frame, text: str, polygon):
    """
    Draw a closed polygon around the QR code and overlay the decoded data.

    Parameters
    ----------
    frame   : np.ndarray – BGR frame (modified in-place).
    text    : str        – Decoded QR content.
    polygon : np.ndarray – Array of corner points, shape (N, 2).
    """
    # Draw polygon outline
    pts = polygon.reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=BOX_COLOUR, thickness=3)

    # Show marker dots at corners
    for pt in polygon:
        cv2.circle(frame, tuple(pt), 6, (0, 0, 255), -1)

    # Decoded text above the QR code
    x, y = polygon[0]
    label = text[:60] + ("…" if len(text) > 60 else "")   # Truncate long text
    cv2.putText(frame, label, (x, y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_COLOUR, 2)


# ── 4. Save decoded data to file ─────────────────────────────────────────────
def save_qr_data(text: str, filepath: str):
    """
    Append the decoded QR text with a timestamp to the data file.

    Parameters
    ----------
    text     : str – Decoded QR payload.
    filepath : str – Path to the output text file.
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(f"[{now}] {text}\n")
    print(f"[SCAN] Saved: {text[:80]}")


# ── 5. Status / instructions overlay ─────────────────────────────────────────
def draw_ui(frame, scan_count: int, last_text: str):
    """Display instructions and session scan count on the frame."""
    h, w = frame.shape[:2]
    cv2.putText(frame, "QR Code Scanner", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    cv2.putText(frame, f"Scanned this session: {scan_count}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    if last_text:
        # Most recent scan at the bottom
        label = "Last: " + last_text[:55]
        cv2.putText(frame, label, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 150), 1)
    cv2.putText(frame, "Q: Quit", (w - 90, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)


# ── 6. Main loop ──────────────────────────────────────────────────────────────
def main():
    """
    Main entry point.

    - Opens webcam and scans for QR codes in real time.
    - Draws a polygon around each detected code.
    - Saves unique decoded text to qr_data.txt.
    - Avoids saving duplicates within the same session.
    Press 'q' to quit.
    """
    detector   = init_detector()
    cap        = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    scanned_set = set()   # Prevent duplicate saves this session
    scan_count  = 0
    last_text   = ""

    print(f"[INFO] QR Scanner active. Data will be saved to:\n  {DATA_FILE}")
    print("[INFO] Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = detect_qr(frame, detector)

        for text, polygon in results:
            draw_qr_detection(frame, text, polygon)

            # Save unique codes only
            if text not in scanned_set:
                scanned_set.add(text)
                save_qr_data(text, DATA_FILE)
                scan_count += 1
                last_text = text

                if BEEP_ON_SCAN:
                    print("\a", end="", flush=True)   # Terminal bell

        draw_ui(frame, scan_count, last_text)

        cv2.imshow("QR Code Scanner – Q to Quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Scanner stopped. Total unique QR codes scanned: {scan_count}")


if __name__ == "__main__":
    main()
