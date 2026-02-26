"""
Project 5: Real-Time Face Blur Privacy Filter
=============================================
Detects faces with Haar Cascade and applies Gaussian blur ONLY to each face
region. The rest of the frame remains unchanged.
Press 'b' to toggle the blur ON/OFF in real time.

Requirements:
    pip install opencv-python
"""

import cv2


# ── Configuration ─────────────────────────────────────────────────────────────
BLUR_STRENGTH = (51, 51)   # Kernel size – must be odd; larger = more blur
SCALE_FACTOR  = 1.1
MIN_NEIGHBORS = 5
MIN_SIZE      = (30, 30)


# ── 1. Load cascade ───────────────────────────────────────────────────────────
def load_cascade():
    """Load the Haar frontal face cascade bundled with OpenCV."""
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise IOError(f"Cannot load cascade from {path}")
    return cascade


# ── 2. Detect faces in frame ──────────────────────────────────────────────────
def detect_faces(frame, cascade):
    """
    Convert to grayscale, equalise, and run the cascade detector.

    Returns
    -------
    List of (x, y, w, h) face bounding boxes.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=SCALE_FACTOR,
        minNeighbors=MIN_NEIGHBORS,
        minSize=MIN_SIZE,
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    return list(faces) if len(faces) else []


# ── 3. Blur a specific region of the frame ───────────────────────────────────
def blur_region(frame, x: int, y: int, w: int, h: int, kernel=BLUR_STRENGTH):
    """
    Apply Gaussian blur to a rectangular sub-region of the frame.

    Parameters
    ----------
    frame  : np.ndarray – Full BGR frame (modified in-place).
    x,y,w,h: int        – Bounding box of the region.
    kernel : tuple      – Gaussian kernel size (width, height). Must be odd.
    """
    roi = frame[y : y + h, x : x + w]        # Extract region of interest
    blurred_roi = cv2.GaussianBlur(roi, kernel, 0)   # Blur only that region
    frame[y : y + h, x : x + w] = blurred_roi        # Put it back


# ── 4. Annotate frame ─────────────────────────────────────────────────────────
def draw_overlay(frame, faces, blur_on: bool):
    """
    Draw a thin rectangle outline around each face (for reference) and
    display the blur toggle status.
    """
    h_frame = frame.shape[0]

    # Show ON/OFF status
    status = "Blur: ON  [B to toggle]" if blur_on else "Blur: OFF [B to toggle]"
    colour = (0, 255, 0) if blur_on else (0, 0, 255)
    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)

    # Face count
    cv2.putText(frame, f"Faces: {len(faces)}", (10, h_frame - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

    # Outline rectangle
    for (x, y, w, h) in faces:
        outline_col = (0, 255, 0) if blur_on else (0, 0, 200)
        cv2.rectangle(frame, (x, y), (x + w, y + h), outline_col, 1)


# ── 5. Main loop ──────────────────────────────────────────────────────────────
def main():
    """
    Open webcam, detect faces, and optionally blur them.

    Controls
    --------
    b : Toggle blur on/off.
    q : Quit.
    """
    cascade = load_cascade()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    blur_on = True   # Start with blur enabled
    print("[INFO] Face Blur Privacy Filter running.")
    print("       Press 'b' to toggle blur | 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        faces = detect_faces(frame, cascade)

        if blur_on:
            for (x, y, w, h) in faces:
                blur_region(frame, x, y, w, h)

        draw_overlay(frame, faces, blur_on)

        cv2.imshow("Privacy Filter – B: Toggle | Q: Quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('b'):
            blur_on = not blur_on
            state = "ON" if blur_on else "OFF"
            print(f"[INFO] Blur toggled {state}.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
