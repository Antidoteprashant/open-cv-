"""
Project 4: Virtual Painter (Finger Drawing with MediaPipe)
===========================================================
Uses MediaPipe's Hand Landmarker to track finger positions via webcam.
The tip of the index finger acts as a drawing pointer.
Pinching index + middle fingers SELECTS colour from a palette bar.
Making a FIST clears the canvas.
The drawing layer is composited over the live camera feed.

Requirements:
    pip install opencv-python mediapipe numpy
"""

import cv2
import mediapipe as mp
import numpy as np


# ── Palette definition ────────────────────────────────────────────────────────
# Each entry: (BGR colour, label string)
PALETTE = [
    ((255,   0,   0), "Blue"),
    ((  0, 255,   0), "Green"),
    ((  0,   0, 255), "Red"),
    ((  0, 255, 255), "Yellow"),
    ((255,   0, 255), "Magenta"),
    ((255, 255, 255), "White"),
    ((  0,   0,   0), "Eraser"),
]
SWATCH_W  = 80     # Width of each colour swatch
SWATCH_H  = 50     # Height of colour bar
BRUSH_RAD = 8      # Drawing brush radius in pixels
ERASE_RAD = 25     # Eraser radius (larger for convenience)


# ── MediaPipe setup ───────────────────────────────────────────────────────────
mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles


# ── 1. Initialise Hand detector ───────────────────────────────────────────────
def init_hands(max_hands: int = 1, confidence: float = 0.7):
    """
    Return a configured MediaPipe Hands object.

    Parameters
    ----------
    max_hands  : int   – Maximum number of hands to detect simultaneously.
    confidence : float – Minimum detection + tracking confidence threshold.
    """
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=max_hands,
        min_detection_confidence=confidence,
        min_tracking_confidence=confidence,
    )


# ── 2. Draw colour palette bar at the top of frame ───────────────────────────
def draw_palette(frame):
    """
    Render the colour selection palette bar across the top of the frame.

    Parameters
    ----------
    frame : np.ndarray – BGR frame (modified in-place).
    """
    for i, (colour, label) in enumerate(PALETTE):
        x1 = i * SWATCH_W
        x2 = x1 + SWATCH_W
        cv2.rectangle(frame, (x1, 0), (x2, SWATCH_H), colour, -1)
        cv2.putText(frame, label, (x1 + 4, SWATCH_H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
    # Separator line
    cv2.line(frame, (0, SWATCH_H), (frame.shape[1], SWATCH_H),
             (200, 200, 200), 2)


# ── 3. Extract key fingertip landmarks ───────────────────────────────────────
def get_landmarks(hand_landmarks, w: int, h: int):
    """
    Convert normalised hand landmarks to pixel coordinates.

    Returns a dict with landmark IDs → (px, py) tuples for:
        index_tip   (landmark 8)
        middle_tip  (landmark 12)
        ring_tip    (landmark 16)
        pinky_tip   (landmark 20)
        index_mcp   (landmark 5)  – base of index finger
    """
    lm = hand_landmarks.landmark
    def px(idx):
        return int(lm[idx].x * w), int(lm[idx].y * h)

    return {
        "index_tip":  px(8),
        "middle_tip": px(12),
        "ring_tip":   px(16),
        "pinky_tip":  px(20),
        "index_mcp":  px(5),
        "thumb_tip":  px(4),
        "wrist":      px(0),
    }


# ── 4. Gesture recognition ────────────────────────────────────────────────────
def is_pinch(pts, threshold: int = 40):
    """Return True when index + middle fingertips are close (colour select)."""
    ix, iy = pts["index_tip"]
    mx, my = pts["middle_tip"]
    return np.hypot(ix - mx, iy - my) < threshold


def is_fist(pts, threshold: int = 80):
    """Return True when all fingertips are close to wrist (clear canvas)."""
    wx, wy = pts["wrist"]
    for key in ("index_tip", "middle_tip", "ring_tip", "pinky_tip", "thumb_tip"):
        tx, ty = pts[key]
        if np.hypot(tx - wx, ty - wy) > threshold:
            return False
    return True


# ── 5. Colour selection via pinch ─────────────────────────────────────────────
def select_colour(pts):
    """
    If the index fingertip is inside the palette bar and user is pinching,
    return the corresponding colour; else return None.
    """
    ix, iy = pts["index_tip"]
    if iy < SWATCH_H:
        swatch_idx = ix // SWATCH_W
        if 0 <= swatch_idx < len(PALETTE):
            return PALETTE[swatch_idx][0]
    return None


# ── 6. Main drawing loop ──────────────────────────────────────────────────────
def main():
    """
    Main entry point.

    - Index finger draws on a transparent canvas.
    - Pinch (index + middle close) over colour palette → changes colour.
    - Fist gesture → clears the entire canvas.
    - Press 'q' to quit, 'c' to clear canvas manually.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    # Read one frame to get dimensions
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Cannot read from webcam.")

    h, w = frame.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)   # Transparent drawing layer

    hands  = init_hands()
    colour = PALETTE[2][0]   # Start with Red
    prev_pt = None            # Previous finger position for smooth lines

    print("[INFO] Virtual Painter ready. Press 'q' to quit, 'c' to clear.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Flip so it acts like a mirror
        frame = cv2.flip(frame, 1)
        canvas_display = cv2.flip(canvas, 1) if False else canvas  # already correct

        # ── Process hands ──
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        gesture_text = ""
        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                # Draw skeleton (optional but helpful)
                mp_drawing.draw_landmarks(
                    frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

                pts = get_landmarks(hand_lms, w, h)
                ix, iy = pts["index_tip"]

                # ── Fist → clear canvas ──
                if is_fist(pts):
                    canvas = np.zeros_like(canvas)
                    prev_pt = None
                    gesture_text = "CLEAR!"

                # ── Pinch over palette → colour select ──
                elif is_pinch(pts):
                    new_col = select_colour(pts)
                    if new_col is not None:
                        colour = new_col
                        gesture_text = "Colour Selected"
                    prev_pt = None   # Don't draw while selecting

                # ── Index finger up → draw ──
                else:
                    if iy > SWATCH_H:   # Only below palette bar
                        radius = ERASE_RAD if colour == (0, 0, 0) else BRUSH_RAD
                        if prev_pt is not None:
                            cv2.line(canvas, prev_pt, (ix, iy), colour, radius * 2)
                        cv2.circle(canvas, (ix, iy), radius, colour, -1)
                        prev_pt = (ix, iy)
                        gesture_text = "Drawing"
                    else:
                        prev_pt = None

        # ── Composite: overlay canvas on camera frame ──
        # Where canvas is non-zero, replace camera pixels
        mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        frame_bg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        combined = cv2.add(frame_bg, canvas)

        # ── Draw palette, current colour indicator, status ──
        draw_palette(combined)
        cv2.circle(combined, (w - 30, 25), 18, colour, -1)
        cv2.circle(combined, (w - 30, 25), 18, (200, 200, 200), 2)

        if gesture_text:
            cv2.putText(combined, gesture_text, (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Virtual Painter – Q: Quit | C: Clear", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            canvas = np.zeros_like(canvas)
            prev_pt = None

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("[INFO] Virtual Painter closed.")


if __name__ == "__main__":
    main()
