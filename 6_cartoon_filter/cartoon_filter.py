"""
Project 6: Cartoon Filter Camera
=================================
Converts each webcam frame into a cartoon-style image using:
    1. Grayscale + adaptive thresholding → edge map
    2. Bilateral filter (×multiple passes) → smooth, colour-preserved skin
    3. Bitwise AND of edges + smooth → cartoon output

Two windows are displayed side-by-side: original and cartoon.
Press 'q' to quit, 's' to save a screenshot of the cartoon frame.

Requirements:
    pip install opencv-python numpy
"""

import cv2
import numpy as np
import os
from datetime import datetime


# ── Configuration ─────────────────────────────────────────────────────────────
BILATERAL_D      = 9      # Diameter of each pixel neighbourhood
BILATERAL_SIGMA  = 75     # Both sigmaColor and sigmaSpace
BILATERAL_PASSES = 5      # How many times to apply bilateral filter
EDGE_BLOCK_SIZE  = 9      # Adaptive threshold block size (must be odd)
EDGE_C           = 2      # Constant subtracted from mean in adaptive threshold
SAVE_DIR         = os.path.dirname(__file__)


# ── 1. Apply bilateral filter repeatedly for a smooth painting effect ─────────
def smooth_frame(frame, d=BILATERAL_D, sigma=BILATERAL_SIGMA,
                 passes=BILATERAL_PASSES):
    """
    Apply a bilateral filter PASSES times.

    A bilateral filter blurs the image while keeping edges sharp.
    Multiple passes exaggerate the "painted" look without smearing edges.

    Parameters
    ----------
    frame  : np.ndarray – BGR frame.
    d      : int        – Pixel neighbourhood diameter.
    sigma  : float      – Colour and spatial sigma (higher = stronger effect).
    passes : int        – Number of filter applications.

    Returns
    -------
    Smoothed BGR frame.
    """
    smoothed = frame.copy()
    for _ in range(passes):
        smoothed = cv2.bilateralFilter(smoothed, d, sigma, sigma)
    return smoothed


# ── 2. Create edge mask from grayscale frame ──────────────────────────────────
def extract_edges(frame, block_size=EDGE_BLOCK_SIZE, c=EDGE_C):
    """
    Detect edges using adaptive thresholding on the grayscale frame.

    Adaptive thresholding handles varying lighting conditions better than
    a global threshold, producing cleaner cartoon outlines.

    Returns
    -------
    Binary edge mask (uint8, edges = 0 / background = 255).
    """
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray    = cv2.medianBlur(gray, 7)   # Remove noise before edge detection

    edges   = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        block_size, c
    )
    return edges


# ── 3. Combine edges with smoothed colour image ───────────────────────────────
def cartoonify(frame):
    """
    Produce a cartoon-style frame from a BGR input.

    Process
    -------
    smooth = bilateral_filter(frame) × PASSES
    edges  = adaptive_threshold(gray(frame))
    edges_bgr = cv2.cvtColor(edges, BGR)
    cartoon = smooth  AND  edges_bgr

    The AND operation blacks out pixels where the edge mask is 0, drawing
    dark cartoon outlines on the smoothed colour image.
    """
    smoothed   = smooth_frame(frame)
    edges      = extract_edges(frame)
    edges_bgr  = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cartoon    = cv2.bitwise_and(smoothed, edges_bgr)
    return cartoon


# ── 4. Build side-by-side display ────────────────────────────────────────────
def build_sidebyside(original, cartoon):
    """
    Stack the original and cartoon frames horizontally.
    Labels are drawn on each half for clarity.
    """
    # Add labels
    orig_labelled    = original.copy()
    cartoon_labelled = cartoon.copy()
    cv2.putText(orig_labelled, "ORIGINAL", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(cartoon_labelled, "CARTOON", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    # Draw dividing line
    divider = np.zeros((original.shape[0], 4, 3), dtype=np.uint8)
    divider[:] = (100, 100, 100)

    return np.hstack([orig_labelled, divider, cartoon_labelled])


# ── 5. Save screenshot ────────────────────────────────────────────────────────
def save_screenshot(cartoon_frame):
    """Save current cartoon frame as a JPEG with timestamp filename."""
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(SAVE_DIR, f"cartoon_{ts}.jpg")
    cv2.imwrite(filename, cartoon_frame)
    print(f"[INFO] Cartoon saved: {filename}")


# ── 6. Main loop ──────────────────────────────────────────────────────────────
def main():
    """
    Open webcam and display the live cartoon filter side-by-side with original.

    Controls
    --------
    s : Save the current cartoon frame to disk.
    q : Quit.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    print("[INFO] Cartoon Filter Camera running.")
    print("       Press 's' to save a screenshot | 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        cartoon  = cartoonify(frame)
        display  = build_sidebyside(frame, cartoon)

        # Tips overlay
        cv2.putText(display, "S: Save  Q: Quit",
                    (10, display.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Cartoon Filter (Original | Cartoon)", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            save_screenshot(cartoon)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
