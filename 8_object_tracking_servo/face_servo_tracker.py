"""
Project 8: Face-Tracking Object Tracker with Arduino Servo Control
===================================================================
Detects the largest face in the webcam frame.
Sends the face's normalized X-axis position (0–180) to an Arduino over serial,
which moves a servo motor left/right to keep the face centred.

Python side (this file)
-----------------------
Requirements:
    pip install opencv-python pyserial

Arduino side  (see arduino_servo.ino in this folder)
-----------------------------------------
Upload the Arduino sketch before running this script.
Set SERIAL_PORT below to match your device (e.g. "/dev/cu.usbmodem..." on Mac,
"COM3" on Windows, "/dev/ttyUSB0" on Linux).
"""

import cv2
import time

# ── Attempt to import pyserial ────────────────────────────────────────────────
try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("[WARNING] pyserial not installed. Running in SIMULATION mode.")
    print("          Install with: pip install pyserial")


# ── Configuration ─────────────────────────────────────────────────────────────
SERIAL_PORT   = "/dev/cu.usbmodem14101"   # ← Change to your Arduino port
BAUD_RATE     = 9600
SERVO_MIN     = 0        # Degrees
SERVO_MAX     = 180      # Degrees
SERVO_CENTER  = 90       # Degrees
SCALE_FACTOR  = 1.1
MIN_NEIGHBORS = 5
MIN_FACE_SIZE = (80, 80)
DEADZONE      = 20       # Pixel deadzone around centre (avoids jitter)


# ── 1. Load face cascade ──────────────────────────────────────────────────────
def load_cascade():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise IOError("Cannot load cascade classifier.")
    return cascade


# ── 2. Open serial connection ─────────────────────────────────────────────────
def open_serial(port: str, baud: int):
    """
    Open serial connection to Arduino.
    Returns the Serial object or None if unavailable.
    """
    if not SERIAL_AVAILABLE:
        return None
    try:
        ser = serial.Serial(port, baud, timeout=1)
        time.sleep(2)   # Wait for Arduino to reset after connection
        print(f"[INFO] Serial connected: {port} @ {baud} baud")
        return ser
    except Exception as e:
        print(f"[WARNING] Could not open serial port {port}: {e}")
        print("          Running in simulation mode.")
        return None


# ── 3. Detect largest face ────────────────────────────────────────────────────
def detect_largest_face(frame, cascade):
    """
    Detect all faces and return the bounding box of the largest one.

    Returns
    -------
    (x, y, w, h) tuple or None if no face found.
    """
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray  = cv2.equalizeHist(gray)
    faces = cascade.detectMultiScale(
        gray, SCALE_FACTOR, MIN_NEIGHBORS,
        minSize=MIN_FACE_SIZE
    )
    if not len(faces):
        return None
    # Return largest by area
    return max(faces, key=lambda f: f[2] * f[3])


# ── 4. Map face X position to servo angle ────────────────────────────────────
def face_x_to_servo_angle(face_cx: int, frame_w: int):
    """
    Convert the horizontal centre of the face to a servo angle.

    The mapping is inverted so the servo moves TOWARD the face:
        face at left  → angle > 90 (servo turns right)
        face at right → angle < 90 (servo turns left)

    Parameters
    ----------
    face_cx : int – X pixel coordinate of face centre.
    frame_w : int – Width of the full frame.

    Returns
    -------
    int in range [SERVO_MIN, SERVO_MAX].
    """
    # Normalise to [0.0, 1.0] then invert
    norm  = 1.0 - (face_cx / frame_w)
    angle = int(norm * (SERVO_MAX - SERVO_MIN) + SERVO_MIN)
    return max(SERVO_MIN, min(SERVO_MAX, angle))


# ── 5. Send angle over serial ─────────────────────────────────────────────────
def send_angle(ser, angle: int):
    """
    Transmit the servo angle as a single byte to the Arduino.
    Format: one byte for the angle (0–180), followed by newline.
    """
    if ser is None:
        return   # Simulation mode
    try:
        ser.write(f"{angle}\n".encode())
    except Exception as e:
        print(f"[ERROR] Serial write failed: {e}")


# ── 6. Annotate frame ─────────────────────────────────────────────────────────
def annotate(frame, face_box, angle: int, ser_active: bool):
    """Draw bounding box, crosshair, and servo angle on the frame."""
    h, w = frame.shape[:2]
    cx_frame = w // 2

    # Centre line
    cv2.line(frame, (cx_frame, 0), (cx_frame, h), (100, 100, 100), 1)

    if face_box is not None:
        x, y, fw, fh = face_box
        face_cx = x + fw // 2
        face_cy = y + fh // 2

        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
        cv2.circle(frame, (face_cx, face_cy), 5, (0, 255, 0), -1)

        # Arrow showing error from centre
        cv2.arrowedLine(frame, (cx_frame, face_cy), (face_cx, face_cy),
                        (0, 120, 255), 2, tipLength=0.2)

    mode = "SERIAL" if ser_active else "SIMULATION"
    cv2.putText(frame, f"Mode: {mode}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
    cv2.putText(frame, f"Servo: {angle}°", (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(frame, "Q: Quit", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)


# ── 7. Main loop ──────────────────────────────────────────────────────────────
def main():
    """
    Open webcam, detect face, map X position to servo angle, send to Arduino.
    Press 'q' to quit.
    """
    cascade = load_cascade()
    ser     = open_serial(SERIAL_PORT, BAUD_RATE)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    current_angle = SERVO_CENTER
    send_angle(ser, current_angle)   # Centre servo on startup

    print("[INFO] Object tracking servo running. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        w = frame.shape[1]
        face_box = detect_largest_face(frame, cascade)

        if face_box is not None:
            x, y, fw, fh = face_box
            face_cx = x + fw // 2
            new_angle = face_x_to_servo_angle(face_cx, w)

            # Only send if change is outside deadzone
            if abs(new_angle - current_angle) > 2:
                current_angle = new_angle
                send_angle(ser, current_angle)
        else:
            # No face: gradually return to centre
            if abs(current_angle - SERVO_CENTER) > 2:
                current_angle += 1 if current_angle < SERVO_CENTER else -1
                send_angle(ser, current_angle)

        annotate(frame, face_box, current_angle, ser is not None)
        cv2.imshow("Face Tracking Servo – Q to Quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Return servo to centre before exiting
    send_angle(ser, SERVO_CENTER)
    if ser:
        ser.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Servo tracker stopped.")


if __name__ == "__main__":
    main()
