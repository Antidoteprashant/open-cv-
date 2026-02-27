# [CV] Computer Vision Projects Suite

9 real-time Python & OpenCV computer vision projects – from face detection to
QR scanning. Each project lives in its own sub-folder and can be run
independently.

---

## [/] Folder Structure

```
face traking/
├── requirements.txt                 ← install all dependencies here
│
├── 1_face_detection/
│   └── face_detection.py           ← Haar Cascade face detection + FPS
│
├── 2_motion_detection/
│   ├── motion_detection.py         ← Frame-diff motion detection + auto-save
│   └── motion_captures/            ← Saved snapshots (auto-created)
│
├── 3_color_tracking/
│   └── color_tracking.py           ← HSV red-object tracker + trackbars
│
├── 4_virtual_painter/
│   └── virtual_painter.py          ← MediaPipe finger drawing app
│
├── 5_face_blur/
│   └── face_blur.py                ← Real-time face privacy blur (B toggle)
│
├── 6_cartoon_filter/
│   └── cartoon_filter.py           ← Bilateral filter cartoon effect
│
├── 7_attendance_system/
│   ├── attendance_system.py        ← Face recognition CSV attendance
│   ├── attendance.csv              ← Auto-created attendance log
│   └── known_faces/                ← Put one photo per person here
│       ├── Alice.jpg
│       └── Bob.png
│
├── 8_object_tracking_servo/
│   ├── face_servo_tracker.py       ← Python: face → serial → Arduino
│   └── arduino_servo.ino           ← Arduino: serial → servo angle
│
└── 9_qr_scanner/
    ├── qr_scanner.py               ← Real-time QR decode + save
    └── qr_data.txt                 ← Auto-created scan log
```

---

## [~] Installation

```bash
# 1. Navigate to the project root
cd "face traking"

# 2. (Recommended) Create a virtual environment
python3 -m venv .venv && source .venv/bin/activate

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Project 7 only – follow extra steps for face_recognition:
brew install cmake          # macOS only
pip install dlib face_recognition
```

---

## [>] Running Each Project

| # | Project | Command |
|---|---------|---------|
| 1 | Face Detection | `python 1_face_detection/face_detection.py` |
| 2 | Motion Security Camera | `python 2_motion_detection/motion_detection.py` |
| 3 | Color Object Tracking | `python 3_color_tracking/color_tracking.py` |
| 4 | Virtual Painter | `python 4_virtual_painter/virtual_painter.py` |
| 5 | Face Blur Filter | `python 5_face_blur/face_blur.py` |
| 6 | Cartoon Filter | `python 6_cartoon_filter/cartoon_filter.py` |
| 7 | Attendance System | `python 7_attendance_system/attendance_system.py` |
| 8 | Servo Tracker | `python 8_object_tracking_servo/face_servo_tracker.py` |
| 9 | QR Scanner | `python 9_qr_scanner/qr_scanner.py` |

---

## [*] Controls Summary

| Project | Key | Action |
|---------|-----|--------|
| All | `q` | Quit |
| 5 – Face Blur | `b` | Toggle blur ON/OFF |
| 6 – Cartoon | `s` | Save screenshot |
| 4 – Painter | `c` | Clear canvas |
| 4 – Painter | [Fist] | Clear canvas (gesture) |
| 4 – Painter | [Pinch] | Select colour from palette |

---

## [#] Dependency Matrix

| Library | Projects |
|---------|----------|
| `opencv-python` | 1 2 3 4 5 6 7 8 9 |
| `numpy` | 3 4 6 7 8 9 |
| `mediapipe` | 4 |
| `face_recognition` + `dlib` | 7 |
| `pyserial` | 8 |

---

## [i] Project Notes

### Project 7 – Attendance System
- Place one clear face photo per person inside `known_faces/`
- File name = person's name (e.g. `Alice.jpg`)
- Attendance is logged to `attendance.csv`
- Duplicate entries within the same session are automatically skipped

### Project 8 – Arduino Servo
- Upload `arduino_servo.ino` to your Arduino using the Arduino IDE
- Edit `SERIAL_PORT` in `face_servo_tracker.py` to match your port
  - macOS: `/dev/cu.usbmodem…`
  - Windows: `COM3`
  - Linux: `/dev/ttyUSB0`
- The script runs in **simulation mode** (no error) if serial is unavailable
